"""Shared pytest fixtures.

Before any test module imports `discordbot`, this module turns `.env` loading off and clears
every variable `.env.example` names from the process, so no setting reaches a test from the
developer's `.env` or shell: a test that needs one sets it with `monkeypatch.setenv`. It also
refuses every connection past loopback for the whole run (`_refuse_remote`).

Each `*_isolated_db` fixture points an owning engine at a fresh `tmp_path` SQLite file for one
test, all through `_isolate_engine`, and every one is autouse (`reply_isolated_db` covers every
store sharing `reply.db`, `memory_job` included). That file starts as a copy of
`migrated_databases`, so every test runs on the schema the migrations build, exactly as a
deployment does. `memory_isolated_dir` is the one a test requests, and it covers the store dir,
the process-local caches, counters and task registries the store and pipeline hold, and the git
committer. The autouse fixtures are the other half of that isolation, keeping a real deployment's
databases and files out of every test whether or not it asked for them; the memory store stays
live for a test that does not request `memory_isolated_dir`.
"""

import os
import sys
from time import monotonic
import shutil
from typing import Any
from pathlib import Path
import ipaddress
from itertools import count
from collections.abc import Iterator

import pytest
from alembic import command
import requests
from sqlalchemy import event
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import create_async_engine

from tests.helpers.migrations import migration_config
from tests.helpers.source_tree import REPO_ROOT, env_example_names

# `discordbot` loads `.env` when it is imported. Settings match a name in any case, and the
# SDKs read variables of their own (google-genai falls back to `GOOGLE_API_KEY` for the empty key
# a keyless deployment passes), so every name under their prefixes goes too, as does a proxy,
# which would carry a request out through a loopback port `_refuse_remote` lets through.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["DISCORDBOT_LOCAL_CONFIG_DISABLED"] = "1"
cleared = env_example_names() | {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}
for name in list(os.environ):
    if name.upper() in cleared or name.upper().startswith((
        "OPENAI_",
        "GOOGLE_",
        "GEMINI_",
        "ANTHROPIC_",
        "XAI_",
    )):
        del os.environ[name]

from discordbot.utils.lru import BoundedLRU  # noqa: E402 -- `.env` must be off first
from discordbot.utils.ai_ban import reset_ban_notice_cooldown, reset_button_spam_tracker  # noqa: E402 -- `.env` must be off first
from discordbot.utils.ai_quota import reset_quota_notice_cooldown  # noqa: E402 -- `.env` must be off first
from discordbot.utils.model_pricing import _LoadedTable  # noqa: E402 -- `.env` must be off first
from discordbot.services.memory.git_history import memory_git  # noqa: E402 -- `.env` must be off first


class NetworkAccessError(Exception):
    """A test reached past loopback.

    Not an `OSError`, which the code under test retries or degrades on: this must surface.
    """


_remote_attempts: list[str] = []


def _refuse_remote(event: str, args: tuple[Any, ...]) -> None:
    """Audit hook raising on, and recording, any DNS lookup or connect past loopback.

    It sees only what goes through Python's `socket` module: a client that resolves and
    connects in C, such as grpc (`xai-sdk`), goes past it. Running the suite in a network
    namespace (`bwrap --unshare-net --dev-bind / / uv run pytest`) covers those too.
    """
    if event == "socket.getaddrinfo":
        host = args[0]
    elif event == "socket.connect" and isinstance(args[1], tuple):
        host = args[1][0]
    else:
        return
    if isinstance(host, bytes):
        host = host.decode()
    if host in {None, "", "localhost"}:
        return
    try:
        if ipaddress.ip_address(address=host.partition("%")[0]).is_loopback:
            return
    except ValueError:
        pass
    _remote_attempts.append(host)
    raise NetworkAccessError(f"a test reached past loopback: {host}")


sys.addaudithook(_refuse_remote)


@pytest.fixture(autouse=True)
def network_unreachable() -> Iterator[None]:
    """Fails a test that reached past loopback, even when the code under test swallowed it."""
    _remote_attempts.clear()
    yield
    assert not _remote_attempts, f"reached past loopback: {_remote_attempts}"


@pytest.fixture(scope="session")
def migrated_databases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Each database upgraded to its newest migration once per worker, keyed by its section."""
    root = tmp_path_factory.mktemp(basename="migrated")
    templates: dict[str, Path] = {}
    for database in ("cleanup", "economy", "games", "reply", "messages", "settings"):
        templates[database] = root / f"{database}.db"
        command.upgrade(
            config=migration_config(database=database, db_path=templates[database]),
            revision="head",
        )
    return templates


@pytest.fixture(autouse=True)
def upgraded_sections_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starts each test with the repo root pre-marked so unit tests never migrate live `./data`.

    Tests exercising `ensure_database_upgraded` chdir into `tmp_path`, which is absent from the
    latch so real migrations still run there.
    """
    repo_root = REPO_ROOT.resolve()
    monkeypatch.setattr(
        "discordbot.utils.sqlite_config._upgraded_sections",
        {
            (repo_root, section)
            for section in ("cleanup", "economy", "games", "reply", "messages", "settings")
        },
    )


def _isolate_engine(
    monkeypatch: pytest.MonkeyPatch, target: str, db_path: Path, template: Path
) -> None:
    """Points one module's `_engine` at a throwaway copy of a migrated database for the test.

    The copy is made on the engine's first connection, so a test that never touches the database
    finds its `tmp_path` as empty as it left it. NullPool closes each connection on return, so
    there is no pool to dispose and every fixture built on this stays sync.
    """

    def copy_template(*_connect_args: object) -> None:
        """Lays down the migrated database before the first connection opens it."""
        if not db_path.exists():
            shutil.copyfile(src=template, dst=db_path)

    engine = create_async_engine(url=f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    event.listen(target=engine.sync_engine, identifier="do_connect", fn=copy_template)
    monkeypatch.setattr(target, engine)


@pytest.fixture(autouse=True)
def economy_isolated_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated_databases: dict[str, Path]
) -> None:
    """Points the economy ledger at a throwaway `economy.db`.

    Autouse because the module engine is the deployed ledger, and a test that forgets the
    swap moves real balances rather than leaving a stray row: with no transaction table
    behind `total_earned - total_spent == balance`, such a write cannot be reconstructed.
    Patching every ledger function a command reaches is no substitute, since nothing checks
    that a test patched them all. The leaderboard caches are keyed on the query alone, so each
    test starts them empty too.
    """
    _isolate_engine(
        monkeypatch=monkeypatch,
        target="discordbot.services.economy.database._engine",
        db_path=tmp_path / "economy.db",
        template=migrated_databases["economy"],
    )
    monkeypatch.setattr("discordbot.services.economy.database._top_n_cache", {})
    monkeypatch.setattr("discordbot.services.economy.database._top_losers_cache", {})


@pytest.fixture(autouse=True)
def reply_isolated_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated_databases: dict[str, Path]
) -> None:
    """Points the shared `reply.db` engine at a throwaway copy for every store using it.

    Autouse because expansion placeholders, feature usage records, finalized reply snapshots,
    research sessions, and staged memory turns write best-effort to `reply.db`, so a test missing
    the swap would pass green while polluting the live database.
    """
    _isolate_engine(
        monkeypatch=monkeypatch,
        target="discordbot.utils.sqlite_config.reply_db_engine",
        db_path=tmp_path / "reply.db",
        template=migrated_databases["reply"],
    )
    monkeypatch.setattr("discordbot.services.memory.database._token_sequence", count(start=1))
    monkeypatch.setattr("discordbot.services.memory.database._token_block_bases", {})


@pytest.fixture(autouse=True)
def messages_isolated_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated_databases: dict[str, Path]
) -> None:
    """Points the message log at a throwaway `messages.db`.

    Autouse for the reason `reply_isolated_db` is: the log writes in a background task
    whose failure is swallowed, so a test missing the swap would pass green while inserting its
    fake messages into the live file.
    """
    _isolate_engine(
        monkeypatch=monkeypatch,
        target="discordbot.cogs.log_msg.cog._engine",
        db_path=tmp_path / "messages.db",
        template=migrated_databases["messages"],
    )


@pytest.fixture
def memory_isolated_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Per-test memory dir with reset process-local state (`reply.db` is already isolated)."""
    memories_dir = tmp_path / "memories"
    monkeypatch.setattr("discordbot.services.memory.store._MEMORY_DIR", memories_dir)
    monkeypatch.setattr("discordbot.services.memory.store._cleared_at", {})
    # The render cache is keyed on a per-scope write counter, and both live for the
    # process; without the reset a scope id reused across tests would serve the previous
    # test's document from a tmp_path that no longer exists.
    monkeypatch.setattr("discordbot.services.memory.store._write_generation", {})
    monkeypatch.setattr("discordbot.services.memory.store._render_cache", {})
    # No test may ever run git against the real store, so the committer stays off and
    # its queue stays unbound; `memory_git.start()` is exercised on its own.
    monkeypatch.setattr(target=memory_git, name="enabled", value=False)
    assert memory_git.__pydantic_private__ is not None
    monkeypatch.setitem(dic=memory_git.__pydantic_private__, name="_queue", value=None)
    monkeypatch.setattr("discordbot.services.memory.consolidation._last_consolidation", {})
    monkeypatch.setattr("discordbot.services.memory.regeneration._last_regeneration", {})
    monkeypatch.setattr("discordbot.services.memory.catchup._last_catchup", {})
    monkeypatch.setattr("discordbot.services.memory.consolidation._consecutive_rejections", {})
    monkeypatch.setattr("discordbot.services.memory.consolidation._failed_observations", set())
    monkeypatch.setattr("discordbot.services.memory.consolidation._failed_compactions", {})
    monkeypatch.setattr("discordbot.services.memory.inflight._db_tasks", set())
    # _scope_locks, staging_locks, _inflight_tasks, _pending_updates, _regeneration_tasks
    # and the memory semaphore are loop-local helpers that rebuild on the per-test event
    # loop, so they need no manual reset. An `asyncio.Task` left in a registry is unusable
    # on the next loop anyway, so the rebuild is the correctness rule rather than a test
    # convenience.
    return memories_dir


@pytest.fixture(autouse=True)
def bot_config_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Points local TOML overrides at a throwaway file and clears the cached `BotConfig`.

    Autouse because `load_bot_config()` otherwise merges `./data/config.toml` from a real
    deployment; each test starts from packaged `src/discordbot/config.toml` defaults and can
    write overrides to the returned path.
    """
    local_config = tmp_path / "config.toml"
    monkeypatch.delenv(name="DISCORDBOT_LOCAL_CONFIG_DISABLED", raising=False)
    monkeypatch.setattr("discordbot.typings.config.LOCAL_CONFIG_PATH", local_config)
    monkeypatch.setattr("discordbot.typings.config._cached_bot_config", None)
    monkeypatch.setattr("discordbot.typings.config._cached_bot_config_signature", None)
    monkeypatch.setattr("discordbot.typings.config._cached_persona_reference", None)
    monkeypatch.setattr("discordbot.typings.config._cached_persona_reference_signature", None)
    return local_config


@pytest.fixture(autouse=True)
def ban_notice_cooldown_reset() -> Iterator[None]:
    """Starts and ends each test with an empty public ban-notice cooldown table."""
    reset_ban_notice_cooldown()
    yield
    reset_ban_notice_cooldown()


@pytest.fixture(autouse=True)
def quota_notice_cooldown_reset() -> Iterator[None]:
    """Starts and ends each test with an empty public quota-notice cooldown table."""
    reset_quota_notice_cooldown()
    yield
    reset_quota_notice_cooldown()


@pytest.fixture(autouse=True)
def button_spam_tracker_reset() -> Iterator[None]:
    """Starts and ends each test with an empty button-spam sliding-window tracker."""
    reset_button_spam_tracker()
    yield
    reset_button_spam_tracker()


@pytest.fixture(autouse=True)
def attachment_archive_isolated_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Points local AI-seen attachment archive writes at a throwaway directory.

    Autouse because attachment loaders archive human image and video attachments best-effort on
    first read, so any test exercising `gen_reply` attachment loading would otherwise write blobs
    into the live `data/attachments` directory.
    """
    archive_dir = tmp_path / "attachments"
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.attachment.archive._DEFAULT_ARCHIVE_DIR_OVERRIDE", archive_dir
    )
    return archive_dir


@pytest.fixture(autouse=True)
def card_images_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails every expansion card image download, so a card keeps linking its images.

    Autouse because every expansion downloads its card's images before delivery, which would
    otherwise reach past loopback; a test about the upload stubs `fetch_card_image` itself.
    """

    def unreachable(url: str) -> object:
        """Refuses the download as an unreachable CDN does."""
        raise requests.ConnectionError(f"card image downloads are refused in tests: {url}")

    monkeypatch.setattr("discordbot.utils.expansion_cog.fetch_card_image", unreachable)


@pytest.fixture(autouse=True)
def card_videos_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails every expansion card video download, so a card falls back to its video link.

    Autouse because video-downloading conversation cogs fetch `video_urls` before delivery,
    which would otherwise reach past loopback; a test about video delivery stubs
    `stream_to_file` on `expansion_cog` or `FacebookCogs.video_downloader_factory` itself.
    """

    def unreachable(  # noqa: PLR0913 -- mirrors stream_to_file signature
        url: str,
        filepath: Path,
        headers: dict[str, str],
        timeout: float,
        max_bytes: int | None = None,
        allow_empty: bool = True,
    ) -> Path:
        """Refuses the download as an unreachable CDN does."""
        del filepath, headers, timeout, max_bytes, allow_empty
        raise requests.ConnectionError(f"card video downloads are refused in tests: {url}")

    class _UnreachableVideoDownloader:
        """Refuses yt-dlp video downloads as an unreachable remote does."""

        def __init__(self, output_folder: str) -> None:
            self.output_folder = output_folder

        def download(self, url: str, **kwargs: object) -> object:
            del kwargs
            raise requests.ConnectionError(f"card video downloads are refused in tests: {url}")

    monkeypatch.setattr("discordbot.utils.expansion_cog.stream_to_file", unreachable)
    monkeypatch.setattr(
        "discordbot.cogs.parse_facebook.cog.FacebookCogs.video_downloader_factory",
        _UnreachableVideoDownloader,
    )


@pytest.fixture(autouse=True)
def cleanup_store_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated_databases: dict[str, Path]
) -> None:
    """Points the pending public-message cleanup table at a throwaway `cleanup.db`.

    Autouse for the reason `reply_isolated_db` is: every expiring public message is
    recorded for deletion, the write is swallowed best-effort, so a test missing the swap
    would pass green while inserting rows into the live `cleanup.db` — where the next real
    start would try to delete a message named by a test's fake ids.
    """
    _isolate_engine(
        monkeypatch=monkeypatch,
        target="discordbot.utils.message_cleanup._engine",
        db_path=tmp_path / "cleanup.db",
        template=migrated_databases["cleanup"],
    )


@pytest.fixture(autouse=True)
def games_history_isolated_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated_databases: dict[str, Path]
) -> None:
    """Points the Blackjack round history at a throwaway `games.db`.

    Autouse for the reason `reply_isolated_db` is: every settled round records its
    history in a background task whose failure is swallowed, so a test that settles a table
    without the swap would pass green while writing rows into the live `games.db`.
    """
    _isolate_engine(
        monkeypatch=monkeypatch,
        target="discordbot.cogs.games.database._engine",
        db_path=tmp_path / "games_history.db",
        template=migrated_databases["games"],
    )


@pytest.fixture(autouse=True)
def settings_isolated_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrated_databases: dict[str, Path]
) -> None:
    """Points per-server settings at a throwaway `settings.db` and starts with an empty LRU cache.

    Autouse because every expansion cog reads `settings.db` on `on_message` and expansion tests
    reuse guild ids such as `100`; without both resets an override written in one test would leak
    into the next or hit the live database.
    """
    _isolate_engine(
        monkeypatch=monkeypatch,
        target="discordbot.utils.server_settings._engine",
        db_path=tmp_path / "settings.db",
        template=migrated_databases["settings"],
    )
    monkeypatch.setattr("discordbot.utils.server_settings._cache", BoundedLRU(max_entries=1024))


@pytest.fixture(autouse=True)
def model_price_mirror_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Holds an empty LiteLLM price table and points its mirror at a throwaway file.

    Autouse because the first lookup would otherwise fetch the table from GitHub, and what a
    worker then held depended on whether it was online. Held as upstream just served it, the
    empty table never starts a fetch, and every model reads as unknown in every run. A test
    about rates or modalities installs the entries it needs; `tests/utils/test_model_pricing.py`
    puts `None` back to drive the loading chain itself, whose mirror lands here rather than in
    the live `data/`.
    """
    monkeypatch.setattr(
        "discordbot.utils.model_pricing._LOADED_TABLE",
        _LoadedTable(prices={}, served_at=monotonic()),
    )
    mirror_path = tmp_path / "model_prices_and_context_window.json"
    monkeypatch.setattr("discordbot.utils.model_pricing.MODEL_INFO_CACHE_PATH", mirror_path)
    return mirror_path


@pytest.fixture(autouse=True)
def git_environment_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeps every git a test runs inside the repository the test names, with no user config.

    Autouse because git exports `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE` and friends to a hook
    or a `git rebase --exec` command run from a linked worktree, and a `git -C <tmp_path>` under
    those still acts on the enclosing repository, writing a test identity and `core.bare` into
    the checkout's own `.git/config`. The developer's global and system config (a signing key,
    a hooks path) stays out too, and git never looks for a repository above the test's own
    directory, which a `--basetemp` inside a checkout would otherwise hand it.
    """
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name=name, raising=False)
    monkeypatch.setenv(name="GIT_CONFIG_GLOBAL", value=os.devnull)
    monkeypatch.setenv(name="GIT_CONFIG_NOSYSTEM", value="1")
    monkeypatch.setenv(name="GIT_CEILING_DIRECTORIES", value=str(tmp_path.parent))
