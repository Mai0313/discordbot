"""Tests for economy ranking board images."""

from io import BytesIO
from time import monotonic
from collections.abc import Mapping, Iterator

from PIL import Image
import pytest

from discordbot.typings.economy import LeaderboardEntry, LossLeaderboardEntry
from discordbot.cogs.economy.boards import (
    _BOARD_IMAGE_CACHE_TTL_SECONDS,
    _RankingBoardSpec,
    _board_image_cache,
    _render_ranking_board_image,
    build_loss_leaderboard_board_image,
    build_balance_leaderboard_board_image,
)


@pytest.fixture(autouse=True)
def _empty_board_cache() -> Iterator[None]:
    """Starts every test from an empty process-local board cache.

    Nothing clears it in production, so a leftover entry from a previous
    test would otherwise be indistinguishable from one this test's own eviction
    was supposed to remove.
    """
    _board_image_cache.clear()
    yield
    _board_image_cache.clear()


def _solid_png(color: tuple[int, int, int]) -> bytes:
    """Builds a minimal valid PNG image for avatar rendering tests."""
    buf = BytesIO()
    Image.new(mode="RGB", size=(64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _assert_valid_png(data: bytes) -> None:
    """Verifies that bytes decode cleanly as a non-empty PNG image."""
    assert data
    with Image.open(BytesIO(data)) as opened:
        assert opened.format == "PNG"
        opened.verify()


def test_balance_leaderboard_board_handles_large_balances_and_long_names() -> None:
    """Balance leaderboard rendering stays image-backed for long table values."""
    image = build_balance_leaderboard_board_image(
        rows=(
            LeaderboardEntry(
                user_id=1, name="超級無敵長名字測試玩家股份有限公司", balance=123_456_789_000_000
            ),
        )
    )
    _assert_valid_png(data=image)


def test_loss_leaderboard_board_handles_large_losses() -> None:
    """Loss leaderboard rendering stays image-backed for large daily loss values."""
    image = build_loss_leaderboard_board_image(
        rows=(LossLeaderboardEntry(user_id=1, name="alice", loss_amount=987_654_321_000),)
    )
    _assert_valid_png(data=image)


@pytest.mark.parametrize("row_count", [1, 2, 3, 10])
def test_podium_board_renders_cleanly_for_one_to_ten_rows(row_count: int) -> None:
    """Both podium boards decode cleanly across partial podiums and full top-10 lists."""
    balance_rows = tuple(
        LeaderboardEntry(
            user_id=idx,
            name=f"玩家{idx}",
            balance=100_000 // idx,
            avatar_url=f"https://cdn.test/{idx}.png",
        )
        for idx in range(1, row_count + 1)
    )
    loss_rows = tuple(
        LossLeaderboardEntry(
            user_id=idx,
            name=f"苦主{idx}",
            loss_amount=50_000 // idx,
            avatar_url=f"https://cdn.test/{idx}.png",
        )
        for idx in range(1, row_count + 1)
    )
    avatars = {
        "https://cdn.test/1.png": _solid_png(color=(220, 180, 60)),
        "https://cdn.test/2.png": b"not-a-valid-png",
    }

    _assert_valid_png(
        data=build_balance_leaderboard_board_image(rows=balance_rows, avatars=avatars)
    )
    _assert_valid_png(data=build_loss_leaderboard_board_image(rows=loss_rows, avatars=avatars))


def test_balance_leaderboard_board_image_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated identical board renders reuse the process-local PNG bytes."""
    # A stopped clock, so a slow first render (the font load) cannot outlive the cache entry.
    monkeypatch.setattr("discordbot.cogs.economy.boards.monotonic", lambda: 1_000.0)
    rows = (LeaderboardEntry(user_id=1, name="alice", balance=100),)
    first = build_balance_leaderboard_board_image(rows=rows)

    def fail_render(spec: _RankingBoardSpec, avatars: Mapping[str, bytes] | None = None) -> bytes:
        del spec, avatars
        raise AssertionError("render should be cached")

    monkeypatch.setattr("discordbot.cogs.economy.boards._render_ranking_board_image", fail_render)
    assert build_balance_leaderboard_board_image(rows=rows) == first


def test_board_cache_key_differentiates_avatar_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Different fetched avatar bytes produce distinct cached board renders."""
    monkeypatch.setattr("discordbot.cogs.economy.boards.monotonic", lambda: 1_000.0)
    rows = (
        LeaderboardEntry(
            user_id=1, name="alice", balance=100, avatar_url="https://cdn.test/alice.png"
        ),
    )
    first = build_balance_leaderboard_board_image(
        rows=rows, avatars={"https://cdn.test/alice.png": _solid_png(color=(255, 0, 0))}
    )
    second = build_balance_leaderboard_board_image(
        rows=rows, avatars={"https://cdn.test/alice.png": _solid_png(color=(0, 0, 255))}
    )

    assert first != second
    assert len(_board_image_cache) == 2


def test_an_expired_board_renders_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A board past the TTL is re-rendered rather than served from the cache."""
    rows = (LeaderboardEntry(user_id=1, name="alice", balance=100),)
    build_balance_leaderboard_board_image(rows=rows)
    _age_cached_boards_past_the_ttl()

    calls = 0

    def count_render(spec: _RankingBoardSpec, avatars: Mapping[str, bytes] | None = None) -> bytes:
        nonlocal calls
        calls += 1
        return _render_ranking_board_image(spec=spec, avatars=avatars or {})

    monkeypatch.setattr("discordbot.cogs.economy.boards._render_ranking_board_image", count_render)
    build_balance_leaderboard_board_image(rows=rows)
    assert calls == 1


def test_a_superseded_board_is_evicted_without_a_write_path() -> None:
    """Nothing outside this module reaps the cache, so expiry has to be the size bound.

    A balance change never poisons a cached board: the rows are part of the key, so
    it mints a new entry and abandons the old one. Growth is the only failure mode
    left.
    """
    build_balance_leaderboard_board_image(
        rows=(LeaderboardEntry(user_id=1, name="alice", balance=100),)
    )
    _age_cached_boards_past_the_ttl()
    build_balance_leaderboard_board_image(
        rows=(LeaderboardEntry(user_id=1, name="alice", balance=250),)
    )

    assert len(_board_image_cache) == 1


def _age_cached_boards_past_the_ttl() -> None:
    """Backdates every cached board so the next lookup treats it as expired."""
    aged = monotonic() - _BOARD_IMAGE_CACHE_TTL_SECONDS - 1
    for spec, (_, image) in list(_board_image_cache.items()):
        _board_image_cache[spec] = (aged, image)
