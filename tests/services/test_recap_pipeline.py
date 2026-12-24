"""Unit tests for recap copywriter, artwork fallback, Pillow renderer, and orchestrator."""

from io import BytesIO
from types import SimpleNamespace
import base64
import asyncio
from pathlib import Path
import sqlite3
from datetime import datetime
from collections import Counter

from PIL import Image
import pytest

from discordbot.typings.config import RecapConfig
from discordbot.typings.memory import MemoryFact
from discordbot.typings.models import ModelSettings
from discordbot.utils.timezone import TAIWAN_TIMEZONE
from discordbot.services.memory.store import user_scope, write_fact
from discordbot.services.recap.models import (
    RecapAward,
    MentionStat,
    PeakDayStat,
    UserRecapCopy,
    RecapRadarAxis,
    UserRecapStats,
    CatchphraseStat,
    ChannelActivityStat,
    LinkDomainBreakdown,
)
from discordbot.services.recap.writer import RecapCopyWriter, WrittenRecapCopy
from discordbot.services.recap.artwork import RecapArtworkResult, RecapArtworkGenerator
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.renderer import (
    TARGET_SIZE,
    render_share_card,
    render_user_recap_cards,
    render_user_recap_bundle,
)
from discordbot.services.recap.orchestrator import RecapOrchestrator


def _sample_png_bytes(
    size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (40, 80, 160)
) -> bytes:
    """Builds small valid PNG bytes for fake avatar/artwork fixtures."""
    img = Image.new(mode="RGB", size=size, color=color)
    buf = BytesIO()
    img.save(fp=buf, format="PNG")
    return buf.getvalue()


def _sample_stats(user_id: int = 1010833712956592200) -> UserRecapStats:
    """Returns rich realistic `UserRecapStats` for renderer and writer tests."""
    return UserRecapStats(
        user_id=user_id,
        year=2026,
        username="mai9999",
        display_name="Mai",
        first_message_date="2026-04-21",
        last_message_date="2026-12-24",
        total_msgs=22267,
        total_chars=365061,
        avg_chars=16.4,
        active_days=231,
        longest_streak=126,
        streak_end_date="2026-09-13",
        peak_day=PeakDayStat(date="2026-05-28", count=677, sample_context="聊卡 / 改 21 點"),
        hourly_counts=[
            2001,
            1355,
            552,
            153,
            21,
            5,
            2,
            3,
            57,
            395,
            963,
            962,
            372,
            926,
            1066,
            1052,
            1060,
            1051,
            1248,
            1288,
            1947,
            2085,
            1894,
            1809,
        ],
        monthly_counts=[0, 0, 0, 18, 4249, 4656, 3899, 2241, 2069, 1399, 1024, 2712],
        night_owl_count=4087,
        night_owl_pct=18.4,
        quietest_hours=[6, 7],
        quietest_hours_count=5,
        catchphrases=[
            CatchphraseStat(phrase="笑死", count=1294, share_ratio=0.058),
            CatchphraseStat(phrase="幹", count=770, share_ratio=0.035),
            CatchphraseStat(phrase="真的", count=323, share_ratio=0.015),
            CatchphraseStat(phrase="超好笑", count=139, share_ratio=0.006),
            CatchphraseStat(phrase="牛逼", count=124, share_ratio=0.005),
        ],
        links=LinkDomainBreakdown(
            total_links=1214, threads=841, youtube=101, douyin_tiktok=73, other=199
        ),
        top_channels=[
            ChannelActivityStat(
                channel_id="1",
                channel_name="#飆股割菜農場-已破產",
                count=12482,
                share_pct=56.1,
                rank_in_channel=3,
            ),
            ChannelActivityStat(
                channel_id="2",
                channel_name="#嚴厲斥責-絕不說垃圾話",
                count=9132,
                share_pct=41.0,
                rank_in_channel=2,
            ),
        ],
        top_mentions=[
            MentionStat(user_id="999", display_name="破貓", count=2082),
            MentionStat(user_id="201", display_name="azureazuree", count=213),
            MentionStat(user_id="202", display_name="cowlazzy", count=60),
            MentionStat(user_id="203", display_name="makt1x_owl", count=54),
            MentionStat(user_id="204", display_name="yy.9453", count=45),
        ],
        bot_reply_count=2082,
        bot_usage_rank=18,
        bot_total_ranked_users=1009,
        bot_feature_count=2400,
        bot_feedback_up=45,
        bot_feedback_down=12,
        bot_research_count=8,
    )


def _sample_copy() -> UserRecapCopy:
    """Returns a complete `UserRecapCopy` using memory-driven watchpoints (zero fortune)."""
    return UserRecapCopy(
        annual_title="午夜毒舌教父",
        cover_subtitle="白天調教破貓跟系統架構，半夜坐鎮飆股農場與脆文前線。\n一句「笑死」走天下，今年把破貓操到像共事一樣熟。",
        profile_tags=["#笑死 1,294", "#脆文 841", "#台積電"],
        rank_grade="SSS",
        awards=[
            RecapAward(
                badge="最強執念獎",
                headline="台積電死忠粉",
                kicker="嚴守停損紀律，順便掛暱稱勸退 GOOG 跟 Pixel",
                theme="gold",
            ),
            RecapAward(
                badge="最深悔意獎",
                headline="請 YY 退出台股",
                kicker="上半年叫破貓勸加碼，下半年只求放過對方",
                theme="coral",
            ),
            RecapAward(
                badge="最硬澄清獎",
                headline="純遊戲電子陽痿",
                kicker="開電腦只刷 YouTube 跟抖音，但嚴正聲明不影響其他興趣",
                theme="emerald",
            ),
            RecapAward(
                badge="雙棲肝帝獎",
                headline="2,482 次 Commit",
                kicker="白天改破貓架構，晚上盯勇士薪資上限配脆文",
                theme="cyan",
            ),
        ],
        roast_one_liner="別人在問明牌，你在改我 prompt 順便罵 API；明年繼續帶我飛，但別再叫我勸 YY 買台股了。",
        radar_axes=[
            RecapRadarAxis(label="脆文巡邏", score=96),
            RecapRadarAxis(label="毒舌火力", score=92),
            RecapRadarAxis(label="破貓依賴", score=98),
            RecapRadarAxis(label="凌晨夜貓", score=84),
        ],
        next_year_watchpoints=[
            "台積電續抱戰線 — 紀律停損與對 Pixel 的怨念明年會不會和解",
            "YY 台股後續 — 到底成功勸退沒，破貓明年拒絕再幫忙喊加碼",
            "破貓 2027 進化史 — 今年 2,482 次 commit，看明年還會長出什麼新功能",
        ],
        cover_art_prompt="Stylized dark-neon midnight editorial illustration of a coder with a sleek black cat companion, warm amber and electric cyan rim lighting, strictly zero text, zero letters, zero logos.",
        highlights_art_prompt="Widescreen 16:9 emerald-and-gold editorial montage of glowing code monitors, coffee cup, and a mischievous black cat silhouette, strictly zero text, zero letters, zero logos.",
    )


async def test_writer_uses_usable_memory_only_and_parses_copy(memory_isolated_dir: Path) -> None:
    """`RecapCopyWriter` reads `usable_user_memory` (never `raw.md`/`detail.md`) and parses output."""
    uid = 777
    now = datetime(2026, 12, 24, 15, 0, tzinfo=TAIWAN_TIMEZONE)
    write_fact(
        scope=user_scope(user_id=uid),
        fact=MemoryFact(
            fact_id="1234567890abcdef",
            summary="Coffee habit",
            section="preference",
            durability="stable",
            text="Loves iced americano every afternoon",
            compartment="global",
            owner_id=uid,
            owner_name="Mai",
            created=now,
            last_confirmed=now,
        ),
    )
    user_dir = memory_isolated_dir / str(uid)
    (user_dir / "raw.md").write_text(data="SECRET_RAW_EVIDENCE_MUST_NOT_LEAK\n", encoding="utf-8")
    (user_dir / "detail.md").write_text(
        data="SECRET_DETAIL_EVIDENCE_MUST_NOT_LEAK\n", encoding="utf-8"
    )

    captured_inputs: list[str] = []

    class _FakeResponses:
        async def parse(self, **kwargs: object) -> object:
            inp = kwargs["input"]
            assert isinstance(inp, list)
            captured_inputs.append(str(inp[0]["content"]))
            return SimpleNamespace(
                status="completed",
                output_parsed=_sample_copy(),
                model="gemini-4-neon",
                usage=SimpleNamespace(
                    input_tokens=1000,
                    output_tokens=500,
                    input_tokens_details=SimpleNamespace(cached_tokens=0),
                ),
            )

    fake_client = SimpleNamespace(responses=_FakeResponses())
    writer = RecapCopyWriter(
        client=fake_client,  # type: ignore[arg-type]
        model=ModelSettings(name="gemini-4-neon", effort="medium"),
    )
    written = await writer.write(stats=_sample_stats(user_id=uid))
    assert written.recap_copy.annual_title == "午夜毒舌教父"
    assert written.model_name == "gemini-4-neon"
    assert len(captured_inputs) == 1
    assert "Loves iced americano" in captured_inputs[0]
    assert "SECRET_RAW_EVIDENCE_MUST_NOT_LEAK" not in captured_inputs[0]
    assert "SECRET_DETAIL_EVIDENCE_MUST_NOT_LEAK" not in captured_inputs[0]


async def test_artwork_generator_edit_fallback_and_complete_failure() -> None:
    """Cover edit falls back to text-only generate on error, and degrades to None if both fail."""
    png_b64 = base64.b64encode(_sample_png_bytes()).decode()
    calls: Counter[str] = Counter()

    class _FallbackImages:
        async def edit(self, **kwargs: object) -> object:
            del kwargs
            calls["edit"] += 1
            raise RuntimeError("safety refusal")

        async def generate(self, **kwargs: object) -> object:
            del kwargs
            calls["generate"] += 1
            return SimpleNamespace(data=[SimpleNamespace(b64_json=png_b64)], usage=None)

    gen = RecapArtworkGenerator(
        client=SimpleNamespace(images=_FallbackImages()),  # type: ignore[arg-type]
        image_model=ModelSettings(name="gemini-nano-banana-3"),
    )
    result = await gen.generate_all(
        cover_prompt="night scene",
        highlights_prompt="emerald montage",
        end_user_id="mai9999",
        user_avatar_bytes=_sample_png_bytes(),
    )
    assert result.cover_art is not None
    assert result.highlights_art is not None
    assert calls == Counter({"edit": 1, "generate": 2})

    class _AlwaysFailImages:
        async def edit(self, **kwargs: object) -> object:
            del kwargs
            raise RuntimeError("edit fail")

        async def generate(self, **kwargs: object) -> object:
            del kwargs
            raise RuntimeError("gen fail")

    fail_gen = RecapArtworkGenerator(
        client=SimpleNamespace(images=_AlwaysFailImages()),  # type: ignore[arg-type]
        image_model=ModelSettings(name="gemini-nano-banana-3"),
    )
    degraded = await fail_gen.generate_all(
        cover_prompt="night scene",
        highlights_prompt="emerald montage",
        end_user_id="mai9999",
        user_avatar_bytes=_sample_png_bytes(),
    )
    assert degraded.cover_art is None
    assert degraded.highlights_art is None


def test_renderer_outputs_valid_1080x1620_pngs_rich_and_empty() -> None:
    """All 5 story cards plus `share_card.png` render to exact 1080x1620 PNGs for rich and edge inputs."""
    cards, share = render_user_recap_bundle(
        stats=_sample_stats(),
        copy=_sample_copy(),
        cover_art=_sample_png_bytes(size=(540, 810), color=(30, 20, 60)),
        highlights_art=_sample_png_bytes(size=(640, 360), color=(14, 60, 48)),
        user_avatar=_sample_png_bytes(size=(128, 128), color=(200, 120, 40)),
        bot_avatar=_sample_png_bytes(size=(128, 128), color=(20, 20, 30)),
    )
    assert len(cards) == 5
    for payload in [*cards, share]:
        assert payload[:8] == b"\x89PNG\r\n\x1a\n"
        with Image.open(BytesIO(payload)) as img:
            assert img.size == TARGET_SIZE

    # Edge case: minimal/empty stats, None artwork, and corrupt avatar bytes must still render cleanly.
    empty_stats = UserRecapStats(user_id=999, year=2026)
    empty_cards = render_user_recap_cards(
        stats=empty_stats,
        copy=_sample_copy(),
        cover_art=None,
        highlights_art=None,
        user_avatar=b"not-a-valid-image",
        bot_avatar=b"corrupt",
    )
    empty_share = render_share_card(
        stats=empty_stats, copy=_sample_copy(), cover_art=None, user_avatar=b"bad", bot_avatar=None
    )
    assert len(empty_cards) == 5
    for payload in [*empty_cards, empty_share]:
        with Image.open(BytesIO(payload)) as img:
            assert img.size == TARGET_SIZE


def _seed_simple_messages(path: Path, counts: dict[int, int]) -> None:
    """Seeds `messages.db` with `count` 2026 messages per user ID."""
    with sqlite3.connect(database=path) as conn:
        conn.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                discord_message_id TEXT,
                source_type TEXT NOT NULL,
                author TEXT,
                author_id TEXT,
                content TEXT,
                created_at TEXT,
                channel_name TEXT,
                channel_id TEXT,
                attachments TEXT,
                stickers TEXT
            )
            """
        )
        rows = []
        seq = 1
        for uid, cnt in counts.items():
            for i in range(cnt):
                rows.append((
                    f"m{seq}",
                    "guild",
                    f"user_{uid}",
                    str(uid),
                    "笑死",
                    f"2026-06-{(i % 20) + 1:02d} 12:00:00",
                    "channel_general_10",
                    "10",
                ))
                seq += 1
        conn.executemany(
            """
            INSERT INTO messages
                (discord_message_id, source_type, author, author_id, content, created_at, channel_name, channel_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _build_test_orchestrator(  # noqa: PLR0913 -- test harness wiring
    tmp_path: Path,
    msg_db: Path,
    rep_db: Path,
    attempts_by_user: dict[int, int],
    notified: list[tuple[int, int, int]],
    concurrency_tracker: list[int],
    fail_first_uid: int | None = None,
) -> RecapOrchestrator:
    """Constructs a stubbed `RecapOrchestrator` for fast deterministic tests."""
    active = 0

    class _StubWriter(RecapCopyWriter):
        async def write(self, stats: UserRecapStats) -> WrittenRecapCopy:
            nonlocal active
            active += 1
            concurrency_tracker[0] = max(concurrency_tracker[0], active)
            try:
                attempts_by_user[stats.user_id] = attempts_by_user.get(stats.user_id, 0) + 1
                await asyncio.sleep(delay=0.01)
                if stats.user_id == fail_first_uid and attempts_by_user[stats.user_id] == 1:
                    raise RuntimeError("transient upstream 503")
                return WrittenRecapCopy(
                    recap_copy=_sample_copy(), model_name="fake-model", cost_usd=0.01
                )
            finally:
                active -= 1

    class _StubArtwork(RecapArtworkGenerator):
        async def generate_all(
            self,
            cover_prompt: str,
            highlights_prompt: str,
            end_user_id: str,
            user_avatar_bytes: bytes | None = None,
            bot_avatar_bytes: bytes | None = None,
        ) -> RecapArtworkResult:
            del cover_prompt, highlights_prompt, end_user_id, user_avatar_bytes, bot_avatar_bytes
            return RecapArtworkResult(
                cover_art=None, highlights_art=None, image_model_name="fake-img", cost_usd=0.02
            )

    async def _on_ready(user_id: int, year: int, paths: list[Path], meta: object) -> bool:
        del meta
        notified.append((user_id, year, len(paths)))
        return True

    config = RecapConfig(
        enabled=True,
        directory=str(tmp_path / "recaps"),
        generation_month=12,
        prewarm_enabled=True,
        prewarm_start_day=20,
        min_messages=100,
        manual_min_messages=5,
        max_concurrency=2,
        max_retries=3,
        max_prompt_shows=2,
    )
    fake_client = SimpleNamespace()
    return RecapOrchestrator(
        database=RecapDatabase(),
        storage=RecapStorage(root_dir=tmp_path / "recaps"),
        config_provider=lambda: config,
        messages_db_path=msg_db,
        reply_db_path=rep_db,
        writer=_StubWriter(client=fake_client),  # type: ignore[arg-type]
        artwork_generator=_StubArtwork(client=fake_client),  # type: ignore[arg-type]
        on_ready_callback=_on_ready,
        now_provider=lambda: datetime(2026, 12, 24, 15, 0, tzinfo=TAIWAN_TIMEZONE),
        retry_base_delay_seconds=0.0,
    )


async def test_orchestrator_gates_retry_and_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies eligibility/month gates, retry backoff, DM callback, and ready-footer cap."""
    fake_png = _sample_png_bytes(size=(16, 16))
    monkeypatch.setattr(
        "discordbot.services.recap.orchestrator.render_user_recap_bundle",
        lambda **_kwargs: ([fake_png] * 5, fake_png),
    )
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "reply.db"
    _seed_simple_messages(path=msg_db, counts={101: 120, 103: 10, 104: 2})

    attempts_by_user: dict[int, int] = {}
    notified: list[tuple[int, int, int]] = []
    max_active = [0]
    orchestrator = _build_test_orchestrator(
        tmp_path=tmp_path,
        msg_db=msg_db,
        rep_db=rep_db,
        attempts_by_user=attempts_by_user,
        notified=notified,
        concurrency_tracker=max_active,
        fail_first_uid=103,
    )

    assert await orchestrator.ensure_user_recap(user_id=104, year=2026) == "ineligible"
    closed_orch = orchestrator.model_copy(
        update={"now_provider": lambda: datetime(2026, 11, 15, 12, 0, tzinfo=TAIWAN_TIMEZONE)}
    )
    assert await closed_orch.ensure_user_recap(user_id=103, year=2026) == "closed"
    assert await closed_orch.maybe_prewarm_user(user_id=101, year=2026) is False

    assert (
        await orchestrator.ensure_user_recap(user_id=103, year=2026, notify_on_ready=True)
        == "queued"
    )
    await orchestrator.wait_for_all()

    rec103 = await orchestrator.database.get_record(scope_type="user", scope_id=103, year=2026)
    assert rec103 is not None
    assert rec103.status == "ready"
    assert rec103.attempts == 2
    assert attempts_by_user[103] == 2
    assert notified == [(103, 2026, 5)]
    assert (
        orchestrator.storage.load_share_card_path(scope_type="user", scope_id=103, year=2026)
        is not None
    )
    assert await orchestrator.ensure_user_recap(user_id=103, year=2026) == "ready"

    f1 = await orchestrator.consume_ready_footer(user_id=103, year=2026)
    f2 = await orchestrator.consume_ready_footer(user_id=103, year=2026)
    f3 = await orchestrator.consume_ready_footer(user_id=103, year=2026)
    assert f1 is not None
    assert "2026" in f1
    assert "`/recap`" in f1
    assert f2 is not None
    assert f3 is None
    await orchestrator.shutdown()


async def test_orchestrator_batch_prewarm_and_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies batch prewarm dry-run, concurrency cap, skip-ready, and `force=True` regeneration."""
    fake_png = _sample_png_bytes(size=(16, 16))
    monkeypatch.setattr(
        "discordbot.services.recap.orchestrator.render_user_recap_bundle",
        lambda **_kwargs: ([fake_png] * 5, fake_png),
    )
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "reply.db"
    _seed_simple_messages(path=msg_db, counts={101: 120, 102: 120, 103: 10})

    attempts_by_user: dict[int, int] = {}
    notified: list[tuple[int, int, int]] = []
    max_active = [0]
    orchestrator = _build_test_orchestrator(
        tmp_path=tmp_path,
        msg_db=msg_db,
        rep_db=rep_db,
        attempts_by_user=attempts_by_user,
        notified=notified,
        concurrency_tracker=max_active,
    )

    dry = await orchestrator.prewarm_all_eligible(year=2026, dry_run=True)
    assert dry.dry_run is True
    assert set(dry.user_ids) == {101, 102}
    assert dry.generated == 0

    report = await orchestrator.prewarm_all_eligible(year=2026, concurrency=2)
    assert report.eligible_count == 2
    assert report.generated == 2
    assert report.failed == 0
    assert report.skipped_ready == 0
    assert report.total_cost_usd == pytest.approx(expected=0.06)
    assert max_active[0] <= 2

    skipped = await orchestrator.prewarm_all_eligible(year=2026)
    assert skipped.skipped_ready == 2
    assert skipped.generated == 0

    forced = await orchestrator.prewarm_all_eligible(year=2026, user_ids=[101], force=True)
    assert forced.generated == 1
    assert forced.skipped_ready == 0
    await orchestrator.shutdown()


async def test_orchestrator_concurrency_override_and_injected_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`prewarm_all_eligible(concurrency=N)` exceeds `config.max_concurrency`, and injected `client` is preserved."""
    fake_png = _sample_png_bytes(size=(16, 16))
    monkeypatch.setattr(
        "discordbot.services.recap.orchestrator.render_user_recap_bundle",
        lambda **_kwargs: ([fake_png] * 5, fake_png),
    )
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "reply.db"
    _seed_simple_messages(path=msg_db, counts={201: 120, 202: 120, 203: 120})

    barrier = asyncio.Barrier(parties=3)
    closed_calls = 0

    class _FakeClient:
        async def close(self) -> None:
            nonlocal closed_calls
            closed_calls += 1

    class _BarrierWriter(RecapCopyWriter):
        async def write(self, stats: UserRecapStats) -> WrittenRecapCopy:
            del stats
            await barrier.wait()
            return WrittenRecapCopy(recap_copy=_sample_copy(), model_name="fake", cost_usd=0.0)

    class _StubArtwork(RecapArtworkGenerator):
        async def generate_all(
            self,
            cover_prompt: str,
            highlights_prompt: str,
            end_user_id: str,
            user_avatar_bytes: bytes | None = None,
            bot_avatar_bytes: bytes | None = None,
        ) -> RecapArtworkResult:
            del cover_prompt, highlights_prompt, end_user_id, user_avatar_bytes, bot_avatar_bytes
            return RecapArtworkResult(cover_art=None, highlights_art=None, image_model_name="fake")

    injected_client = _FakeClient()
    low_cap_config = RecapConfig(
        directory=str(tmp_path / "recaps"), min_messages=100, max_concurrency=1, max_retries=1
    )
    orchestrator = RecapOrchestrator(
        database=RecapDatabase(),
        storage=RecapStorage(root_dir=tmp_path / "recaps"),
        config_provider=lambda: low_cap_config,
        messages_db_path=msg_db,
        reply_db_path=rep_db,
        client=injected_client,  # type: ignore[arg-type]
        writer=_BarrierWriter(client=injected_client),  # type: ignore[arg-type]
        artwork_generator=_StubArtwork(client=injected_client),  # type: ignore[arg-type]
        retry_base_delay_seconds=0.0,
    )
    assert orchestrator.client is injected_client
    report = await orchestrator.prewarm_all_eligible(year=2026, concurrency=3)
    assert report.generated == 3
    await orchestrator.shutdown()
    # Caller-injected client stays open for its owner; only self-owned clients close on shutdown.
    assert closed_calls == 0
