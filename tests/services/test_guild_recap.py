"""Unit tests for the Discord-free Guild Annual Recap backend engine."""

from io import BytesIO
from types import SimpleNamespace
import base64
from typing import TYPE_CHECKING, cast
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
from discordbot.services.memory.store import user_scope, write_fact, server_scope
from discordbot.services.recap.models import (
    RecapAward,
    GuildRecapCopy,
    RecapRadarAxis,
    CatchphraseStat,
    GuildRecapStats,
    GuildTalkerStat,
    GuildChannelStat,
    GuildPeakDayStat,
    GuildFetchContext,
    GuildLinkDomainBreakdown,
)
from discordbot.services.recap.writer import (
    RecapCopyWriter,
    WrittenGuildRecapCopy,
    draft_guild_recap_copy,
)
from discordbot.services.recap.artwork import (
    RecapArtworkResult,
    RecapArtworkGenerator,
    generate_guild_recap_artwork,
)
from discordbot.services.recap.storage import RecapStorage
from discordbot.services.recap.database import RecapDatabase
from discordbot.services.recap.renderer import TARGET_SIZE
from discordbot.services.recap.guild_stats import (
    list_eligible_guild_ids,
    collect_guild_recap_stats,
    count_guild_human_messages,
)
from discordbot.services.recap.orchestrator import RecapOrchestrator
from discordbot.services.recap.guild_renderer import (
    render_guild_share_card,
    render_guild_recap_cards,
    render_guild_recap_bundle,
)

if TYPE_CHECKING:
    from openai import AsyncOpenAI


def _sample_png_bytes(
    size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (180, 42, 68)
) -> bytes:
    """Builds compact valid PNG bytes for fake icon, avatar, and artwork fixtures."""
    img = Image.new(mode="RGB", size=size, color=color)
    buf = BytesIO()
    img.save(fp=buf, format="PNG")
    return buf.getvalue()


def _sample_guild_stats(guild_id: int = 981592566208282634) -> GuildRecapStats:
    """Returns rich realistic `GuildRecapStats` matching the design reference shape."""
    return GuildRecapStats(
        guild_id=guild_id,
        year=2026,
        guild_name="Final Fantasy XIV 日服交流社群",
        member_count=178,
        first_message_date="2026-01-01",
        last_message_date="2026-12-24",
        total_human_msgs=198856,
        excluded_bot_msgs=9497,
        total_chars=4530000,
        avg_chars=22.8,
        active_human_members=80,
        active_days=339,
        longest_streak=151,
        streak_end_date="2026-12-24",
        peak_day=GuildPeakDayStat(
            date="2026-08-05",
            count=2543,
            peak_hour=0,
            peak_hour_count=817,
            sample_context="台股大跌 / 絕歐開荒",
        ),
        peak_hour=18,
        peak_hour_count=15779,
        hourly_counts=[
            9235,
            5120,
            2890,
            1540,
            820,
            310,
            211,
            640,
            1890,
            3200,
            5400,
            8100,
            11200,
            9800,
            12400,
            13900,
            13400,
            14200,
            15779,
            14100,
            13500,
            12800,
            10600,
            8021,
        ],
        monthly_counts=[420, 610, 4300, 980, 1120, 1240, 4300, 44100, 40200, 36400, 34200, 34100],
        night_owl_count=20347,
        night_owl_pct=10.2,
        quietest_hours=[5, 6],
        quietest_hours_count=521,
        top_channels=[
            GuildChannelStat(
                channel_id="1001",
                channel_name="#嚴厲斥責-絕不說垃圾話",
                message_count=131842,
                share_pct=66.3,
            ),
            GuildChannelStat(
                channel_id="1002",
                channel_name="#飆股割菜農場",
                message_count=41200,
                share_pct=20.7,
            ),
        ],
        top_talkers=[
            GuildTalkerStat(
                user_id=101,
                display_name="汪董",
                username="azureazuree",
                message_count=21992,
                share_pct=11.1,
            ),
            GuildTalkerStat(
                user_id=102,
                display_name="變狗",
                username="bangdog0u0",
                message_count=21485,
                share_pct=10.8,
            ),
            GuildTalkerStat(
                user_id=103,
                display_name="黑貓",
                username="yuuki._.b",
                message_count=17887,
                share_pct=9.0,
            ),
            GuildTalkerStat(
                user_id=104,
                display_name="amd",
                username="amdaz0218",
                message_count=17689,
                share_pct=8.9,
            ),
            GuildTalkerStat(
                user_id=105,
                display_name="王西米",
                username="makt1x_owl",
                message_count=15433,
                share_pct=7.8,
            ),
        ],
        top_talkers_share_pct=47.5,
        catchphrases=[
            CatchphraseStat(phrase="幹", count=2167, share_ratio=0.011),
            CatchphraseStat(phrase="真的", count=1720, share_ratio=0.009),
            CatchphraseStat(phrase="笑死", count=1243, share_ratio=0.006),
            CatchphraseStat(phrase="超好笑", count=674, share_ratio=0.003),
            CatchphraseStat(phrase="土豆", count=645, share_ratio=0.003),
        ],
        links=GuildLinkDomainBreakdown(
            total_links=18064,
            twitter_x=4950,
            youtube=2903,
            bilibili=2440,
            threads=1820,
            douyin_tiktok=951,
            other=5000,
        ),
        bot_feature_count=4959,
        bot_guild_rank=4,
        bot_total_ranked_guilds=200,
        bot_reply_count=4403,
        bot_feedback_up=95,
        bot_feedback_total=115,
    )


def _sample_guild_copy() -> GuildRecapCopy:
    """Returns a complete `GuildRecapCopy` with zero fortune/占卜 content."""
    return GuildRecapCopy(
        annual_title="掛羊頭賣幹話聖地",
        cover_subtitle=(
            "招牌寫著 FF14，主頻道叫「絕不說垃圾話」，結果整年狂刷十三萬則幹話。\n"
            "白天看盤聊遊戲、晚上召喚破貓開公審，全站最耐噴的頂級互嗆戰區。"
        ),
        awards=[
            RecapAward(
                badge="年度反指標獎",
                headline="歪歪每日一哭",
                kicker="連群組橫幅都在連署請 YY 退出台股",
                theme="gold",
            ),
            RecapAward(
                badge="最強公審文化獎",
                headline="@破貓 評價一下",
                kicker="越罵越爽，破貓直接變全群嘴臭代打",
                theme="coral",
            ),
            RecapAward(
                badge="年度活體迷因獎",
                headline="土豆的發光屁眼",
                kicker="「土豆」飆 645 次，強闖全群前五",
                theme="emerald",
            ),
            RecapAward(
                badge="最硬調教實驗獎",
                headline="女僕破貓與老汪",
                kicker="汪董狂上壓力調教，照樣被破貓反殺",
                theme="cyan",
            ),
        ],
        one_liner_roast="招牌掛 FF14 卻滿坑股災與公審，全站最耐噴的瘋人院非你們莫屬；明年繼續 @ 我，但別再拿女僕裝洗我腦。",
        radar_axes=[
            RecapRadarAxis(label="嘴臭抗性", score=99),
            RecapRadarAxis(label="幹話產量", score=96),
            RecapRadarAxis(label="破貓依賴", score=94),
            RecapRadarAxis(label="連結轟炸", score=91),
        ],
        rank_grade="SSS",
        next_year_watchpoints=[
            "歪歪明年再進場台股，伺服器橫幅會不會又被換成新版連署書",
            "國際絕本團與 FF14 新版本開荒，這次能不能少互噴兩句先過本",
            "汪董跟群友明年又會端出什麼新劇本，繼續給破貓上壓力測試",
        ],
        cover_art_prompt=(
            "Dark crimson and amber editorial guild poster fusing a glowing meteor emblem with a "
            "smug black cat companion amid neon candlestick silhouettes, dark negative space top "
            "and bottom, strictly zero text, zero letters, zero numbers, zero logos."
        ),
        highlights_art_prompt=(
            "Widescreen 16:9 emerald-and-gold editorial banner montage of glowing market charts, "
            "gaming raids, and a mischievous black cat silhouette, strictly zero text, zero "
            "letters, zero numbers, zero logos."
        ),
    )


def _seed_guild_messages_db(path: Path) -> None:
    """Seeds `messages.db` covering TZ bounds, bot rows, other-guild channels, and legacy rows."""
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
        conn.execute(
            "CREATE INDEX ix_messages_channel_id_created_at ON messages (channel_id, created_at)"
        )
        rows = [
            # Excluded: 2025-12-31 15:59:59 UTC == 2025-12-31 23:59:59 TPE.
            (
                "m0",
                "guild",
                "alice",
                "101",
                "笑死",
                "2025-12-31 15:59:59",
                "channel_main_500",
                "500",
            ),
            # Included: 2025-12-31 16:00:00 UTC == 2026-01-01 00:00:00 TPE (hour 0, night owl).
            (
                "m1",
                "guild",
                "alice",
                "101",
                "笑死 https://x.com/foo/status/1",
                "2025-12-31 16:00:00",
                "channel_main_500",
                "500",
            ),
            # 2026-01-02 18:10:00 TPE (2026-01-02 10:10:00 UTC) -> peak day (4 human msgs), peak hour 18.
            (
                "m2",
                "guild",
                "alice",
                "101",
                "笑死 https://youtu.be/abc",
                "2026-01-02 10:10:00",
                "channel_main_500",
                "500",
            ),
            (
                "m3",
                "guild",
                "bob",
                "102",
                "笑死 https://www.bilibili.com/video/BV1",
                "2026-01-02 10:15:00",
                "channel_main_500",
                "500",
            ),
            # Legacy row (`author_id == channel_id`) uniquely attributed to `alice` (101)!
            (
                "m4",
                "guild",
                "alice",
                "500",
                "真的 https://www.threads.net/@u/post/1",
                "2026-01-02 10:20:00",
                "channel_main_500",
                "500",
            ),
            # Legacy row (`author_id == channel_id`) for `pomaobot` (999) -> attributed to bot and EXCLUDED!
            (
                "m5",
                "guild",
                "pomaobot",
                "500",
                "我是破貓舊訊息",
                "2026-01-02 10:25:00",
                "channel_main_500",
                "500",
            ),
            # Valid bot row (999) -> EXCLUDED, teaches unique map `pomaobot -> 999`.
            (
                "m6",
                "guild",
                "pomaobot",
                "999",
                "嘴臭回覆",
                "2026-01-02 10:26:00",
                "channel_main_500",
                "500",
            ),
            # Legacy row with UNKNOWN author `ghost` -> excluded from Top 5 talkers, never shows uid 500!
            (
                "m7",
                "guild",
                "ghost",
                "500",
                "真的 https://cdn.discordapp.com/attachments/1/2/a.png",
                "2026-01-02 10:30:00",
                "channel_main_500",
                "500",
            ),
            # Ambiguous username `twin` shared by 103 and 104 + a legacy row for `twin` (must NOT attribute!).
            (
                "m8",
                "guild",
                "twin",
                "103",
                "hello",
                "2026-01-03 10:00:00",
                "channel_sub_501",
                "501",
            ),
            (
                "m9",
                "guild",
                "twin",
                "104",
                "hello",
                "2026-01-03 10:01:00",
                "channel_sub_501",
                "501",
            ),
            (
                "m10",
                "guild",
                "twin",
                "501",
                "真的",
                "2026-01-03 10:02:00",
                "channel_sub_501",
                "501",
            ),
            # Different guild's channel 9999 -> MUST BE IGNORED.
            (
                "m11",
                "guild",
                "outsider",
                "888",
                "noise",
                "2026-01-02 10:00:00",
                "channel_other_9999",
                "9999",
            ),
            # Boundary: 2026-12-31 16:00:00 UTC == 2027-01-01 00:00:00 TPE -> MUST BE EXCLUDED.
            (
                "m12",
                "guild",
                "alice",
                "101",
                "明年見",
                "2026-12-31 16:00:00",
                "channel_main_500",
                "500",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO messages
                (discord_message_id, source_type, author, author_id, content, created_at, channel_name, channel_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def _seed_guild_reply_db(path: Path) -> None:
    """Seeds `reply.db` using native Taipei timestamps across multiple guilds + DMs."""
    with sqlite3.connect(database=path) as conn:
        conn.execute(
            "CREATE TABLE reply_user (user_id INTEGER PRIMARY KEY, username TEXT, global_name TEXT)"
        )
        conn.execute(
            "CREATE TABLE feature_usage (id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER, user_id INTEGER, at TEXT)"
        )
        conn.execute(
            "CREATE TABLE reply_turn (reply_message_id INTEGER PRIMARY KEY, guild_id INTEGER, author_id INTEGER, created_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE reply_feedback (reply_message_id INTEGER, user_id INTEGER, vote TEXT, reason_tag TEXT, created_at TEXT)"
        )
        conn.executemany(
            "INSERT INTO reply_user (user_id, username, global_name) VALUES (?, ?, ?)",
            [(101, "alice", "愛麗絲"), (102, "bob", "鮑伯")],
        )
        usage_rows: list[tuple[int | None, int, str]] = []
        # Guild 700: 150 uses across 4 users -> rank #1, eligible.
        for i in range(150):
            usage_rows.append((700, 101 + (i % 4), f"2026-03-{(i % 28) + 1:02d} 12:00:00"))
        # Guild 701 (target): 120 uses across 3 users -> rank #2, eligible.
        for i in range(120):
            usage_rows.append((701, 201 + (i % 3), f"2026-04-{(i % 28) + 1:02d} 12:00:00"))
        # Guild 701 previous year TPE -> excluded from 2026.
        usage_rows.append((701, 201, "2025-12-31 23:59:59"))
        # Guild 702: 200 uses by ONLY 2 users (solo/duo private server) -> MUST be filtered out!
        for i in range(200):
            usage_rows.append((702, 301 + (i % 2), f"2026-05-{(i % 28) + 1:02d} 12:00:00"))
        # DM rows (guild_id IS NULL) -> ignored.
        for i in range(150):
            usage_rows.append((None, 401 + (i % 5), "2026-06-01 12:00:00"))
        conn.executemany(
            "INSERT INTO feature_usage (guild_id, user_id, at) VALUES (?, ?, ?)", usage_rows
        )

        conn.executemany(
            "INSERT INTO reply_turn (reply_message_id, guild_id, author_id, created_at) VALUES (?, ?, ?, ?)",
            [
                (1, 701, 101, "2026-01-01 00:10:00"),
                (2, 701, 102, "2026-02-01 12:00:00"),
                (3, 700, 101, "2026-02-01 12:00:00"),
                (4, 701, 101, "2025-12-31 23:50:00"),
            ],
        )
        conn.executemany(
            "INSERT INTO reply_feedback (reply_message_id, user_id, vote, reason_tag, created_at) VALUES (?, ?, ?, ?, ?)",
            [
                (1, 101, "up", None, "2026-01-01 00:12:00"),
                (2, 102, "down", "tone", "2026-02-01 12:05:00"),
                (2, 101, "down", "regen", "2026-02-01 12:06:00"),  # synthetic regen excluded
                (3, 101, "up", None, "2026-02-01 12:07:00"),  # other guild excluded
            ],
        )


async def test_guild_stats_attribution_bot_exclusion_and_eligibility(tmp_path: Path) -> None:
    """Verifies legacy attribution, bot exclusion, dual-TZ bounds, and solo-server filtering."""
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "reply.db"
    _seed_guild_messages_db(path=msg_db)
    _seed_guild_reply_db(path=rep_db)

    # Guild 702 has 200 uses but only 2 distinct users -> excluded by min_active_users=3!
    eligible = await list_eligible_guild_ids(
        year=2026, min_usage=100, min_active_users=3, reply_db_path=rep_db
    )
    assert eligible == [700, 701]

    ctx = GuildFetchContext(
        guild_name="測試群組", member_count=50, channel_ids=[500, 501], bot_user_ids=[999]
    )
    assert (
        await count_guild_human_messages(
            channel_ids=[500, 501], year=2026, bot_user_ids=[999], messages_db_path=msg_db
        )
        >= 8
    )

    stats = await collect_guild_recap_stats(
        guild_id=701, year=2026, context=ctx, messages_db_path=msg_db, reply_db_path=rep_db
    )
    # Human messages: m1, m2, m3, m4 (alice legacy), m7 (ghost legacy), m8, m9, m10 (ambiguous legacy) = 8.
    # Excluded bot messages: m5 (pomaobot legacy attributed to 999) + m6 (valid 999) = 2.
    assert stats.total_human_msgs == 8
    assert stats.excluded_bot_msgs == 2
    assert (
        stats.active_human_members == 4
    )  # 101, 102, 103, 104 (never channel IDs 500/501 or bot 999)
    assert stats.first_message_date == "2026-01-01"
    assert stats.last_message_date == "2026-01-03"
    assert stats.longest_streak == 3

    # Talkers: alice (101) has 3 (m1 + m2 + legacy m4); channel IDs 500/501 and bot 999 never appear.
    talker_map = {t.user_id: t for t in stats.top_talkers}
    assert 500 not in talker_map
    assert 501 not in talker_map
    assert 999 not in talker_map
    assert talker_map[101].display_name == "愛麗絲"
    assert talker_map[101].message_count == 3
    assert talker_map[102].message_count == 1
    assert talker_map[103].message_count == 1
    assert talker_map[104].message_count == 1

    # Peak day: 2026-01-02 (4 msgs, all in hour 18 TPE).
    assert stats.peak_day is not None
    assert stats.peak_day.date == "2026-01-02"
    assert stats.peak_day.count == 4
    assert stats.peak_day.peak_hour == 18
    assert stats.peak_day.peak_hour_count == 4
    assert stats.peak_hour == 18

    # Links: 1 X, 1 YouTube, 1 Bilibili, 1 Threads (Discord CDN ignored).
    assert stats.links.total_links == 4
    assert stats.links.twitter_x == 1
    assert stats.links.youtube == 1
    assert stats.links.bilibili == 1
    assert stats.links.threads == 1

    # Catchphrases: 笑死 (3), 真的 (3).
    phrases = {c.phrase: c.count for c in stats.catchphrases}
    assert phrases["笑死"] == 3
    assert phrases["真的"] == 3

    # reply.db metrics filtered to guild 701 with native TPE bounds.
    # Ranked guilds in feature_usage: 702 (200), 700 (150), 701 (120) -> rank #3 / 3.
    assert stats.bot_feature_count == 120
    assert stats.bot_guild_rank == 3
    assert stats.bot_total_ranked_guilds == 3
    assert stats.bot_reply_count == 2
    assert stats.bot_feedback_up == 1
    assert stats.bot_feedback_total == 2  # excludes synthetic 'regen' and other guild


async def test_guild_writer_reads_usable_server_memory_only(memory_isolated_dir: Path) -> None:
    """`draft_guild_recap_copy` reads ONLY `usable_server_memory`, never user/DM or raw/detail files."""
    gid = 888001
    uid = 555001
    now = datetime(2026, 12, 24, 15, 0, tzinfo=TAIWAN_TIMEZONE)

    # Seed public server memory fact.
    write_fact(
        scope=server_scope(server_id=gid),
        fact=MemoryFact(
            fact_id="aaaabbbbccccdddd",
            summary="Server meme",
            section="culture",
            durability="stable",
            text="PUBLIC_SERVER_LORE_POTATO_MEME",
            compartment="global",
            owner_id=gid,
            owner_name="TestGuild",
            created=now,
            last_confirmed=now,
        ),
    )
    server_dir = memory_isolated_dir / server_scope(server_id=gid)
    server_dir.mkdir(parents=True, exist_ok=True)
    (server_dir / "raw.md").write_text(data="SECRET_SERVER_RAW_DO_NOT_LEAK\n", encoding="utf-8")
    (server_dir / "detail.md").write_text(
        data="SECRET_SERVER_DETAIL_DO_NOT_LEAK\n", encoding="utf-8"
    )

    # Seed personal global & DM user memory that MUST NEVER leak into guild recap!
    write_fact(
        scope=user_scope(user_id=uid),
        fact=MemoryFact(
            fact_id="1111222233334444",
            summary="Private user secret",
            section="fact",
            durability="stable",
            text="PRIVATE_USER_DM_SECRET_DO_NOT_LEAK",
            compartment="dm",
            owner_id=uid,
            owner_name="Alice",
            created=now,
            last_confirmed=now,
        ),
    )

    captured_inputs: list[str] = []
    captured_instructions: list[str] = []

    class _FakeResponses:
        async def parse(self, **kwargs: object) -> object:
            captured_instructions.append(str(kwargs["instructions"]))
            inp = kwargs["input"]
            assert isinstance(inp, list)
            captured_inputs.append(str(inp[0]["content"]))
            assert kwargs["text_format"] is GuildRecapCopy
            return SimpleNamespace(
                status="completed",
                output_parsed=_sample_guild_copy(),
                model="gemini-4-neon",
                usage=SimpleNamespace(
                    input_tokens=1200,
                    output_tokens=600,
                    input_tokens_details=SimpleNamespace(cached_tokens=0),
                ),
            )

    fake_client = cast("AsyncOpenAI", SimpleNamespace(responses=_FakeResponses()))
    written = await draft_guild_recap_copy(
        client=fake_client,
        stats=_sample_guild_stats(guild_id=gid),
        model=ModelSettings(name="gemini-4-neon", effort="medium"),
    )
    assert written.recap_copy.annual_title == "掛羊頭賣幹話聖地"
    assert len(captured_inputs) == 1
    assert "PUBLIC_SERVER_LORE_POTATO_MEME" in captured_inputs[0]
    assert "SECRET_SERVER_RAW_DO_NOT_LEAK" not in captured_inputs[0]
    assert "SECRET_SERVER_DETAIL_DO_NOT_LEAK" not in captured_inputs[0]
    assert "PRIVATE_USER_DM_SECRET_DO_NOT_LEAK" not in captured_inputs[0]
    assert "fortune-telling" in captured_instructions[0]


async def test_guild_artwork_fusion_fallback_and_degradation() -> None:
    """Guild cover fuses icon+bot via `images.edit`, falls back to generate, and degrades to None."""
    png_b64 = base64.b64encode(_sample_png_bytes()).decode()
    calls: Counter[str] = Counter()

    class _FallbackImages:
        async def edit(self, **kwargs: object) -> object:
            imgs = kwargs["image"]
            assert isinstance(imgs, list)
            assert len(imgs) == 2
            calls["edit"] += 1
            raise RuntimeError("edit refused")

        async def generate(self, **kwargs: object) -> object:
            del kwargs
            calls["generate"] += 1
            return SimpleNamespace(data=[SimpleNamespace(b64_json=png_b64)], usage=None)

    res = await generate_guild_recap_artwork(
        client=cast("AsyncOpenAI", SimpleNamespace(images=_FallbackImages())),
        cover_prompt="guild cover",
        highlights_prompt="guild banner",
        guild_id=701,
        guild_icon_bytes=_sample_png_bytes(),
        bot_avatar_bytes=_sample_png_bytes(),
        image_model=ModelSettings(name="gemini-nano-banana-3"),
    )
    assert res.cover_art is not None
    assert res.highlights_art is not None
    assert calls == Counter({"edit": 1, "generate": 2})

    class _AlwaysFailImages:
        async def edit(self, **kwargs: object) -> object:
            del kwargs
            raise RuntimeError("edit fail")

        async def generate(self, **kwargs: object) -> object:
            del kwargs
            raise RuntimeError("gen fail")

    degraded = await generate_guild_recap_artwork(
        client=cast("AsyncOpenAI", SimpleNamespace(images=_AlwaysFailImages())),
        cover_prompt="guild cover",
        highlights_prompt="guild banner",
        guild_id=701,
        guild_icon_bytes=_sample_png_bytes(),
        image_model=ModelSettings(name="gemini-nano-banana-3"),
    )
    assert degraded.cover_art is None
    assert degraded.highlights_art is None


def test_guild_renderer_produces_six_1080x1620_pngs_with_and_without_art() -> None:
    """All 5 guild story cards + `share_card.png` render at 1080x1620 for rich, fallback, and empty inputs."""
    stats = _sample_guild_stats()
    copy = _sample_guild_copy()
    icon = _sample_png_bytes(size=(128, 128), color=(210, 30, 50))
    bot = _sample_png_bytes(size=(128, 128), color=(240, 210, 120))
    avatars = {
        101: _sample_png_bytes(size=(96, 96), color=(230, 120, 180)),
        102: _sample_png_bytes(size=(96, 96), color=(80, 160, 210)),
    }

    # With AI cover + highlights art
    cards_art, share_art = render_guild_recap_bundle(
        stats=stats,
        copy=copy,
        cover_art=_sample_png_bytes(size=(540, 810), color=(45, 16, 38)),
        highlights_art=_sample_png_bytes(size=(640, 360), color=(14, 52, 42)),
        guild_icon=icon,
        bot_avatar=bot,
        talker_avatars=avatars,
    )
    assert len(cards_art) == 5
    for payload in [*cards_art, share_art]:
        assert payload[:8] == b"\x89PNG\r\n\x1a\n"
        with Image.open(BytesIO(payload)) as img:
            assert img.size == TARGET_SIZE

    # Without AI artwork (geometric + candlestick fallback) + empty/corrupt inputs
    empty_stats = GuildRecapStats(guild_id=12345, year=2026)
    empty_cards = render_guild_recap_cards(
        stats=empty_stats,
        copy=copy,
        cover_art=None,
        highlights_art=None,
        guild_icon=b"corrupt",
        bot_avatar=b"corrupt",
        talker_avatars={101: b"bad"},
    )
    empty_share = render_guild_share_card(
        stats=empty_stats, copy=copy, cover_art=None, guild_icon=None, bot_avatar=None
    )
    assert len(empty_cards) == 5
    for payload in [*empty_cards, empty_share]:
        with Image.open(BytesIO(payload)) as img:
            assert img.size == TARGET_SIZE


def _build_guild_test_orchestrator(  # noqa: PLR0913 -- test harness wiring
    tmp_path: Path,
    msg_db: Path,
    rep_db: Path,
    fake_png: bytes,
    attempts_by_guild: dict[int, int],
    fetched_talkers: dict[int, list[int]],
    ready_callbacks: dict[tuple[int, int], int],
    max_active: list[int],
    fail_first_gid: int | None = None,
) -> RecapOrchestrator:
    """Constructs a stubbed `RecapOrchestrator` for deterministic guild tests."""
    active = 0

    class _StubWriter(RecapCopyWriter):
        async def write_guild(self, stats: GuildRecapStats) -> WrittenGuildRecapCopy:
            nonlocal active
            active += 1
            max_active[0] = max(max_active[0], active)
            try:
                attempts_by_guild[stats.guild_id] = attempts_by_guild.get(stats.guild_id, 0) + 1
                await asyncio.sleep(delay=0.01)
                if stats.guild_id == fail_first_gid and attempts_by_guild[stats.guild_id] == 1:
                    raise RuntimeError("transient upstream 503")
                return WrittenGuildRecapCopy(
                    recap_copy=_sample_guild_copy(), model_name="fake-model", cost_usd=0.02
                )
            finally:
                active -= 1

    class _StubArtwork(RecapArtworkGenerator):
        async def generate_guild_all(
            self,
            cover_prompt: str,
            highlights_prompt: str,
            guild_id: int,
            guild_icon_bytes: bytes | None = None,
            bot_avatar_bytes: bytes | None = None,
        ) -> RecapArtworkResult:
            del cover_prompt, highlights_prompt, guild_id, guild_icon_bytes, bot_avatar_bytes
            return RecapArtworkResult(
                cover_art=None, highlights_art=None, image_model_name="fake-img", cost_usd=0.03
            )

    async def _guild_ctx_fetcher(guild_id: int) -> GuildFetchContext | None:
        if guild_id == 999:
            return None
        if guild_id == 703:
            return GuildFetchContext(guild_name="Empty", member_count=5, channel_ids=[])
        return GuildFetchContext(
            guild_name=f"Guild {guild_id}",
            member_count=50,
            channel_ids=[500, 501],
            bot_user_ids=[999],
        )

    async def _talker_avatars(guild_id: int, user_ids: list[int]) -> dict[int, bytes]:
        fetched_talkers[guild_id] = list(user_ids)
        return dict.fromkeys(user_ids, fake_png)

    async def _on_guild_ready(
        guild_id: int, year: int, card_paths: list[Path], meta: object
    ) -> bool:
        del meta
        ready_callbacks[(guild_id, year)] = len(card_paths)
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
        guild_context_fetcher=_guild_ctx_fetcher,
        talker_avatar_fetcher=_talker_avatars,  # type: ignore[arg-type]
        on_guild_ready_callback=_on_guild_ready,
        now_provider=lambda: datetime(2026, 12, 24, 15, 0, tzinfo=TAIWAN_TIMEZONE),
        retry_base_delay_seconds=0.0,
    )


async def test_guild_orchestrator_gates_retry_and_task_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies guild gates, dedup, retries, talker avatars, callback, and user/guild task isolation."""
    fake_png = _sample_png_bytes(size=(16, 16))
    monkeypatch.setattr(
        "discordbot.services.recap.orchestrator.render_guild_recap_bundle",
        lambda **_kwargs: ([fake_png] * 5, fake_png),
    )
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "stats_reply.db"
    _seed_guild_messages_db(path=msg_db)
    _seed_guild_reply_db(path=rep_db)

    attempts_by_guild: dict[int, int] = {}
    fetched_talkers: dict[int, list[int]] = {}
    ready_callbacks: dict[tuple[int, int], int] = {}
    max_active = [0]
    orchestrator = _build_guild_test_orchestrator(
        tmp_path=tmp_path,
        msg_db=msg_db,
        rep_db=rep_db,
        fake_png=fake_png,
        attempts_by_guild=attempts_by_guild,
        fetched_talkers=fetched_talkers,
        ready_callbacks=ready_callbacks,
        max_active=max_active,
        fail_first_gid=701,
    )

    assert await orchestrator.ensure_guild_recap(guild_id=999, year=2026) == "ineligible"
    assert await orchestrator.ensure_guild_recap(guild_id=703, year=2026) == "ineligible"
    closed_orch = orchestrator.model_copy(
        update={"now_provider": lambda: datetime(2026, 11, 15, 12, 0, tzinfo=TAIWAN_TIMEZONE)}
    )
    assert await closed_orch.ensure_guild_recap(guild_id=701, year=2026) == "closed"

    assert (
        await orchestrator.ensure_guild_recap(guild_id=701, year=2026, notify_on_ready=True)
        == "queued"
    )
    assert await orchestrator.ensure_guild_recap(guild_id=701, year=2026) == "queued"
    await orchestrator.wait_for_all()

    rec701 = await orchestrator.database.get_record(scope_type="guild", scope_id=701, year=2026)
    assert rec701 is not None
    assert rec701.status == "ready"
    assert rec701.attempts == 2
    assert attempts_by_guild[701] == 2
    assert ready_callbacks == {(701, 2026): 5}
    assert sorted(fetched_talkers[701]) == [101, 102, 103, 104]
    assert (
        orchestrator.storage.load_share_card_path(scope_type="guild", scope_id=701, year=2026)
        is not None
    )
    assert await orchestrator.ensure_guild_recap(guild_id=701, year=2026) == "ready"

    gate = asyncio.Event()

    async def _wait_gate() -> None:
        await gate.wait()

    blocked_user = asyncio.create_task(coro=_wait_gate())
    blocked_guild = asyncio.create_task(coro=_wait_gate())
    orchestrator._tasks.set(key=("user", 701, 2026), value=blocked_user)
    orchestrator._tasks.set(key=("guild", 701, 2026), value=blocked_guild)
    assert orchestrator._tasks.get(key=("user", 701, 2026)) is blocked_user
    assert orchestrator._tasks.get(key=("guild", 701, 2026)) is blocked_guild
    gate.set()
    await orchestrator.shutdown()


async def test_guild_orchestrator_prewarm_and_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies guild batch prewarm dry-run, concurrency cap, skip-ready, and `force=True`."""
    fake_png = _sample_png_bytes(size=(16, 16))
    monkeypatch.setattr(
        "discordbot.services.recap.orchestrator.render_guild_recap_bundle",
        lambda **_kwargs: ([fake_png] * 5, fake_png),
    )
    msg_db = tmp_path / "messages.db"
    rep_db = tmp_path / "stats_reply.db"
    _seed_guild_messages_db(path=msg_db)
    _seed_guild_reply_db(path=rep_db)

    attempts_by_guild: dict[int, int] = {}
    fetched_talkers: dict[int, list[int]] = {}
    ready_callbacks: dict[tuple[int, int], int] = {}
    max_active = [0]
    orchestrator = _build_guild_test_orchestrator(
        tmp_path=tmp_path,
        msg_db=msg_db,
        rep_db=rep_db,
        fake_png=fake_png,
        attempts_by_guild=attempts_by_guild,
        fetched_talkers=fetched_talkers,
        ready_callbacks=ready_callbacks,
        max_active=max_active,
    )

    dry = await orchestrator.prewarm_eligible_guilds(
        year=2026, min_usage=100, min_active_users=3, dry_run=True
    )
    assert dry.dry_run is True
    assert dry.user_ids == [700, 701]
    assert dry.skipped_ready == 0
    assert dry.generated == 0

    report = await orchestrator.prewarm_eligible_guilds(
        year=2026, min_usage=100, min_active_users=3, concurrency=2
    )
    assert report.eligible_count == 2
    assert report.skipped_ready == 0
    assert report.generated == 2
    assert report.failed == 0
    assert report.total_cost_usd == pytest.approx(expected=0.10)
    assert max_active[0] <= 2

    skipped = await orchestrator.prewarm_eligible_guilds(
        year=2026, min_usage=100, min_active_users=3
    )
    assert skipped.skipped_ready == 2
    assert skipped.generated == 0

    forced = await orchestrator.prewarm_eligible_guilds(year=2026, guild_ids=[701], force=True)
    assert forced.generated == 1
    assert forced.skipped_ready == 0
    await orchestrator.shutdown()
