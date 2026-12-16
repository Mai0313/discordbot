"""Tests for `[global.models.slow]` candidate sampling, label masking, per-model fallback, and mixed providers."""

from io import BytesIO
from types import SimpleNamespace
import asyncio
from pathlib import Path
from datetime import UTC, datetime
from collections.abc import AsyncIterator

from PIL import Image
import pytest
from sqlalchemy import select
from openai.types.responses import ResponseStreamEvent
from openai.types.responses.response_input_image_param import ResponseInputImageParam

from discordbot.typings.llm import LLMConfig
from discordbot.typings.config import clear_bot_config_cache
from discordbot.typings.models import (
    ModelSettings,
    SlowModelSettings,
    RouteClassification,
    RuntimeModelCatalog,
)
from discordbot.utils.model_pricing import ModelPriceEntry, _LoadedTable
from discordbot.utils.llm_transcript import USAGE_FOOTER_RE
from discordbot.cogs.gen_reply.answer import AnswerTurn, max_regens_for, select_slow_model
from discordbot.cogs.gen_reply.context import ReplyContext
from discordbot.cogs.gen_reply.prompts import REPLY_PROMPT, IMAGE_REPLY_PROMPT
from discordbot.cogs.gen_reply.surface import TurnSurface
from discordbot.cogs.gen_reply.toolkit import ReplyToolkit
from discordbot.cogs.gen_reply.feedback_store import ReplyTurnRow, open_session
from discordbot.cogs.gen_reply.attachment.inline import InlineRenderer
from discordbot.cogs.gen_reply.attachment.gemini_file_api import GeminiFileUploader
from discordbot.cogs.gen_reply.attachment.anthropic_file_api import AnthropicFileUploader

from tests.helpers.casting import as_message
from tests.helpers.gen_reply import FakeGeminiFiles
from tests.helpers.reply_fakes import (
    FakeAuthor,
    FakeClient,
    FakeChannel,
    FakeMessage,
    FakeAttachment,
    FakeGeminiClient,
    _cog,
    _recorded,
    _text_event,
    _run_pipeline,
    _completed_event,
    _stream_events_from,
    hosting_off_planner,
)
from tests.helpers.discord_mocks import stub_bot

_GEMINI_NEXT_POOL_TOML = (
    '[global.models.slow]\ndisplay_name = "Gemini Next"\n'
    "candidates = [\n"
    '  { name = "gemini-4-neon", effort = "low" },\n'
    '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
    "]\n"
)


async def test_slow_pool_masks_visible_label_and_records_real_model(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured `display_name` masks prompt and footer while storing real model and effort."""
    bot_config_isolated.write_text(data=_GEMINI_NEXT_POOL_TOML, encoding="utf-8")  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
    clear_bot_config_cache()
    cog = _cog()
    message = FakeMessage(content="<@999> 你是哪個模型?")
    seen_calls: list[dict[str, object]] = []
    finalized_logs: list[dict[str, object]] = []

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices",
        lambda population, **_kwargs: [population[1]],
    )
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.streaming.logfire.info",
        lambda msg, **kwargs: (
            finalized_logs.append(kwargs) if msg == "gen_reply reply finalized" else None
        ),
    )
    monkeypatch.setattr(
        "discordbot.utils.model_pricing._LOADED_TABLE",
        _LoadedTable(
            prices={
                "gemini/gemini-4-hydrogen": ModelPriceEntry(
                    input_cost_per_token=2e-6, output_cost_per_token=1e-5
                )
            },
            served_at=0.0,
        ),
    )

    async def fake_create(**kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        seen_calls.append(kwargs)
        completed = _completed_event(input_tokens=120, output_tokens=45)
        completed.response.model = "gemini-4-hydrogen"
        return _stream_events_from(events=[_text_event(delta="我是破貓"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), effort="high", question="你是哪個模型?"
    )

    assert len(seen_calls) == 1
    assert seen_calls[0]["model"] == "gemini-4-hydrogen"
    assert seen_calls[0]["reasoning"] == {"effort": "high", "summary": "auto"}
    instructions = str(seen_calls[0]["instructions"])
    assert "(Gemini Next)" in instructions
    assert "{model_label}" not in instructions
    assert "gemini-4-neon" not in instructions
    assert "gemini-4-hydrogen" not in instructions

    reply_text = message.replies[0].content or ""
    assert "-# Gemini Next · ⬆ 120 ⬇ 45 · $0.00069000" in reply_text
    assert "(high)" not in reply_text
    assert "gemini-4-hydrogen" not in reply_text
    assert USAGE_FOOTER_RE.sub(repl="", string=reply_text).strip() == "我是破貓"

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyTurnRow))).scalars())
    assert len(rows) == 1
    assert rows[0].model == "gemini-4-hydrogen"
    assert rows[0].effort == "high"
    assert len(finalized_logs) == 1
    assert finalized_logs[0]["model"] == "gemini-4-hydrogen"
    assert finalized_logs[0]["effort"] == "high"


async def test_slow_pool_records_real_post_fallback_model_while_hiding_footer(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even after a LiteLLM fallback, footer stays masked while `reply_turn` keeps the real model."""
    bot_config_isolated.write_text(data=_GEMINI_NEXT_POOL_TOML, encoding="utf-8")  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
    clear_bot_config_cache()
    cog = _cog()
    message = FakeMessage(content="<@999> test fallback")

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices",
        lambda population, **_kwargs: [population[0]],
    )

    async def fake_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = "gemini-4-hydrogen"
        return _stream_events_from(events=[_text_event(delta="ok"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt=REPLY_PROMPT,
        context=ReplyContext(),
        effort="medium",
        question="test fallback",
    )

    reply_text = message.replies[0].content or ""
    assert "-# Gemini Next · ⬆ 10 ⬇ 5" in reply_text
    assert "(medium)" not in reply_text
    assert "gemini-4-hydrogen" not in reply_text

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyTurnRow))).scalars())
    assert len(rows) == 1
    assert rows[0].model == "gemini-4-hydrogen"
    assert rows[0].effort == "medium"


async def test_unmasked_multi_candidate_pool_shows_drawn_model_in_prompt_and_footer(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With empty `display_name`, prompt and footer both identify the actual drawn candidate."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            '[global.models.slow]\ndisplay_name = ""\n'
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()
    message = FakeMessage(content="<@999> who are you")
    seen_instructions: list[str] = []

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices",
        lambda population, **_kwargs: [population[1]],
    )

    async def fake_create(**kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        seen_instructions.append(str(kwargs["instructions"]))
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = "gemini-4-hydrogen"
        return _stream_events_from(events=[_text_event(delta="hi"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), effort="low", question="who are you"
    )

    assert "(gemini-4-hydrogen)" in seen_instructions[0]
    assert "gemini-4-neon" not in seen_instructions[0]
    reply_text = message.replies[0].content or ""
    assert "-# gemini-4-hydrogen · ⬆ 10 ⬇ 5" in reply_text
    assert "(low)" not in reply_text


async def test_default_single_candidate_dispatches_primary_model_with_visible_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packaged defaults dispatch the single slow model and display its real name without effort."""
    cog = _cog()
    message = FakeMessage(content="<@999> normal turn")
    expected_model = RuntimeModelCatalog().slow_model.name
    seen_models: list[object] = []

    async def fake_create(**kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        seen_models.append(kwargs["model"])
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = expected_model
        return _stream_events_from(events=[_text_event(delta="normal"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), effort="low", question="normal turn"
    )

    assert seen_models == [expected_model]
    reply_text = message.replies[0].content or ""
    assert f"-# {expected_model} · ⬆ 10 ⬇ 5" in reply_text
    assert "(low)" not in reply_text


@pytest.mark.parametrize(
    ("display_name", "expected_footer_prefix"),
    [
        ("", "-# gemini-4-hydrogen (high) · ⬆ 10 ⬇ 5"),
        ("Gemini Next", "-# Gemini Next (high) · ⬆ 10 ⬇ 5"),
    ],
    ids=["unmasked-show-effort", "masked-show-effort"],
)
async def test_slow_pool_show_effort_true_appends_effort_to_visible_label(
    bot_config_isolated: Path,
    monkeypatch: pytest.MonkeyPatch,
    display_name: str,
    expected_footer_prefix: str,
) -> None:
    """`[global.models.slow].show_effort = true` appends effort to real or masked QA footers."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            f'[global.models.slow]\ndisplay_name = "{display_name}"\n'
            "show_effort = true\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()
    message = FakeMessage(content="<@999> show effort")

    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices",
        lambda population, **_kwargs: [population[1]],
    )

    async def fake_create(**_kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = "gemini-4-hydrogen"
        return _stream_events_from(events=[_text_event(delta="ok"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)
    monkeypatch.setattr(AnswerTurn, "_schedule_memory_updates", lambda *_args, **_kwargs: None)

    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_answer(
        system_prompt=REPLY_PROMPT, context=ReplyContext(), effort="high", question="show effort"
    )

    reply_text = message.replies[0].content or ""
    assert expected_footer_prefix in reply_text


@pytest.mark.parametrize(
    ("pick_index", "expected_model", "expected_fallback_effort"),
    [(0, "gemini-4-neon", "low"), (1, "gemini-4-hydrogen", "medium")],
    ids=["neon-falls-back-low", "hydrogen-falls-back-medium"],
)
@pytest.mark.usefixtures("no_memory_review")
async def test_pipeline_uses_selected_candidate_effort_only_on_router_failure(
    bot_config_isolated: Path,
    monkeypatch: pytest.MonkeyPatch,
    pick_index: int,
    expected_model: str,
    expected_fallback_effort: str,
) -> None:
    """Router failure falls back to the drawn candidate's effort; normal routing still overrides it."""
    bot_config_isolated.write_text(data=_GEMINI_NEXT_POOL_TOML, encoding="utf-8")  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
    clear_bot_config_cache()
    cog = _cog()
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices",
        lambda population, **_kwargs: [population[pick_index]],
    )

    # First turn: router returns no parsed output -> candidate's fallback effort applies.
    _recorded(cog).responses.output_parsed = None
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="fallback ok"), _completed_event(input_tokens=5, output_tokens=5)]
    ]
    await _run_pipeline(cog=cog, message=FakeMessage(content="<@999> fallback test"))

    assert _recorded(cog).responses.create_models[-1] == expected_model
    assert _recorded(cog).responses.create_reasonings[-1] == {
        "effort": expected_fallback_effort,
        "summary": "auto",
    }

    # Second turn: router succeeds with "high" -> overrides both candidates' fallback efforts.
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="high")
    _recorded(cog).responses.stream_queue = [
        [_text_event(delta="routed ok"), _completed_event(input_tokens=5, output_tokens=5)]
    ]
    await _run_pipeline(cog=cog, message=FakeMessage(content="<@999> routed test"))

    assert _recorded(cog).responses.create_models[-1] == expected_model
    assert _recorded(cog).responses.create_reasonings[-1] == {"effort": "high", "summary": "auto"}


async def test_toolkit_input_builder_for_reuses_gemini_uploads_and_isolates_mixed_providers(
    bot_config_isolated: Path,
) -> None:
    """Gemini slow candidates share one Files API upload cache; non-Gemini candidates stay isolated."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
            '  { name = "claude-sonnet-test", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    toolkit = ReplyToolkit(
        bot=stub_bot(),
        openai_client=FakeClient(),
        config=LLMConfig.model_construct(gemini_api_key="test-key"),
    )
    fake_files = FakeGeminiFiles()
    toolkit.__dict__["gemini_client"] = FakeGeminiClient(files=fake_files)
    neon, hydrogen, claude = toolkit.runtime_models.slow_candidates

    neon_builder = toolkit.input_builder_for(model=neon)
    hydrogen_builder = toolkit.input_builder_for(model=hydrogen)
    claude_builder = toolkit.input_builder_for(model=claude)

    assert isinstance(neon_builder.attachment_handler, GeminiFileUploader)
    assert hydrogen_builder.attachment_handler is neon_builder.attachment_handler
    assert hydrogen_builder._attachment_cache is neon_builder._attachment_cache
    assert hydrogen_builder is not neon_builder
    assert isinstance(claude_builder.attachment_handler, InlineRenderer)
    assert claude_builder._attachment_cache is not neon_builder._attachment_cache
    assert toolkit.input_builder is neon_builder

    # Rendering the same attachment across two Gemini candidates performs only one Files API upload,
    # whereas the non-Gemini candidate renders inline without receiving the Gemini Files URI.
    message = FakeMessage(content="look")
    message.attachments = [
        FakeAttachment(filename="pic.png", content_type="image/png", payload=b"\x89PNG\r\n")
    ]
    discord_msg = as_message(fake=message)
    neon_parts = await neon_builder.get_attachment_parts(
        message=discord_msg, sources=neon_builder.supported_sources(message=discord_msg)
    )
    hydrogen_parts = await hydrogen_builder.get_attachment_parts(
        message=discord_msg, sources=hydrogen_builder.supported_sources(message=discord_msg)
    )
    claude_parts = await claude_builder.get_attachment_parts(
        message=discord_msg, sources=claude_builder.supported_sources(message=discord_msg)
    )

    assert len(fake_files.upload_calls) == 1
    assert neon_parts == hydrogen_parts
    assert neon_parts[0]["type"] == "input_file"
    assert claude_parts[0]["type"] == "input_image"


async def test_toolkit_isolates_gemini_claude_and_openai_attachment_buckets(
    bot_config_isolated: Path,
) -> None:
    """Mixed Gemini, Claude, and OpenAI pools keep separate provider upload caches with no leaks."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "claude-sonnet-test", effort = "medium" },\n'
            '  { name = "claude-opus-test", effort = "high" },\n'
            '  { name = "gpt-5-test", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    anthropic_uploads: list[tuple[str, str, int | None]] = []

    class _FakeAnthropicFiles:
        async def upload(
            self, file: tuple[str, BytesIO, str], expires_in_seconds: int | None = None
        ) -> SimpleNamespace:
            filename, _buf, content_type = file
            anthropic_uploads.append((filename, content_type, expires_in_seconds))
            return SimpleNamespace(
                id="file_011shared", expires_at=datetime(2099, 1, 1, tzinfo=UTC)
            )

    toolkit = ReplyToolkit(
        bot=stub_bot(),
        openai_client=FakeClient(),
        config=LLMConfig.model_construct(
            gemini_api_key="test-gemini-key", anthropic_api_key="test-anthropic-key"
        ),
    )
    fake_gemini_files = FakeGeminiFiles()
    toolkit.__dict__["gemini_client"] = FakeGeminiClient(files=fake_gemini_files)
    toolkit.__dict__["anthropic_client"] = SimpleNamespace(files=_FakeAnthropicFiles())
    gemini_model, claude_sonnet, claude_opus, gpt_model = toolkit.runtime_models.slow_candidates

    gemini_builder = toolkit.input_builder_for(model=gemini_model)
    sonnet_builder = toolkit.input_builder_for(model=claude_sonnet)
    opus_builder = toolkit.input_builder_for(model=claude_opus)
    gpt_builder = toolkit.input_builder_for(model=gpt_model)

    assert isinstance(gemini_builder.attachment_handler, GeminiFileUploader)
    assert isinstance(sonnet_builder.attachment_handler, AnthropicFileUploader)
    assert opus_builder.attachment_handler is sonnet_builder.attachment_handler
    assert opus_builder._attachment_cache is sonnet_builder._attachment_cache
    assert isinstance(gpt_builder.attachment_handler, InlineRenderer)
    assert sonnet_builder._attachment_cache is not gemini_builder._attachment_cache
    assert gpt_builder._attachment_cache is not sonnet_builder._attachment_cache
    assert gpt_builder._attachment_cache is not gemini_builder._attachment_cache

    buf = BytesIO()
    Image.new(mode="RGBA", size=(4, 4), color=(0, 128, 255, 128)).save(fp=buf, format="PNG")
    message = FakeMessage(content="check this")
    message.attachments = [
        FakeAttachment(filename="pic.png", content_type="image/png", payload=buf.getvalue())
    ]
    discord_msg = as_message(fake=message)

    gemini_parts = await gemini_builder.get_attachment_parts(
        message=discord_msg, sources=gemini_builder.supported_sources(message=discord_msg)
    )
    sonnet_parts = await sonnet_builder.get_attachment_parts(
        message=discord_msg, sources=sonnet_builder.supported_sources(message=discord_msg)
    )
    opus_parts = await opus_builder.get_attachment_parts(
        message=discord_msg, sources=opus_builder.supported_sources(message=discord_msg)
    )
    gpt_parts = await gpt_builder.get_attachment_parts(
        message=discord_msg, sources=gpt_builder.supported_sources(message=discord_msg)
    )

    assert len(fake_gemini_files.upload_calls) == 1
    assert len(anthropic_uploads) == 1
    assert gemini_parts[0]["type"] == "input_file"
    assert str(gemini_parts[0]["file_id"]).startswith("https://files.test/")
    assert sonnet_parts == opus_parts
    assert sonnet_parts[0] == {
        "type": "input_file",
        "file_id": "file_011shared",
        "filename": "pic.png",
        "format": "image/png",
    }
    assert gpt_parts[0]["type"] == "input_image"


async def test_media_persona_reply_formats_fast_model_identity_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Media persona replies substitute `{model_label}` with `fast_model.name`, never leaking it."""
    cog = _cog()
    message = FakeMessage(content="<@999> draw a cat")
    seen_instructions: list[str] = []

    async def fake_create(**kwargs: object) -> AsyncIterator[ResponseStreamEvent]:
        seen_instructions.append(str(kwargs["instructions"]))
        completed = _completed_event(input_tokens=10, output_tokens=5)
        completed.response.model = cog.toolkit.runtime_models.fast_model.name
        return _stream_events_from(events=[_text_event(delta="畫好了"), completed])

    monkeypatch.setattr(cog.openai_client.responses, "create", fake_create)

    context_task = asyncio.create_task(coro=asyncio.sleep(0, result=ReplyContext()))
    turn = AnswerTurn(
        config=cog.config,
        media_delivery=hosting_off_planner(),
        toolkit=cog.toolkit,
        surface=TurnSurface.for_message(message=as_message(fake=message)),
    )
    await turn.stream_media_persona_reply(
        reply=None,
        context_task=context_task,
        system_prompt=IMAGE_REPLY_PROMPT,
        focus_part=ResponseInputImageParam(
            image_url="data:image/png;base64,AA==", detail="auto", type="input_image"
        ),
        media_noun="image",
        media_model=cog.toolkit.runtime_models.image_model.name,
    )

    assert len(seen_instructions) == 1
    assert "{model_label}" not in seen_instructions[0]
    fast = cog.toolkit.runtime_models.fast_model
    assert f"({fast.name})" in seen_instructions[0]
    # `[global.models.slow].show_effort = false` applies to QA only, not media persona replies.
    assert f"-# {fast.name} ({fast.effort}) · ⬆ 10 ⬇ 5" in (message.replies[0].content or "")


def test_select_slow_model_passes_weights_skips_zero_and_honors_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`select_slow_model` forwards active weights, ignores zero-weight entries, and rejects empty active pools."""
    parked = SlowModelSettings(name="gemini-4-parked", effort="low", weight=0.0)
    neon = SlowModelSettings(name="gemini-4-neon", effort="low", weight=70.0)
    hydrogen = SlowModelSettings(name="gemini-4-hydrogen", effort="medium", weight=30.0)
    extra = SlowModelSettings(name="gemini-4-extra", effort="high", weight=10.0)
    seen_draws: list[tuple[list[str], list[float], int]] = []

    def fake_choices(
        population: list[SlowModelSettings], weights: list[float], k: int = 1
    ) -> list[SlowModelSettings]:
        seen_draws.append(([item.name for item in population], list(weights), k))
        return [population[-1]]

    monkeypatch.setattr("discordbot.cogs.gen_reply.answer._SYSTEM_RANDOM.choices", fake_choices)

    picked = select_slow_model(candidates=[parked, neon, hydrogen, extra])
    assert picked == extra
    assert seen_draws[-1] == (
        ["gemini-4-neon", "gemini-4-hydrogen", "gemini-4-extra"],
        [70.0, 30.0, 10.0],
        1,
    )

    # Excluding one active model passes only the remaining active weights.
    picked_after_exclude = select_slow_model(
        candidates=[parked, neon, hydrogen, extra], excluded_models=frozenset({"gemini-4-neon"})
    )
    assert picked_after_exclude == extra
    assert seen_draws[-1] == (["gemini-4-hydrogen", "gemini-4-extra"], [30.0, 10.0], 1)

    # Excluding every active model falls back to the active pool, never drawing a zero-weight entry.
    seen_draws.clear()
    only_active = select_slow_model(
        candidates=[parked, neon], excluded_models=frozenset({"gemini-4-neon"})
    )
    assert only_active == neon
    assert seen_draws == []

    with pytest.raises(ValueError, match="positive weight"):
        select_slow_model(candidates=[])
    with pytest.raises(ValueError, match="positive weight"):
        select_slow_model(candidates=[parked])


def test_select_slow_model_real_weighted_draw_prefers_heavy_weight_and_never_draws_zero() -> None:
    """Unmocked weighted sampling respects candidate weights and excludes zero-weight entries."""
    heavy = SlowModelSettings(name="gemini-4-heavy", effort="low", weight=1e12)
    tiny = SlowModelSettings(name="gemini-4-tiny", effort="medium", weight=1e-12)
    parked = SlowModelSettings(name="gemini-4-parked", effort="high", weight=0.0)

    draws = [select_slow_model(candidates=[parked, heavy, tiny]).name for _ in range(20)]
    assert draws == ["gemini-4-heavy"] * 20

    # Even when the heavy model is excluded, only the remaining active model is drawn, never parked.
    excluded_draw = select_slow_model(
        candidates=[parked, heavy, tiny], excluded_models=frozenset({"gemini-4-heavy"})
    )
    assert excluded_draw == tiny


def test_max_regens_for_counts_only_active_candidates() -> None:
    """`max_regens_for` ignores zero-weight `SlowModelSettings` and counts plain `ModelSettings`."""
    active_a = SlowModelSettings(name="gemini-4-a", effort="low", weight=70.0)
    active_b = SlowModelSettings(name="gemini-4-b", effort="medium", weight=30.0)
    active_c = SlowModelSettings(name="gemini-4-c", effort="high", weight=10.0)
    parked_a = SlowModelSettings(name="gemini-4-p1", effort="low", weight=0.0)
    parked_b = SlowModelSettings(name="gemini-4-p2", effort="low", weight=0.0)

    assert max_regens_for(candidates=[active_a, parked_a, parked_b]) == 1
    assert max_regens_for(candidates=[active_a, active_b, parked_a]) == 1
    assert max_regens_for(candidates=[active_a, active_b, active_c, parked_a]) == 2
    assert (
        max_regens_for(
            candidates=[
                ModelSettings(name="gemini-4-a"),
                ModelSettings(name="gemini-4-b"),
                ModelSettings(name="gemini-4-c"),
            ]
        )
        == 2
    )


@pytest.mark.usefixtures("no_memory_review")
async def test_per_user_slow_override_masks_clamps_effort_and_isolates_peers_and_anchors(
    bot_config_isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overridden user gets overridden pool, label mask, effort cap, and isolated history anchor while peers stay global."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            'display_name = ""\n'
            "show_effort = true\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "high" },\n'
            "]\n\n"
            "[global.models.slow.users.101]\n"
            'display_name = "gemini-4-neon"\n'
            "show_effort = false\n"
            'max_effort = "low"\n'
            "candidates = [\n"
            '  { name = "gemini-4-hydrogen", effort = "high" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()
    finalized_logs: list[dict[str, object]] = []
    monkeypatch.setattr(
        "discordbot.cogs.gen_reply.streaming.logfire.info",
        lambda msg, **kwargs: (
            finalized_logs.append(kwargs) if msg == "gen_reply reply finalized" else None
        ),
    )
    monkeypatch.setattr(
        "discordbot.utils.model_pricing._LOADED_TABLE",
        _LoadedTable(
            prices={
                "gemini/gemini-4-hydrogen": ModelPriceEntry(
                    input_cost_per_token=1e-6, output_cost_per_token=5e-6
                ),
                "gemini/gemini-4-neon": ModelPriceEntry(
                    input_cost_per_token=4e-6, output_cost_per_token=2e-5
                ),
            },
            served_at=0.0,
        ),
    )

    shared_channel_id = 777
    history_msg = FakeMessage(content="earlier chat", author=FakeAuthor(user_id=300))
    history_msg.channel.id = shared_channel_id

    async def _shared_history(
        limit: int = 50, before: object = None
    ) -> AsyncIterator[FakeMessage]:
        del limit, before
        yield history_msg

    def _channel_msg(content: str, author: FakeAuthor) -> FakeMessage:
        msg = FakeMessage(content=content, author=author)
        msg.channel = FakeChannel(history=_shared_history)
        msg.channel.id = shared_channel_id
        return msg

    # Overridden user 101: router `high` clamped to `low`; masked as `gemini-4-neon`, priced as `gemini-4-hydrogen`.
    msg_overridden = _channel_msg(
        content="<@999> complex question", author=FakeAuthor(user_id=101)
    )
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="high")
    completed_101 = _completed_event(input_tokens=100, output_tokens=20)
    completed_101.response.model = "gemini-4-hydrogen"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="answer 101"), completed_101]]
    await _run_pipeline(cog=cog, message=msg_overridden)

    assert _recorded(cog).responses.parse_models == ["gemini-3.5-flash-lite"]
    assert _recorded(cog).responses.create_models == ["gemini-4-hydrogen"]
    assert _recorded(cog).responses.create_reasonings == [{"effort": "low", "summary": "auto"}]
    assert "(gemini-4-neon)" in _recorded(cog).responses.create_instructions[0]
    assert "gemini-4-hydrogen" not in _recorded(cog).responses.create_instructions[0]
    reply_101 = msg_overridden.replies[0].content or ""
    assert "-# gemini-4-neon · ⬆ 100 ⬇ 20 · $0.00020000" in reply_101
    assert "(low)" not in reply_101
    assert "gemini-4-hydrogen" not in reply_101

    # Non-overridden peer in the SAME channel stays on global pool with uncapped `high` and its own history anchor.
    msg_peer = _channel_msg(content="<@999> peer question", author=FakeAuthor(user_id=202))
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="high")
    completed_peer = _completed_event(input_tokens=100, output_tokens=20)
    completed_peer.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="answer peer"), completed_peer]]
    await _run_pipeline(cog=cog, message=msg_peer)

    assert _recorded(cog).responses.create_models[-1] == "gemini-4-neon"
    assert _recorded(cog).responses.create_reasonings[-1] == {"effort": "high", "summary": "auto"}
    assert "-# gemini-4-neon (high) · ⬆ 100 ⬇ 20 · $0.00080000" in (
        msg_peer.replies[0].content or ""
    )
    assert (
        cog.toolkit.history_anchors.peek(key=(shared_channel_id, "gemini-4-hydrogen")) is not None
    )
    assert cog.toolkit.history_anchors.peek(key=(shared_channel_id, "gemini-4-neon")) is not None

    async with open_session() as session:
        rows = list((await session.execute(select(ReplyTurnRow))).scalars())
    by_author = {row.author_id: row for row in rows}
    assert (by_author[101].model, by_author[101].requested_model, by_author[101].effort) == (
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "low",
    )
    assert (by_author[202].model, by_author[202].effort) == ("gemini-4-neon", "high")
    assert (finalized_logs[0]["model"], finalized_logs[0]["effort"]) == (
        "gemini-4-hydrogen",
        "low",
    )


@pytest.mark.usefixtures("no_memory_review")
async def test_per_user_max_effort_clamps_router_and_fallback_efforts(
    bot_config_isolated: Path,
) -> None:
    """`max_effort` clamps both router-selected efforts and router-failure candidate fallbacks."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            "show_effort = true\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "high" },\n'
            "]\n\n"
            "[global.models.slow.users.101]\n"
            'max_effort = "low"\n'
            "candidates = [\n"
            '  { name = "gemini-4-hydrogen", effort = "high" },\n'
            "]\n\n"
            "[global.models.slow.users.102]\n"
            'max_effort = "medium"\n'
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()

    # Router failure (`output_parsed=None`) falls back to candidate's `high`, clamped to user 101's `low`.
    msg_fallback = FakeMessage(content="<@999> fallback test", author=FakeAuthor(user_id=101))
    _recorded(cog).responses.output_parsed = None
    completed_fail = _completed_event(input_tokens=10, output_tokens=5)
    completed_fail.response.model = "gemini-4-hydrogen"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="fallback ok"), completed_fail]]
    await _run_pipeline(cog=cog, message=msg_fallback)

    assert _recorded(cog).responses.create_models[-1] == "gemini-4-hydrogen"
    assert _recorded(cog).responses.create_reasonings[-1] == {"effort": "low", "summary": "auto"}

    # Router `medium` also clamps to `low` for user 101.
    msg_med = FakeMessage(content="<@999> medium to low", author=FakeAuthor(user_id=101))
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="medium")
    completed_med = _completed_event(input_tokens=10, output_tokens=5)
    completed_med.response.model = "gemini-4-hydrogen"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="med ok"), completed_med]]
    await _run_pipeline(cog=cog, message=msg_med)

    assert _recorded(cog).responses.create_reasonings[-1] == {"effort": "low", "summary": "auto"}

    # User 102 (`max_effort = "medium"`, inherits global candidates): router `high` clamped to `medium`.
    msg_102 = FakeMessage(content="<@999> medium cap", author=FakeAuthor(user_id=102))
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="high")
    completed_102 = _completed_event(input_tokens=10, output_tokens=5)
    completed_102.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="answer 102"), completed_102]]
    await _run_pipeline(cog=cog, message=msg_102)

    assert _recorded(cog).responses.create_models[-1] == "gemini-4-neon"
    assert _recorded(cog).responses.create_reasonings[-1] == {
        "effort": "medium",
        "summary": "auto",
    }
    assert "-# gemini-4-neon (medium) · ⬆ 10 ⬇ 5" in (msg_102.replies[0].content or "")


@pytest.mark.usefixtures("no_memory_review")
async def test_per_user_empty_display_name_unmasks_global_label_and_works_in_dm(
    bot_config_isolated: Path,
) -> None:
    """Explicit `display_name = ""` unmasks a global mask in both prompt and footer, including DMs."""
    bot_config_isolated.write_text(  # noqa: ASYNC240 -- a tmp_path entry, not blocking IO
        data=(
            "[global.models.slow]\n"
            'display_name = "Gemini Next"\n'
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            "]\n\n"
            "[global.models.slow.users.501]\n"
            'display_name = ""\n'
            'max_effort = "low"\n'
            "candidates = [\n"
            '  { name = "gemini-4-hydrogen", effort = "low" },\n'
            "]\n\n"
            "[global.models.slow.users.502]\n"
            'max_effort = "low"\n'
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    cog = _cog()

    # User 501 in a DM: explicit `""` unmasks global `"Gemini Next"` and dispatches override model.
    dm_501 = FakeMessage(content="hello in dm", author=FakeAuthor(user_id=501))
    dm_501.guild = None
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="medium")
    completed_501 = _completed_event(input_tokens=15, output_tokens=10)
    completed_501.response.model = "gemini-4-hydrogen"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="hi dm"), completed_501]]
    await _run_pipeline(cog=cog, message=dm_501)

    assert _recorded(cog).responses.create_models == ["gemini-4-hydrogen"]
    assert _recorded(cog).responses.create_reasonings == [{"effort": "low", "summary": "auto"}]
    assert "(gemini-4-hydrogen)" in _recorded(cog).responses.create_instructions[0]
    assert "Gemini Next" not in _recorded(cog).responses.create_instructions[0]
    reply_501 = dm_501.replies[0].content or ""
    assert "-# gemini-4-hydrogen · ⬆ 15 ⬇ 10" in reply_501
    assert "Gemini Next" not in reply_501

    # User 502 omits `display_name`: inherits global `"Gemini Next"` while still clamping effort to `low`.
    dm_502 = FakeMessage(content="inherit mask", author=FakeAuthor(user_id=502))
    dm_502.guild = None
    _recorded(cog).responses.output_parsed = RouteClassification(decision="QA", effort="high")
    completed_502 = _completed_event(input_tokens=15, output_tokens=10)
    completed_502.response.model = "gemini-4-neon"
    _recorded(cog).responses.stream_queue = [[_text_event(delta="hi mask"), completed_502]]
    await _run_pipeline(cog=cog, message=dm_502)

    assert _recorded(cog).responses.create_models[-1] == "gemini-4-neon"
    assert _recorded(cog).responses.create_reasonings[-1] == {"effort": "low", "summary": "auto"}
    assert "(Gemini Next)" in _recorded(cog).responses.create_instructions[-1]
    assert "-# Gemini Next · ⬆ 15 ⬇ 10" in (dm_502.replies[0].content or "")
