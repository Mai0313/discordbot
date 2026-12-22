"""Guards the model strings and reasoning-effort values the runtime model catalog ships.

What this file can check and what it cannot is the thing to hold on to. Whether a given model
accepts a given effort is a fact about that model, it changes the moment a tier is repointed, and
no test here can know it — look it up in openrouter's list instead (`ModelSettings.effort` carries
the lookup). So nothing below asserts that a pairing is legal.

What is checkable is the shape of the values the catalog ships, and both rules exist because their
failure only surfaces against the live API. No tier may ask for `none` / `disable`: that is not a
universal rule (openrouter lists 38 models that do accept `none`, and OpenAI's are among them) but
it holds for every tier here, because all of them are Gemini, where thinking cannot be switched
off at all. LiteLLM does not reject the ask but rewrites it to minimal / low with
`includeThoughts: False`, ending the reasoning summary the streaming preview reads without failing
anything. Point a tier at a non-Gemini model and this guard is the one to revisit rather than
route around.

And no tier may name a `*-latest` alias, because an alias moves under the deployment, so the
effort set it accepts can change with nothing in this repo changing. That matters most for
`slow_model`, and for `fast_model` on scheduled turns, whose effort is chosen at runtime and handed
to `interactions.create`, where #459 lost whole replies to it.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from discordbot.typings.config import SlowEffortGrade, clear_bot_config_cache
from discordbot.typings.models import (
    ModelSettings,
    SlowModelSettings,
    RouteClassification,
    RuntimeModelCatalog,
    RecallRouteClassification,
    clamp_slow_effort,
)
from discordbot.cogs.gen_reply.link_sources.registry import LINK_CONTEXT_SOURCES

# `disable` and `none` both mean "no thinking", which no Gemini model can honor. Every tier the
# catalog ships is Gemini, which is what makes this a guard rather than a preference; it is not a
# property of the field, and other providers do accept `none` (see the module docstring).
_REFUSED_EFFORTS = frozenset({"none", "disable"})


def _catalog_models() -> dict[str, ModelSettings]:
    """Every ModelSettings the catalog exposes (including every `slow_candidates` entry)."""
    catalog = RuntimeModelCatalog()
    names = [
        name
        for name in dir(type(catalog))
        if not name.startswith("_") and isinstance(getattr(type(catalog), name, None), property)
    ]
    found: dict[str, ModelSettings] = {}
    for name in names:
        value = getattr(catalog, name)
        if isinstance(value, ModelSettings):
            found[name] = value
    for index, candidate in enumerate(catalog.slow_candidates):
        found[f"slow_candidates[{index}]"] = candidate
    return found


def test_no_tier_asks_for_an_effort_gemini_cannot_honor() -> None:
    """No model tier ships `none`/`disable`, which Gemini 3 turns into a rejected request."""
    offenders = {
        name: settings.effort
        for name, settings in _catalog_models().items()
        if settings.effort in _REFUSED_EFFORTS
    }
    assert offenders == {}, (
        "Gemini 3 has no way to disable thinking; use 'minimal' as the floor. Offenders: "
        f"{offenders}"
    )


def test_no_tier_dispatches_an_alias() -> None:
    """Every tier names an explicit snapshot rather than a `*-latest` alias.

    `slow_model` has a hard reason of its own. Every other tier has a quieter
    one: an alias carries no `gemini-3` substring, so LiteLLM translates its effort into a
    `thinkingBudget` on the pre-3 branch instead of a `thinking_level`, and picks `v1beta`
    over `v1alpha` while it is there. Nothing fails, the model is simply asked for something
    other than what the tier says. Pinning keeps that decision in the string written here
    instead of in LiteLLM's name matching.
    """
    offenders = {
        name: settings.name
        for name, settings in _catalog_models().items()
        if "latest" in settings.name
    }
    assert offenders == {}, (
        "A `*-latest` alias moves under the deployment and switches LiteLLM onto its pre-3 "
        f"translation branch. Name the snapshot instead. Offenders: {offenders}"
    )


def test_model_settings_and_catalog_helpers() -> None:
    """Verifies model properties and provider-specific tool dispatch."""
    catalog = RuntimeModelCatalog()
    # LiteLLM sends an image model whose name lacks `gemini` to Imagen's `:predict` endpoint.
    assert catalog.image_model.is_gemini
    # Code execution is omitted on purpose: it 400s the request on file attachments.
    assert ModelSettings(name="gemini-test").tools == [{"googleSearch": {}}, {"urlContext": {}}]
    assert ModelSettings(name="claude-test").tools == [
        {"type": "web_search_20260209", "name": "web_search"},
        {"type": "web_fetch_20260209", "name": "web_fetch"},
    ]
    assert ModelSettings(name="grok-test").tools == [{"type": "web_search"}, {"type": "x_search"}]
    assert ModelSettings(name="openai-test").tools == [{"type": "web_search"}]


def test_model_settings_tool_selection_maps_and_normalizes_per_provider() -> None:
    """`available_tool_names`, `normalize_selected_tools`, and `tools_for` follow provider support."""
    gemini = ModelSettings(name="gemini-4-neon")
    claude = ModelSettings(name="claude-sonnet-5-5")
    grok = ModelSettings(name="grok-4")
    openai_model = ModelSettings(name="gpt-5.4")

    assert gemini.available_tool_names == ("web_search", "url_fetch")
    assert claude.available_tool_names == ("web_search", "url_fetch")
    assert grok.available_tool_names == ("web_search",)
    assert openai_model.available_tool_names == ("web_search",)

    # Deduplicates, enforces canonical order, and silently drops unknown or unsupported tools.
    messy = ["url_fetch", "unknown_tool", "web_search", "url_fetch"]
    assert gemini.normalize_selected_tools(selected=messy) == ("web_search", "url_fetch")
    assert claude.normalize_selected_tools(selected=messy) == ("web_search", "url_fetch")
    assert grok.normalize_selected_tools(selected=messy) == ("web_search",)
    assert openai_model.normalize_selected_tools(selected=messy) == ("web_search",)
    assert openai_model.normalize_selected_tools(selected=["url_fetch"]) == ()

    # Selective provider tool payloads and empty lists.
    assert gemini.tools_for(selected=[]) == []
    assert gemini.tools_for(selected=["web_search"]) == [{"googleSearch": {}}]
    assert gemini.tools_for(selected=["url_fetch"]) == [{"urlContext": {}}]
    assert gemini.tools_for(selected=["url_fetch", "web_search"]) == [
        {"googleSearch": {}},
        {"urlContext": {}},
    ]
    assert claude.tools_for(selected=[]) == []
    assert claude.tools_for(selected=["web_search"]) == [
        {"type": "web_search_20260209", "name": "web_search"}
    ]
    assert claude.tools_for(selected=["url_fetch"]) == [
        {"type": "web_fetch_20260209", "name": "web_fetch"}
    ]
    assert grok.tools_for(selected=[]) == []
    assert grok.tools_for(selected=["url_fetch"]) == []
    assert grok.tools_for(selected=["web_search"]) == [
        {"type": "web_search"},
        {"type": "x_search"},
    ]
    assert openai_model.tools_for(selected=[]) == []
    assert openai_model.tools_for(selected=["url_fetch"]) == []
    assert openai_model.tools_for(selected=["web_search"]) == [{"type": "web_search"}]


def test_the_catalog_exposes_the_tiers_under_test() -> None:
    """Guards the sweep itself: a catalog that stopped exposing tiers would pass vacuously."""
    models = _catalog_models()
    assert {"triage_model", "fast_model", "slow_model", "slow_candidates[0]"} <= set(models)


def test_runtime_model_catalog_reads_local_config_overrides(bot_config_isolated: Path) -> None:
    """`RuntimeModelCatalog` reflects `[global.models]` overrides from local `config.toml`."""
    bot_config_isolated.write_text(
        data=(
            '[global.models]\nantigravity_reasoning = "gemini-4-neon"\n'
            'memory = { name = "gemini-4-hydrogen", effort = "medium" }\n\n'
            '[global.models.slow]\ndisplay_name = "Gemini Next"\n'
            "show_effort = true\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "low" },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium" },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    catalog = RuntimeModelCatalog()
    assert catalog.antigravity_reasoning_model.name == "gemini-4-neon"
    assert catalog.memory_model == ModelSettings(name="gemini-4-hydrogen", effort="medium")
    assert catalog.slow_display_name == "Gemini Next"
    assert catalog.slow_show_effort is True
    assert catalog.slow_candidates == (
        SlowModelSettings(name="gemini-4-neon", effort="low"),
        SlowModelSettings(name="gemini-4-hydrogen", effort="medium"),
    )
    assert catalog.slow_model == SlowModelSettings(name="gemini-4-neon", effort="low")


def test_scheduled_candidates_drop_a_fast_effort_the_qa_route_cannot_use(
    bot_config_isolated: Path,
) -> None:
    """A fast tier tuned below the QA grades still yields a valid scheduled candidate."""
    bot_config_isolated.write_text(
        data='[global.models]\nfast = { name = "gemini-fast-test", effort = "minimal" }\n',
        encoding="utf-8",
    )
    clear_bot_config_cache()

    assert RuntimeModelCatalog().scheduled_candidates_for(user_id=1) == (
        SlowModelSettings(name="gemini-fast-test", effort="low"),
    )


def test_runtime_model_catalog_filters_zero_weight_slow_candidates(
    bot_config_isolated: Path,
) -> None:
    """`slow_candidates` and `slow_model` skip zero-weight entries and preserve positive weights."""
    bot_config_isolated.write_text(
        data=(
            "[global.models.slow]\n"
            "candidates = [\n"
            '  { name = "gemini-4-parked", effort = "low", weight = 0 },\n'
            '  { name = "gemini-4-neon", effort = "low", weight = 70 },\n'
            '  { name = "gemini-4-mid-parked", effort = "high", weight = 0.0 },\n'
            '  { name = "gemini-4-hydrogen", effort = "medium", weight = 30 },\n'
            "]\n"
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()

    catalog = RuntimeModelCatalog()
    assert catalog.slow_show_effort is False
    assert catalog.slow_candidates == (
        SlowModelSettings(name="gemini-4-neon", effort="low", weight=70.0),
        SlowModelSettings(name="gemini-4-hydrogen", effort="medium", weight=30.0),
    )
    assert catalog.slow_model == SlowModelSettings(name="gemini-4-neon", effort="low", weight=70.0)


@pytest.mark.parametrize("bad_weight", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_slow_model_settings_rejects_invalid_weights(bad_weight: float) -> None:
    """`SlowModelSettings.weight` rejects negative and non-finite values."""
    with pytest.raises(ValidationError):
        SlowModelSettings(name="gemini-4-neon", effort="low", weight=bad_weight)


@pytest.mark.parametrize("route_shape", [RouteClassification, RecallRouteClassification])
def test_the_route_schema_names_every_registered_link_source_inline(
    route_shape: type[RouteClassification],
) -> None:
    """The triage call's schema spells out exactly the registry's source names, in place.

    A source the enum lacks can never be selected, so its builder never starts; a name the
    registry lacks is one the model can pick with nothing behind it. The enum stays inline
    because the schema reaches the model as-is and both shapes were measured that way (#725):
    a named alias hoisted into `$defs` behind a `$ref` changes the bytes the route call sends.
    """
    schema = route_shape.model_json_schema()
    field = schema["properties"]["link_context_sources"]
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(obj=field)
    assert set(field["items"]["enum"]) == {source.name for source in LINK_CONTEXT_SOURCES}


@pytest.mark.parametrize("route_shape", [RouteClassification, RecallRouteClassification])
def test_the_route_schema_exposes_all_three_efforts_inline(
    route_shape: type[RouteClassification],
) -> None:
    """`RouteClassification.effort` stays inline with all three grades and no `xhigh`."""
    schema = route_shape.model_json_schema()
    effort_field = schema["properties"]["effort"]
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(obj=effort_field)
    assert effort_field["enum"] == ["low", "medium", "high"]
    for grade in ("low", "medium", "high"):
        assert route_shape.model_validate(obj={"decision": "QA", "effort": grade}).effort == grade


@pytest.mark.parametrize("route_shape", [RouteClassification, RecallRouteClassification])
def test_the_route_schema_exposes_select_tools_inline(
    route_shape: type[RouteClassification],
) -> None:
    """`RouteClassification.select_tools` stays inline with no `$defs` and defaults to empty."""
    schema = route_shape.model_json_schema()
    tools_field = schema["properties"]["select_tools"]
    assert "$defs" not in schema
    assert "$ref" not in json.dumps(obj=tools_field)
    assert tools_field["items"]["enum"] == ["web_search", "url_fetch"]
    assert route_shape.model_validate(obj={"decision": "QA"}).select_tools == []
    assert RecallRouteClassification.__doc__ is None


@pytest.mark.parametrize(
    ("effort", "max_effort", "expected"),
    [
        ("low", None, "low"),
        ("medium", None, "medium"),
        ("high", None, "high"),
        ("low", "low", "low"),
        ("medium", "low", "low"),
        ("high", "low", "low"),
        ("low", "medium", "low"),
        ("medium", "medium", "medium"),
        ("high", "medium", "medium"),
        ("low", "high", "low"),
        ("medium", "high", "medium"),
        ("high", "high", "high"),
    ],
)
def test_clamp_slow_effort_enforces_grade_ceiling(
    effort: SlowEffortGrade, max_effort: SlowEffortGrade | None, expected: SlowEffortGrade
) -> None:
    """`clamp_slow_effort` caps effort at `max_effort` (`low < medium < high`) and leaves uncapped values alone."""
    assert clamp_slow_effort(effort=effort, max_effort=max_effort) == expected


def test_runtime_model_catalog_resolves_per_user_slow_overrides(bot_config_isolated: Path) -> None:
    """`RuntimeModelCatalog` resolves per-user slow overrides with field-level inheritance and zero-weight filtering."""
    bot_config_isolated.write_text(
        data=(
            "[global.models.slow]\n"
            'display_name = "Gemini Next"\n'
            "show_effort = true\n"
            "candidates = [\n"
            '  { name = "gemini-4-neon", effort = "medium", weight = 10 },\n'
            "]\n\n"
            "[global.models.slow.users.111]\n"
            'display_name = "gemini-4-neon"\n'
            "show_effort = false\n"
            'max_effort = "low"\n'
            "candidates = [\n"
            '  { name = "gemini-4-parked", effort = "high", weight = 0 },\n'
            '  { name = "gemini-4-hydrogen", effort = "high", weight = 3 },\n'
            "]\n\n"
            "[global.models.slow.users.222]\n"
            'display_name = ""\n'
            'max_effort = "medium"\n'
        ),
        encoding="utf-8",
    )
    clear_bot_config_cache()
    catalog = RuntimeModelCatalog()

    # Unmatched user and None inherit global slow settings with no effort cap.
    for unknown_id in (None, 999):
        assert catalog.slow_candidates_for(user_id=unknown_id) == (
            SlowModelSettings(name="gemini-4-neon", effort="medium", weight=10.0),
        )
        assert catalog.slow_display_name_for(user_id=unknown_id) == "Gemini Next"
        assert catalog.slow_show_effort_for(user_id=unknown_id) is True
        assert catalog.slow_max_effort_for(user_id=unknown_id) is None

    # Fully overridden user gets filtered override candidates and overridden display/effort settings.
    assert catalog.slow_candidates_for(user_id=111) == (
        SlowModelSettings(name="gemini-4-hydrogen", effort="high", weight=3.0),
    )
    assert catalog.slow_display_name_for(user_id=111) == "gemini-4-neon"
    assert catalog.slow_show_effort_for(user_id=111) is False
    assert catalog.slow_max_effort_for(user_id=111) == "low"

    # Partial override explicitly unmasks `display_name = ""`, sets `max_effort`, and inherits `show_effort` + `candidates`.
    assert catalog.slow_candidates_for(user_id=222) == (
        SlowModelSettings(name="gemini-4-neon", effort="medium", weight=10.0),
    )
    assert catalog.slow_display_name_for(user_id=222) == ""
    assert catalog.slow_show_effort_for(user_id=222) is True
    assert catalog.slow_max_effort_for(user_id=222) == "medium"

    # Non-QA tiers remain unaffected by slow user overrides.
    assert catalog.triage_model.name == "gemini-3.5-flash-lite"
    assert catalog.fast_model.name == "gemini-helium"
    assert catalog.memory_model.name == "gemini-4-neon"
