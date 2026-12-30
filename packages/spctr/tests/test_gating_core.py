"""Selector core tests: model resolution, shared per-turn selection, fail-open."""

from __future__ import annotations

import json

import pytest
from sr2.config.models import ConfigError, ToolProviderConfig
from sr2.models import TextBlock, TokenUsage, ToolDefinition
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase
from sr2.protocols.llm import CompletionResponse

from spctr.gating.core import reset_shared_state
from spctr.gating.core import _SELECTOR_SYSTEM, _build_manifest, _parse_selection
from spctr.gating.skill_gate import SkillGateResolver
from spctr.gating.tool_gate import ToolGateProvider


# ---------------------------------------------------------------------------
# Fakes — the only external boundary replaced is the selector LLM.
# ---------------------------------------------------------------------------


class FakeSelectorLLM:
    """Counts selector calls and returns a fixed payload."""

    def __init__(self, payload: str | None = None, error: Exception | None = None):
        self.calls = 0
        self.payload = payload
        self.error = error
        self.requests: list = []

    async def complete(self, request):
        self.calls += 1
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return CompletionResponse(
            id="sel",
            content=[TextBlock(text=self.payload or "")],
            stop_reason="end_turn",
            usage=TokenUsage(),
        )

    async def stream(self, request):
        raise AssertionError("the selector must use complete()")


class FakeToolSource:
    def __init__(self, *defs: ToolDefinition) -> None:
        self._defs = list(defs)

    def to_sr2_definitions(self) -> list[ToolDefinition]:
        return list(self._defs)


def selection_payload(*entries: dict) -> str:
    return json.dumps({"selections": list(entries)})


def tool_def(name: str, description: str = "") -> ToolDefinition:
    return ToolDefinition(name=name, description=description, input_schema={"type": "object"})


def make_deps(
    llm,
    *,
    session_id: str = "sess-gating",
    tool_source=None,
    skill_catalog=None,
    skill_content=None,
) -> Dependencies:
    if llm is not None and not isinstance(llm, dict):
        llm = {"default": llm}
    return Dependencies(
        llm=llm,
        session_id=session_id,
        tool_source=tool_source,
        skill_catalog_provider=(lambda: skill_catalog) if skill_catalog is not None else None,
        skill_content_provider=skill_content,
    )


def make_tool_gate(deps: Dependencies, config: dict | None = None) -> ToolGateProvider:
    return ToolGateProvider.build(
        ToolProviderConfig(type="tool_gate", config=config or {}), deps
    )


def make_skill_gate(deps: Dependencies, config: dict | None = None) -> SkillGateResolver:
    from sr2.config.models import ResolverConfig

    return SkillGateResolver.build(ResolverConfig(type="skill_gate", config=config or {}), deps)


def user_input_event(text: str) -> Event:
    return Event(
        name="user_input", phase=EventPhase.COMPLETED, source_layer="engine", data=[TextBlock(text=text)]
    )


def turn_events(text: str = "fix the login bug") -> list[Event]:
    return [
        Event(name="turn_start", phase=EventPhase.COMPLETED, source_layer="engine"),
        user_input_event(text),
    ]


@pytest.fixture(autouse=True)
def _fresh_gating_state():
    reset_shared_state()
    yield
    reset_shared_state()


# ---------------------------------------------------------------------------
# Selection parsing and manifest
# ---------------------------------------------------------------------------


class TestParseSelection:
    def test_valid_payload(self):
        candidates = _parse_selection(selection_payload({"name": "t1", "kind": "tool", "confidence": 0.9}))
        assert [(c.name, c.kind, c.confidence) for c in candidates] == [("t1", "tool", 0.9)]

    def test_not_json_raises(self):
        with pytest.raises(ValueError):
            _parse_selection("not json")

    def test_missing_selections_raises(self):
        with pytest.raises(ValueError):
            _parse_selection(json.dumps({"nope": []}))

    def test_bad_kind_raises(self):
        with pytest.raises(ValueError):
            _parse_selection(json.dumps({"selections": [{"name": "x", "kind": "macro", "confidence": 0.5}]}))

    def test_manifest_sections(self):
        manifest = _build_manifest(
            [tool_def("t1", "Run things")],
            [("alpha", "Does alpha things")],
        )
        assert manifest == "tools:\n- t1: Run things\nskills:\n- alpha: Does alpha things"


# ---------------------------------------------------------------------------
# AC6 — selector model resolution (SummarizationTransformer pattern)
# ---------------------------------------------------------------------------


class TestModelResolution:
    async def test_explicit_model_key_is_used(self):
        """AC6-r1: model: fast → the selector calls the 'fast' entry only."""
        fast, default = FakeSelectorLLM(selection_payload()), FakeSelectorLLM()
        gate = make_skill_gate(
            make_deps(
                {"fast": fast, "default": default},
                session_id="m1",
                skill_catalog=[("alpha", "Does alpha things")],
                skill_content=lambda name: {"alpha": "CONTENT"}.get(name),
            ),
            config={"model": "fast"},
        )
        await gate.resolve(turn_events())
        assert fast.calls == 1
        assert default.calls == 0

    async def test_no_model_key_falls_back_to_default(self):
        """AC6-r2: no model key → the selector calls the 'default' entry."""
        fast, default = FakeSelectorLLM(), FakeSelectorLLM(selection_payload())
        gate = make_skill_gate(
            make_deps(
                {"fast": fast, "default": default},
                session_id="m2",
                skill_catalog=[("alpha", "Does alpha things")],
                skill_content=lambda name: {"alpha": "CONTENT"}.get(name),
            ),
        )
        await gate.resolve(turn_events())
        assert default.calls == 1
        assert fast.calls == 0

    def test_missing_default_names_available_keys(self):
        with pytest.raises(ConfigError) as excinfo:
            make_skill_gate(make_deps({"fast": FakeSelectorLLM()}, session_id="m3"))
        assert "fast" in str(excinfo.value)
        assert "available" in str(excinfo.value)

    def test_missing_explicit_key_names_available_keys(self):
        with pytest.raises(ConfigError) as excinfo:
            make_skill_gate(
                make_deps({"default": FakeSelectorLLM()}, session_id="m4"),
                config={"model": "absent"},
            )
        assert "absent" in str(excinfo.value)
        assert "available" in str(excinfo.value)

    def test_no_llm_at_all_is_a_config_error(self):
        with pytest.raises(ConfigError):
            make_skill_gate(make_deps(None, session_id="m5"))


# ---------------------------------------------------------------------------
# AC4 — one selector call per turn, shared across both gates
# ---------------------------------------------------------------------------


T1 = {"name": "t1", "kind": "tool", "confidence": 0.95}


def _both_gates(session_id: str):
    llm = FakeSelectorLLM(selection_payload(T1))
    deps = make_deps(
        llm,
        session_id=session_id,
        tool_source=FakeToolSource(tool_def("t1"), tool_def("t2")),
        skill_catalog=[("alpha", "Does alpha things")],
        skill_content=lambda name: {"alpha": "ALPHA CONTENT"}.get(name),
    )
    return llm, make_tool_gate(deps), make_skill_gate(deps)


class TestSharedSelection:
    async def test_one_call_across_resolve_provide_and_repeat(self):
        """AC4-r1: resolve + provide + repeated firings → exactly 1 LLM call."""
        llm, tool_gate, skill_gate = _both_gates("shared-1")
        events = turn_events()

        first_defs = await tool_gate.provide(events)
        first_content = await skill_gate.resolve(events)
        repeat_defs = await tool_gate.provide(events)
        repeat_content = await skill_gate.resolve(events)

        assert llm.calls == 1
        assert [d.name for d in first_defs] == ["t1"]
        assert [d.name for d in repeat_defs] == ["t1"]
        assert [b.text for b in first_content.content] == [
            b.text for b in repeat_content.content
        ]

    async def test_usage_event_firing_does_not_re_select(self):
        llm, tool_gate, _ = _both_gates("shared-2")
        await tool_gate.provide(turn_events())
        mid_turn = Event(
            name="tool_use_emitted",
            phase=EventPhase.COMPLETED,
            source_layer="orchestrator",
            data=[],
        )
        await tool_gate.provide([mid_turn])
        assert llm.calls == 1

    async def test_new_user_input_re_runs_selection(self):
        """AC4-r2: a new user_input event re-runs the selection (2nd call)."""
        llm, tool_gate, _ = _both_gates("shared-3")
        await tool_gate.provide(turn_events("first prompt"))
        await tool_gate.provide(turn_events("second prompt"))
        assert llm.calls == 2

    async def test_new_user_input_event_with_identical_text_still_re_runs(self):
        """A fresh user_input Event is a new turn even with the same text."""
        llm, tool_gate, _ = _both_gates("shared-4")
        await tool_gate.provide(turn_events("same words"))
        await tool_gate.provide(turn_events("same words"))
        assert llm.calls == 2


# ---------------------------------------------------------------------------
# spctr-157 — selector_prompt config key
# ---------------------------------------------------------------------------


class TestSelectorPromptConfig:
    async def test_default_prompt_is_the_original_constant(self):
        """No selector_prompt key → the selector call carries the original text."""
        llm = FakeSelectorLLM(selection_payload(T1))
        gate = make_skill_gate(
            make_deps(llm, session_id="sp-1", skill_catalog=[("alpha", "Does alpha things")]),
        )
        await gate.resolve(turn_events())
        assert llm.requests[0].system[0].text == _SELECTOR_SYSTEM

    async def test_custom_prompt_reaches_the_selector_call(self):
        """A configured selector_prompt replaces the default system prompt."""
        llm = FakeSelectorLLM(selection_payload(T1))
        gate = make_skill_gate(
            make_deps(llm, session_id="sp-2", skill_catalog=[("alpha", "Does alpha things")]),
            config={"selector_prompt": "Custom selection policy."},
        )
        await gate.resolve(turn_events())
        assert llm.calls == 1
        assert llm.requests[0].system[0].text == "Custom selection policy."

    async def test_whitespace_prompt_is_rejected(self):
        with pytest.raises(ValueError, match="selector_prompt"):
            make_skill_gate(
                make_deps(FakeSelectorLLM(), session_id="sp-3"),
                config={"selector_prompt": "   "},
            )

    async def test_non_string_prompt_is_rejected(self):
        with pytest.raises(ValueError, match="selector_prompt"):
            make_skill_gate(
                make_deps(FakeSelectorLLM(), session_id="sp-4"),
                config={"selector_prompt": 7},
            )
