"""Tool gate tests (AC2, AC3-r1): selection → provided definitions."""

from __future__ import annotations

import pytest

from spctr.gating.tool_gate import _DEFAULT_NOTICE_TEXT
from tests.test_gating_core import (
    FakeSelectorLLM,
    FakeToolSource,
    T1,
    make_deps,
    make_tool_gate,
    selection_payload,
    tool_def,
    turn_events,
)


def _gate(llm: FakeSelectorLLM, *, always_on: list[str] | None = None):
    return make_tool_gate(
        make_deps(
            llm,
            session_id="tool-gate",
            tool_source=FakeToolSource(
                tool_def("t1", "First tool"),
                tool_def("t2", "Second tool"),
                tool_def("load_skill", "Load a skill"),
            ),
        ),
        config={"confidence_threshold": 0.9, "always_on": always_on or []},
    )


class TestToolGate:
    async def test_above_threshold_returns_selected_definition(self):
        """AC2-r1: t1 at 0.95 ≥ 0.9 → provide() == [t1]."""
        gate = _gate(FakeSelectorLLM(selection_payload(T1)))
        defs = await gate.provide(turn_events())
        assert [d.name for d in defs] == ["t1"]
        assert defs[0].description == "First tool"

    async def test_below_threshold_excludes_tool_and_names_it_in_notice(self):
        """AC2-r2: t1 at 0.5 < 0.9 → absent, named in the injected notice."""
        gate = _gate(
            FakeSelectorLLM(selection_payload({"name": "t1", "kind": "tool", "confidence": 0.5}))
        )
        defs = await gate.provide(turn_events())
        assert all(d.name != "t1" for d in defs)
        notices = [d for d in defs if d.name == "available_tools"]
        assert len(notices) == 1
        assert "t1" in notices[0].description

    async def test_always_on_tools_are_returned(self):
        """AC2-r3: always_on [load_skill]; selector selects neither."""
        gate = _gate(FakeSelectorLLM(selection_payload()), always_on=["load_skill"])
        defs = await gate.provide(turn_events())
        assert [d.name for d in defs] == ["load_skill"]

    async def test_raising_selector_fails_open_with_all_definitions(self):
        """AC3-r1 (tool leg): selector raises → all defs, no exception."""
        gate = _gate(FakeSelectorLLM(error=RuntimeError("relay down")))
        defs = await gate.provide(turn_events())
        assert [d.name for d in defs] == ["t1", "t2", "load_skill"]

    async def test_unparseable_selector_fails_open_with_all_definitions(self):
        gate = _gate(FakeSelectorLLM("not json"))
        defs = await gate.provide(turn_events())
        assert [d.name for d in defs] == ["t1", "t2", "load_skill"]

    async def test_confidence_exactly_at_threshold_is_enabled(self):
        """Boundary: AC2 says ≥ threshold — a 0.9 confidence at 0.9 is enabled."""
        gate = _gate(
            FakeSelectorLLM(selection_payload({"name": "t1", "kind": "tool", "confidence": 0.9}))
        )
        defs = await gate.provide(turn_events())
        assert [d.name for d in defs] == ["t1"]

    async def test_no_prompt_yet_provides_nothing(self):
        """The turn_start drain fires before the prompt exists."""
        gate = _gate(FakeSelectorLLM(selection_payload(T1)))
        turn_start = turn_events()[0]
        assert await gate.provide([turn_start]) == []
        assert gate.execution_count == 1


class TestNoticeTextConfig:
    """spctr-157: the injected notice text is a config key."""

    async def test_default_notice_text_is_the_original_constant(self):
        llm = FakeSelectorLLM(
            selection_payload({"name": "t1", "kind": "tool", "confidence": 0.5})
        )
        gate = _gate(llm)
        defs = await gate.provide(turn_events())
        notice = next(d for d in defs if d.name == "available_tools")
        assert notice.description == _DEFAULT_NOTICE_TEXT.format(names="t1")

    async def test_custom_notice_text_is_rendered_with_names(self):
        llm = FakeSelectorLLM(
            selection_payload(
                {"name": "t1", "kind": "tool", "confidence": 0.5},
                {"name": "t2", "kind": "tool", "confidence": 0.4},
            )
        )
        gate = make_tool_gate(
            make_deps(
                llm,
                session_id="notice-custom",
                tool_source=FakeToolSource(tool_def("t1", "First"), tool_def("t2", "Second")),
            ),
            config={"confidence_threshold": 0.9, "notice_text": "Hidden tools: {names}."},
        )
        defs = await gate.provide(turn_events())
        notice = next(d for d in defs if d.name == "available_tools")
        assert notice.description == "Hidden tools: t1, t2."

    def test_empty_notice_text_is_rejected(self):
        with pytest.raises(ValueError, match="notice_text"):
            make_tool_gate(
                make_deps(FakeSelectorLLM(), session_id="notice-empty", tool_source=FakeToolSource(tool_def("t1"))),
                config={"notice_text": "  "},
            )

    def test_non_string_notice_text_is_rejected(self):
        with pytest.raises(ValueError, match="notice_text"):
            make_tool_gate(
                make_deps(FakeSelectorLLM(), session_id="notice-type", tool_source=FakeToolSource(tool_def("t1"))),
                config={"notice_text": None},
            )

    def test_notice_text_with_bad_placeholder_is_rejected(self):
        with pytest.raises(ValueError, match=r"\{names\}"):
            make_tool_gate(
                make_deps(FakeSelectorLLM(), session_id="notice-bad", tool_source=FakeToolSource(tool_def("t1"))),
                config={"notice_text": "Unknown placeholder {oops}."},
            )
