"""Skill gate tests (AC1, AC3-r2): selection → resolved layer content."""

from __future__ import annotations

import logging

from tests.test_gating_core import (
    FakeSelectorLLM,
    FakeToolSource,
    make_deps,
    make_skill_gate,
    selection_payload,
    tool_def,
    turn_events,
)

ALPHA_CONTENT = "ALPHA CONTENT — the full body of skill alpha."
BETA_CONTENT = "BETA CONTENT — the full body of skill beta."


def _gate(llm: FakeSelectorLLM):
    return make_skill_gate(
        make_deps(
            llm,
            session_id="skill-gate",
            tool_source=FakeToolSource(tool_def("t1")),
            skill_catalog=[("alpha", "Does alpha things"), ("beta", "Does beta things")],
            skill_content=lambda name: {"alpha": ALPHA_CONTENT, "beta": BETA_CONTENT}.get(name),
        ),
        config={"confidence_threshold": 0.9},
    )


def _texts(resolved) -> str:
    return "\n".join(block.text for block in resolved.content)


class TestSkillGate:
    async def test_above_threshold_injects_full_content(self):
        """AC1-r1: alpha at 0.95 ≥ 0.9 → alpha's full content is resolved."""
        gate = _gate(
            FakeSelectorLLM(
                selection_payload({"name": "alpha", "kind": "skill", "confidence": 0.95})
            )
        )
        resolved = await gate.resolve(turn_events())
        assert ALPHA_CONTENT in _texts(resolved)

    async def test_below_threshold_injects_description_line_only(self):
        """AC1-r2: alpha at 0.5 < 0.9 → only the `alpha: <description>` line."""
        gate = _gate(
            FakeSelectorLLM(
                selection_payload({"name": "alpha", "kind": "skill", "confidence": 0.5})
            )
        )
        resolved = await gate.resolve(turn_events())
        assert "- alpha: Does alpha things" in _texts(resolved)
        assert ALPHA_CONTENT not in _texts(resolved)

    async def test_unselected_skill_appears_nowhere(self):
        """AC1-r3: the selector returns only alpha; beta appears nowhere."""
        gate = _gate(
            FakeSelectorLLM(
                selection_payload({"name": "alpha", "kind": "skill", "confidence": 0.95})
            )
        )
        resolved = await gate.resolve(turn_events())
        assert "beta" not in _texts(resolved)

    async def test_unparseable_output_injects_nothing_and_logs(self, caplog):
        """AC3-r2 (skill leg): `not json` → nothing injected, warning logged."""
        gate = _gate(FakeSelectorLLM("not json"))
        with caplog.at_level(logging.WARNING, logger="spctr.gating.core"):
            resolved = await gate.resolve(turn_events())
        assert resolved.content == []
        assert any("selector failed" in record.message for record in caplog.records)

    async def test_raising_selector_injects_nothing(self):
        gate = _gate(FakeSelectorLLM(error=RuntimeError("relay down")))
        resolved = await gate.resolve(turn_events())
        assert resolved.content == []

    async def test_hallucinated_name_is_dropped(self):
        """A selected name absent from the catalog injects nothing."""
        gate = _gate(
            FakeSelectorLLM(
                selection_payload({"name": "ghost", "kind": "skill", "confidence": 0.99})
            )
        )
        resolved = await gate.resolve(turn_events())
        assert resolved.content == []

    async def test_confidence_exactly_at_threshold_gets_full_content(self):
        """Boundary: AC1 says ≥ threshold — a 0.9 confidence at 0.9 is injected."""
        gate = _gate(
            FakeSelectorLLM(
                selection_payload({"name": "alpha", "kind": "skill", "confidence": 0.9})
            )
        )
        resolved = await gate.resolve(turn_events())
        assert ALPHA_CONTENT in _texts(resolved)

    async def test_empty_prompt_still_selects(self):
        """Boundary: an empty prompt is still a turn — one call, no injection."""
        llm = FakeSelectorLLM(
            selection_payload({"name": "alpha", "kind": "skill", "confidence": 0.5})
        )
        gate = _gate(llm)
        resolved = await gate.resolve(turn_events(""))
        assert llm.calls == 1
        assert resolved.content[0].text == "- alpha: Does alpha things"
