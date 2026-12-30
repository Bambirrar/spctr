"""Metrics sink tests (AC5): JSONL records, usage proxies."""

from __future__ import annotations

import json

import pytest
from sr2.models import TextBlock, TokenUsage, ToolUseBlock
from sr2.pipeline.events import Event, EventPhase
from sr2.protocols.llm import CompletionResponse

from tests.test_gating_core import (
    FakeSelectorLLM,
    FakeToolSource,
    make_deps,
    make_skill_gate,
    make_tool_gate,
    selection_payload,
    tool_def,
    turn_events,
)

T1 = {"name": "t1", "kind": "tool", "confidence": 0.95}
T2 = {"name": "t2", "kind": "tool", "confidence": 0.4}
ALPHA = {"name": "alpha", "kind": "skill", "confidence": 0.95}


@pytest.fixture
def sr2_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SR2_HOME", str(tmp_path))
    return tmp_path


def _selection_file(tmp_path, session_id: str):
    return tmp_path / "state" / "gates" / session_id / "selections.jsonl"


def _tool_use_event(name: str) -> Event:
    return Event(
        name="tool_use_emitted",
        phase=EventPhase.COMPLETED,
        source_layer="orchestrator",
        data=[ToolUseBlock(id="call-1", name=name, input={"skill_name": name})],
    )


def _assistant_event(text: str) -> Event:
    return Event(
        name="assistant_response",
        phase=EventPhase.COMPLETED,
        source_layer="orchestrator",
        data=CompletionResponse(
            id="final",
            content=[TextBlock(text=text)],
            stop_reason="end_turn",
            usage=TokenUsage(),
        ),
    )


def _turn_end_event() -> Event:
    return Event(name="turn_end", phase=EventPhase.COMPLETED, source_layer="engine")


def _deps(llm, session_id: str):
    return make_deps(
        llm,
        session_id=session_id,
        tool_source=FakeToolSource(
            tool_def("t1"), tool_def("t2"), tool_def("load_skill")
        ),
        skill_catalog=[("alpha", "Does alpha things")],
        skill_content=lambda name: {"alpha": "ALPHA CONTENT"}.get(name),
    )


class TestMetricsRecords:
    async def test_one_line_with_ts_turn_prompt_and_candidates(self, sr2_home, tmp_path):
        """AC5-r1: one JSON line with ts, turn, prompt excerpt, candidates."""
        gate = make_tool_gate(_deps(FakeSelectorLLM(selection_payload(T1, T2)), "metrics-1"))
        await gate.provide(turn_events("please run the deploy"))
        await gate.provide([_turn_end_event()])

        path = _selection_file(sr2_home, "metrics-1")
        lines = path.read_text().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["turn"] == 1
        assert record["session"] == "metrics-1"
        assert record["prompt"] == "please run the deploy"
        assert record["error"] is None
        assert record["ts"]
        assert record["candidates"] == [
            {"name": "t1", "kind": "tool", "confidence": 0.95, "decision": "enabled", "used": False},
            {"name": "t2", "kind": "tool", "confidence": 0.4, "decision": "shortlist", "used": False},
        ]

    async def test_usage_proxies_mark_used(self, sr2_home):
        """AC5-r2: enabled tool called + skill name in output → used=true."""
        llm = FakeSelectorLLM(selection_payload(T1, ALPHA))
        tool_gate = make_tool_gate(_deps(llm, "metrics-2"))
        skill_gate = make_skill_gate(_deps(llm, "metrics-2"))
        events = turn_events()
        await tool_gate.provide(events)
        await skill_gate.resolve(events)

        await tool_gate.provide([_tool_use_event("t1")])
        await skill_gate.resolve([_assistant_event("I consulted alpha for this.")])
        await skill_gate.resolve([_turn_end_event()])

        record = json.loads(_selection_file(sr2_home, "metrics-2").read_text().splitlines()[0])
        by_name = {c["name"]: c for c in record["candidates"]}
        assert by_name["t1"]["used"] is True
        assert by_name["alpha"]["used"] is True

    async def test_uncalled_candidates_stay_unused(self, sr2_home):
        llm = FakeSelectorLLM(selection_payload(T1, T2))
        gate = make_tool_gate(_deps(llm, "metrics-3"))
        await gate.provide(turn_events())
        await gate.provide([_tool_use_event("load_skill")])
        await gate.provide([_turn_end_event()])

        record = json.loads(_selection_file(sr2_home, "metrics-3").read_text().splitlines()[0])
        assert all(c["used"] is False for c in record["candidates"])

    async def test_metrics_false_writes_nothing(self, sr2_home):
        llm = FakeSelectorLLM(selection_payload(T1))
        gate = make_tool_gate(_deps(llm, "metrics-4"), config={"metrics": False})
        await gate.provide(turn_events())
        await gate.provide([_turn_end_event()])
        assert not _selection_file(sr2_home, "metrics-4").exists()

    async def test_failed_selector_is_recorded(self, sr2_home):
        gate = make_tool_gate(_deps(FakeSelectorLLM(error=RuntimeError("down")), "metrics-5"))
        await gate.provide(turn_events())
        await gate.provide([_turn_end_event()])

        record = json.loads(_selection_file(sr2_home, "metrics-5").read_text().splitlines()[0])
        assert record["error"] == "selector_error"
        assert record["candidates"] == []

    async def test_each_turn_appends_one_line(self, sr2_home):
        llm = FakeSelectorLLM(selection_payload(T1))
        gate = make_tool_gate(_deps(llm, "metrics-6"))
        await gate.provide(turn_events("turn one"))
        await gate.provide([_turn_end_event()])
        await gate.provide(turn_events("turn two"))
        await gate.provide([_turn_end_event()])

        path = _selection_file(sr2_home, "metrics-6")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(records) == 2
        assert [r["turn"] for r in records] == [1, 2]
        assert [r["prompt"] for r in records] == ["turn one", "turn two"]

    async def test_metrics_write_failure_never_breaks_the_turn(self, tmp_path, monkeypatch):
        """A metrics failure is swallowed — no exception reaches the pipeline."""
        blocker = tmp_path / "blocker"
        blocker.write_text("a file, not a directory")
        llm = FakeSelectorLLM(selection_payload(T1))
        gate = make_tool_gate(_deps(llm, "metrics-7"))
        monkeypatch.setattr(
            "spctr.gating.metrics.resolve_sr2_home", lambda: blocker / "state"
        )
        defs = await gate.provide(turn_events())
        assert [d.name for d in defs] == ["t1"]  # the turn proceeds normally
