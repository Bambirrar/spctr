"""AC5 (sr2-216): one non-disclosing BrokenToolCall signal per turn.

The producer is the real SR2 turn loop with a scripted provider; the consumer
is the real hook runner and a real shell command writing its stdin to a file.
"""
from __future__ import annotations

import json
import logging
import shlex
from unittest.mock import AsyncMock, patch

import pytest

from sr2.config.models import BrokenToolCallError
from sr2.models import TextBlock, TokenUsage, ToolDefinition
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent
from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.runtime import Runtime
from spctr.session import _BrokenCallObserver


BROKEN = (
    "<tool_call>write_file<arg_key>path</arg_key>"
    "<arg_value>/tmp/x</arg_value></tool_call>"
)


class ScriptedLLM:
    """Provider-boundary fake returning one scripted reply per stream call."""

    model = "scripted-model"

    def __init__(self, *replies: str) -> None:
        self._replies = list(replies)

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        raise NotImplementedError

    async def stream(self, request: CompletionRequest):
        reply = self._replies.pop(0) if self._replies else "VERDICT: DONE"
        yield StreamEvent(type="text", text=reply)
        yield StreamEvent(type="end")


def _config(command: str | None = None) -> SpctrConfig:
    hooks = (
        {"BrokenToolCall": [{"command": command}]} if command is not None else {}
    )
    return SpctrConfig(
        agent=AgentConfig(
            name="signal-agent",
            default_skills=False,
            tools=[
                {
                    "name": "terminal",
                    "class_path": "spctr.tools.builtins.terminal.TerminalTool",
                    "config": {},
                }
            ],
        ),
        models={"default": ModelConfig(model="scripted-model")},
        hooks=hooks,
        provenance_store_path="",
        memory_store_dsn="",
        pipeline={
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [
                        {"type": "static", "config": {"text": "scripted"}}
                    ],
                },
                {
                    "name": "tools",
                    "target": "tools",
                    "resolvers": [],
                    "tool_providers": [{"type": "spctr_tools"}],
                },
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                },
            ]
        },
    )


def _session(*replies: str, command: str | None = None):
    llm = ScriptedLLM(*replies)
    with patch("spctr.live_llm.LiteLLMCallable", return_value=llm):
        runtime = Runtime(_config(command))
    session = runtime.new_session("broken-frame")
    session.set_run_context(
        RunContext(interface="single_shot", mode=RunMode.HEADLESS, source=None)
    )
    return runtime, session


def _payload(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


async def test_ac5_r1_two_corrections_emit_one_recovered_signal(tmp_path):
    """AC5-r1: two corrections still produce exactly one signal at turn end.

    The signal file is appended to by every emission, so a duplicate
    emission (e.g. one per correction) is observable as two JSON documents.
    """
    out = tmp_path / "signals.jsonl"
    signal_file = shlex.quote(str(out))
    runtime, session = _session(
        BROKEN, BROKEN, "VERDICT: DONE",
        command=f"cat >> {signal_file}; echo >> {signal_file}",
    )
    try:
        result = await session.handle_user_message("go")
        assert result.text == "VERDICT: DONE"
        await runtime.aclose()
        raw = out.read_text(encoding="utf-8")
        # Exactly one signal for the whole two-correction turn: one JSON
        # document, not one per broken reply.
        lines = [line for line in raw.splitlines() if line.strip()]
        assert len(lines) == 1, raw
        payload = json.loads(lines[0])
        assert payload == {
            "session_id": "broken-frame",
            "hook_event_name": "BrokenToolCall",
            "interface": "single_shot",
            "agent": "signal-agent",
            "model": "scripted-model",
            "group": "unknown_tool",
            "tool_name": "write_file",
            "recovered": True,
            "observed": (
                "Broken tool call in session broken-frame (agent signal-agent, "
                "model scripted-model, group unknown_tool, tool write_file, recovered)."
            ),
        }
    finally:
        await runtime.aclose()


@pytest.mark.parametrize(
    ("command", "log_text"),
    [("false", "exited with code 1"), ("sleep 30", "timed out")],
    ids=["fails", "hangs"],
)
async def test_ac5_r2_signal_failure_does_not_change_turn(
    tmp_path, caplog, monkeypatch, command, log_text
):
    """AC5-r2: a failing or hanging signal is logged, never raised."""
    monkeypatch.setattr("spctr.hooks.HOOK_TIMEOUT_S", 0.1)
    caplog.set_level(logging.INFO, logger="spctr")
    runtime, session = _session(BROKEN, "VERDICT: DONE", command=command)
    try:
        result = await session.handle_user_message("go")
        assert result.text == "VERDICT: DONE"
        await runtime.aclose()
        records = [r for r in caplog.records if r.name == "spctr.hooks"]
        assert any(log_text in r.getMessage() for r in records), caplog.text
    finally:
        await runtime.aclose()


async def test_ac5_r3_broken_reply_text_is_not_in_signal(tmp_path):
    """AC5-r3: even a command-bearing broken reply contributes no text."""
    secret = "SECRET-BROKEN-COMMAND-9f27"
    broken = (
        "<tool_call>write_file<arg_key>command</arg_key>"
        f"<arg_value>echo {secret}</arg_value></tool_call>"
    )
    out = tmp_path / "signal.json"
    runtime, session = _session(
        broken, "VERDICT: DONE", command=f"cat > {shlex.quote(str(out))}"
    )
    try:
        result = await session.handle_user_message("go")
        assert result.text == "VERDICT: DONE"
        await runtime.aclose()
        raw = out.read_text(encoding="utf-8")
        assert secret not in raw
        assert broken not in raw
        assert "write_file" in raw  # the typed tool name is still present
    finally:
        await runtime.aclose()


async def test_ac5_r4_without_command_only_logs(caplog):
    """AC5-r4: no configured command means the observation log, no runner."""
    caplog.set_level(logging.INFO, logger="spctr")
    recorder = AsyncMock()
    runtime, session = _session(BROKEN, "VERDICT: DONE")
    try:
        with patch("spctr.session.run_hooks", recorder):
            result = await session.handle_user_message("go")
            assert result.text == "VERDICT: DONE"
            await runtime.aclose()
        recorder.assert_not_awaited()
        assert any(
            r.name == "spctr.session" and "BrokenToolCall signal" in r.getMessage()
            for r in caplog.records
        ), caplog.text
        assert not any(r.name == "spctr.hooks" for r in caplog.records)
    finally:
        await runtime.aclose()


async def test_broken_tool_call_error_emits_one_unrecovered_signal(tmp_path):
    """FR 11: the error path also records once, with recovered=false."""
    out = tmp_path / "signal.json"
    runtime, session = _session(
        BROKEN, BROKEN, BROKEN, command=f"cat > {shlex.quote(str(out))}"
    )
    try:
        with pytest.raises(BrokenToolCallError):
            await session.handle_user_message("go")
        await runtime.aclose()
        payload = _payload(out)
        assert payload["recovered"] is False
        assert payload["hook_event_name"] == "BrokenToolCall"
        assert payload["group"] == "unknown_tool"
        assert payload["tool_name"] == "write_file"
    finally:
        await runtime.aclose()


async def test_stray_tag_emits_signal(tmp_path):
    """FR 7/11: a stray tag is a signal too, with its own group."""
    out = tmp_path / "signal.json"
    runtime, session = _session(
        "<tool_call>plain answer", command=f"cat > {shlex.quote(str(out))}"
    )
    try:
        result = await session.handle_user_message("go")
        assert result.text == "plain answer"
        await runtime.aclose()
        payload = _payload(out)
        assert payload["group"] == "stray_tag"
        assert payload["tool_name"] is None
        assert payload["recovered"] is True
    finally:
        await runtime.aclose()


async def test_stray_tag_no_tools_offers_stray_tag_group(tmp_path):
    """A stray tag with no tools offered keeps group stray_tag (SR2 FR 8).

    SR2's stray-tag path yields reason stray_tool_tag / group stray_tag
    regardless of the offered tool list; the observer must not relabel it
    tools_off. One signal, exactly one.
    """
    out = tmp_path / "signals.jsonl"
    signal_file = shlex.quote(str(out))
    # A config whose pipeline offers no tool providers.
    config = _config(command=f"cat >> {signal_file}; echo >> {signal_file}")
    config.agent.tools = []
    config.pipeline.layers[1].tool_providers = []
    llm = ScriptedLLM("<tool_call>plain answer")
    with patch("spctr.live_llm.LiteLLMCallable", return_value=llm):
        runtime = Runtime(config)
    session = runtime.new_session("stray-no-tools-frame")
    session.set_run_context(
        RunContext(interface="single_shot", mode=RunMode.HEADLESS, source=None)
    )
    try:
        result = await session.handle_user_message("go")
        assert result.text == "plain answer"
        await runtime.aclose()
        lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        payload = json.loads(lines[0])
        assert payload["group"] == "stray_tag"
        assert payload["tool_name"] is None
        assert payload["recovered"] is True
    finally:
        await runtime.aclose()


async def test_rebuild_mid_session_still_signals(tmp_path):
    """A config-reload-driven deferred SR2 rebuild keeps the signal (AC5).

    apply_config(rebuild_sr2=True) defers the rebuild to the next turn; the
    rebuilt SR2 must still be wrapped in the broken-call observer, otherwise
    a broken reply after the rebuild produces no emission.
    """
    out = tmp_path / "signals.jsonl"
    signal_file = shlex.quote(str(out))
    runtime, session = _session(
        "first answer", BROKEN, "VERDICT: DONE",
        command=f"cat >> {signal_file}; echo >> {signal_file}",
    )
    try:
        first = await session.handle_user_message("go")
        assert first.text == "first answer"
        # Simulate a pipeline change on config reload: deferred rebuild.
        session.apply_config(session.config, rebuild_sr2=True)
        result = await session.handle_user_message("go")
        assert result.text == "VERDICT: DONE"
        await runtime.aclose()
        lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1, out.read_text(encoding="utf-8")
        payload = json.loads(lines[0])
        assert payload["hook_event_name"] == "BrokenToolCall"
        assert payload["group"] == "unknown_tool"
        assert payload["tool_name"] == "write_file"
        assert payload["recovered"] is True
    finally:
        await runtime.aclose()


async def test_rebuild_then_three_broken_calls_emit_one_unrecovered(tmp_path):
    """After a mid-session rebuild, three broken replies raise and signal once.

    G's reproduction: BrokenToolCallError with zero emissions. The rebuilt
    SR2 must still be observed so the error path records exactly one signal.
    """
    out = tmp_path / "signals.jsonl"
    signal_file = shlex.quote(str(out))
    runtime, session = _session(
        "first answer", BROKEN, BROKEN, BROKEN,
        command=f"cat >> {signal_file}; echo >> {signal_file}",
    )
    try:
        first = await session.handle_user_message("go")
        assert first.text == "first answer"
        session.apply_config(session.config, rebuild_sr2=True)
        with pytest.raises(BrokenToolCallError):
            await session.handle_user_message("go")
        await runtime.aclose()
        lines = [line for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1, out.read_text(encoding="utf-8")
        payload = json.loads(lines[0])
        assert payload["recovered"] is False
        assert payload["group"] == "unknown_tool"
        assert payload["tool_name"] == "write_file"
    finally:
        await runtime.aclose()


async def test_observer_ignores_stray_when_inner_reports_retry_meta():
    """The observer defers stray-tag classification to SR2's retry meta.

    Direct observer unit test: a stray-tagged text-only stream must not
    append to the turn's observation list (SR2 emits its own retry event
    with group stray_tag); a broken call must append exactly one.
    """
    observations: list[dict] = []
    observer = _BrokenCallObserver(ScriptedLLM("<tool_call>plain answer"))
    observer.observe_turn(observations)
    request = CompletionRequest(
        messages=[], tools=[ToolDefinition(name="write_file", input_schema={})]
    )
    _ = [event async for event in observer.stream(request)]
    assert observations == []  # stray tag: no observation, meta carries it

    observations2: list[dict] = []
    observer2 = _BrokenCallObserver(ScriptedLLM(BROKEN))
    observer2.observe_turn(observations2)
    _ = [event async for event in observer2.stream(request)]
    assert observations2 == [{"group": "unknown_tool", "tool_name": "write_file"}]
