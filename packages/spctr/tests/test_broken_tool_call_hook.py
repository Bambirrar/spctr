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
from sr2.models import TextBlock, TokenUsage
from sr2.protocols.llm import CompletionRequest, CompletionResponse, StreamEvent
from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.runtime import Runtime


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
    """AC5-r1: two corrections still produce one signal at turn end."""
    out = tmp_path / "signal.json"
    runtime, session = _session(
        BROKEN, BROKEN, "VERDICT: DONE", command=f"cat > {shlex.quote(str(out))}"
    )
    try:
        result = await session.handle_user_message("go")
        assert result.text == "VERDICT: DONE"
        await runtime.aclose()
        payload = _payload(out)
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
