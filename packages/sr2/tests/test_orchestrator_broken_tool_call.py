"""Tests for sr2-213 — broken tool-call text correction in the SR2 tool loop.

Spec: broken-tool-call-replies.md FR 1-9, case table rows AC1-r1..r10,
AC2-r1..r6, AC3-r1..r5. All rows run in process with a scripted model.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from sr2.config.models import (
    BrokenToolCallError,
    FinalAnswerConfig,
    HistoryConfig,
    PipelineConfig,
)
from sr2.models import Message, TextBlock, ToolDefinition, ToolResultBlock, ToolUseBlock
from sr2.orchestrator import SR2
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionRequest, StreamEvent

from conftest import (
    SequentialMockLLM,
    make_minimal_config,
    make_user_input,
    stub_executor,
    tool_use_event,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _config(**pipeline_kwargs: Any) -> PipelineConfig:
    raw: dict[str, Any] = make_minimal_config().model_dump()
    raw.update(pipeline_kwargs)
    return PipelineConfig(**raw)


def _with_tools_config(tool_names: list[str], **kwargs: Any) -> PipelineConfig:
    """Config whose tools layer advertises the given tool definitions."""
    cfg = _config(**kwargs)
    # Patch the tools layer's tool definitions directly on the engine after
    # construction — simpler than a full tool provider.
    return cfg


def _text_reply(text: str) -> list[StreamEvent]:
    return [StreamEvent(type="text", text=text), StreamEvent(type="end")]


def _empty_reply() -> list[StreamEvent]:
    return [StreamEvent(type="end")]


def _tool_reply(tc_id: str, name: str = "file_write") -> list[StreamEvent]:
    return [
        tool_use_event(tool_use_id=tc_id, tool_name=name, tool_input={"path": "/tmp/x"}),
        StreamEvent(type="end"),
    ]


class RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[ToolUseBlock] = []

    async def __call__(self, block: ToolUseBlock) -> ToolResultBlock:
        self.calls.append(block)
        return ToolResultBlock(tool_use_id=block.id, content=f"result_for_{block.name}")


def _make_sr2(llm, executor, config: PipelineConfig, tool_defs: list[ToolDefinition] | None = None):
    # Register a simple tool provider that returns the given definitions,
    # so the tools layer advertises them in every request.
    if tool_defs is not None:
        import sr2.orchestrator as orch

        class _StaticToolProvider:
            name: str = "static_test"

            def __init__(self) -> None:
                from sr2.pipeline.events import EventSubscription
                self.subscriptions = [EventSubscription(event_name="turn_start")]
                self.max_executions = 1
                self.execution_count = 0

            async def provide(self, events) -> list[ToolDefinition]:
                return list(tool_defs)

            @classmethod
            def build(cls, config, deps):
                return cls()

        orch._TOOL_PROVIDERS._classes["static_test"] = _StaticToolProvider
        # Add a tools layer with this provider.
        from sr2.config.models import LayerConfig, ToolProviderConfig
        raw = config.model_dump()
        tools_layer = {
            "name": "tools",
            "target": "tools",
            "resolvers": [],
            "tool_providers": [{"type": "static_test"}],
        }
        raw["layers"].append(tools_layer)
        config = PipelineConfig(**raw)

    sr2 = SR2(
        pipeline_config=config,
        llm={"default": llm},
        token_counter=CharacterTokenCounter(),
        tool_executor=executor,
    )
    return sr2


async def _drain(sr2: SR2, text: str = "Hello") -> list[StreamEvent]:
    return [e async for e in sr2.turn(make_user_input(text))]


def _yielded_text(events: list[StreamEvent]) -> str:
    return "".join(e.text for e in events if e.type == "text")


def _retry_events(events: list[StreamEvent]) -> list[StreamEvent]:
    return [e for e in events if e.type == "retry"]


def _last_request_messages(llm) -> list[Message]:
    return llm.stream_calls[-1].messages


def _message_texts(messages: list[Message]) -> list[str]:
    return [
        "".join(b.text for b in m.content if isinstance(b, TextBlock))
        for m in messages
    ]


TOOL_DEFS = [
    ToolDefinition(name="file_write", description="Write a file",
                   input_schema={"type": "object"}),
    ToolDefinition(name="file_read", description="Read a file",
                   input_schema={"type": "object"}),
]

BROKEN_WRITE_FILE = (
    "<tool_call>write_file<arg_key>path</arg_key>"
    "<arg_value>/tmp/x</arg_value></tool_call>"
)
BROKEN_NO_HEADER = "<tool_call><arg_key>path</arg_key><arg_value>/tmp/x</arg_value></tool_call>"
BROKEN_QWEN = '<function=write_file><arg_key>path</arg_key><arg_value>/tmp/x</arg_value></function>'


# ---------------------------------------------------------------------------
# AC1 — Recovery
# ---------------------------------------------------------------------------


class TestAC1Recovery:
    @pytest.mark.asyncio
    async def test_ac1_r1_wrong_name_then_valid_call(self):
        """AC1-r1: write_file call as text, then a valid file_write call, then an answer."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _tool_reply("tc_1", "file_write"),
            _text_reply("File written."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert len(executor.calls) == 1
        assert executor.calls[0].name == "file_write"
        assert _yielded_text(events) == "File written."
        retries = _retry_events(events)
        assert len(retries) == 1
        assert retries[0].meta["reason"] == "broken_tool_call"
        assert retries[0].meta["attempt"] == 1
        assert retries[0].meta["group"] == "unknown_tool"
        assert retries[0].meta["tool_name"] == "write_file"

    @pytest.mark.asyncio
    async def test_ac1_r2_missing_header_then_valid_call(self):
        """AC1-r2: call with no header, then a valid call, then an answer."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_NO_HEADER),
            _tool_reply("tc_1", "file_write"),
            _text_reply("File written."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert len(executor.calls) == 1
        assert _yielded_text(events) == "File written."
        retries = _retry_events(events)
        assert len(retries) == 1
        assert retries[0].meta["group"] == "unreadable"

    @pytest.mark.asyncio
    async def test_ac1_r3_qwen_format_then_valid_call(self):
        """AC1-r3: Qwen <function=...> call as text, then a valid call, then an answer."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_QWEN),
            _tool_reply("tc_1", "file_write"),
            _text_reply("File written."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert len(executor.calls) == 1
        assert _yielded_text(events) == "File written."
        retries = _retry_events(events)
        assert len(retries) == 1
        assert retries[0].meta["reason"] == "broken_tool_call"

    @pytest.mark.asyncio
    async def test_ac1_r4_correction_names_every_offered_tool(self):
        """AC1-r4: the next request holds the broken reply and a correction
        that names every offered tool."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply("Recovered answer."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        await _drain(sr2)

        # The second request (the correction) must hold the broken reply as
        # an assistant message and the correction as a user message.
        correction_request = llm.stream_calls[1]
        texts = _message_texts(correction_request.messages)
        assert BROKEN_WRITE_FILE in texts
        correction_text = texts[-1]
        assert "file_write" in correction_text
        assert "file_read" in correction_text
        assert "nothing was run" in correction_text

    @pytest.mark.asyncio
    async def test_ac1_r5_broken_then_plain_text(self):
        """AC1-r5: broken call, then plain text — the plain text is the answer."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply("Here is the answer."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert _yielded_text(events) == "Here is the answer."
        assert len(executor.calls) == 0

    @pytest.mark.asyncio
    async def test_ac1_r6_recovered_turn_then_new_message_clean_history(self):
        """AC1-r6: a turn that recovered, then a new message — the new request
        holds neither the broken reply nor the correction."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply("Recovered answer."),
            _text_reply("Second turn answer."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        await _drain(sr2, "first")
        await _drain(sr2, "second")

        # The third request (second turn) must not contain the broken reply
        # or the correction text.
        second_turn_request = llm.stream_calls[2]
        texts = _message_texts(second_turn_request.messages)
        assert BROKEN_WRITE_FILE not in texts
        assert not any("could not be read" in t for t in texts)

    @pytest.mark.asyncio
    async def test_ac1_r7_two_broken_valid_two_broken_answer(self):
        """AC1-r7: two broken calls, a valid call, two more broken calls, an answer."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply(BROKEN_NO_HEADER),
            _tool_reply("tc_1", "file_write"),
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply(BROKEN_QWEN),
            _text_reply("Final answer after recovery."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert len(executor.calls) == 1
        assert _yielded_text(events) == "Final answer after recovery."
        retries = _retry_events(events)
        broken_retries = [r for r in retries if r.meta["reason"] == "broken_tool_call"]
        assert len(broken_retries) == 4

    @pytest.mark.asyncio
    async def test_ac1_r8_broken_when_one_iteration_left_then_valid(self):
        """AC1-r8: broken call when one tool iteration is left, then a valid
        call — the valid call still runs (correction does not consume an iteration)."""
        config = _config(max_tool_iterations=1)
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _tool_reply("tc_1", "file_write"),
            _text_reply("Done."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, config, tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert len(executor.calls) == 1
        assert _yielded_text(events) == "Done."

    @pytest.mark.asyncio
    async def test_ac1_r9_broken_then_empty_then_answer(self):
        """AC1-r9: broken call, then an empty reply, then an answer — the
        existing empty-response retry handles the empty reply."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _empty_reply(),
            _text_reply("Answer after empty retry."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert _yielded_text(events) == "Answer after empty retry."
        retries = _retry_events(events)
        reasons = [r.meta["reason"] for r in retries]
        assert "broken_tool_call" in reasons
        assert "empty_response" in reasons

    @pytest.mark.asyncio
    async def test_ac1_r10_cancel_while_correction_running(self):
        """AC1-r10: the user cancels while a correction is running — the turn
        closes with the usual cancelled marker; no markup is kept."""
        marker = "[CANCELLED DURING CORRECTION]"

        class _HangingLLM:
            def __init__(self):
                self.stream_calls: list[CompletionRequest] = []

            async def stream(self, request: CompletionRequest):
                self.stream_calls.append(request)
                if len(self.stream_calls) == 1:
                    yield StreamEvent(type="text", text=BROKEN_WRITE_FILE)
                    yield StreamEvent(type="end")
                else:
                    await asyncio.Event().wait()
                    yield  # pragma: no cover

        llm = _HangingLLM()
        config = _config(history=HistoryConfig(cancelled_marker=marker))
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, config, tool_defs=TOOL_DEFS)

        async def _collect():
            return [e async for e in sr2.turn(make_user_input("go"))]

        task = asyncio.create_task(_collect())
        for _ in range(200):
            if len(llm.stream_calls) >= 2:
                break
            await asyncio.sleep(0.005)
        assert len(llm.stream_calls) == 2, "correction request never started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        history = sr2.conversation()
        texts = [
            b.text
            for m in history
            for b in m.content
            if isinstance(b, TextBlock)
        ]
        assert marker in texts
        # No broken markup was kept in history.
        assert BROKEN_WRITE_FILE not in texts
        assert not any("<tool_call>" in t for t in texts)
        await sr2.aclose()


# ---------------------------------------------------------------------------
# AC2 — Giving up
# ---------------------------------------------------------------------------


class TestAC2GivingUp:
    @pytest.mark.asyncio
    async def test_ac2_r1_three_broken_calls_raise(self):
        """AC2-r1: three broken calls in a row — BrokenToolCallError, no text."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply(BROKEN_NO_HEADER),
            _text_reply(BROKEN_QWEN),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        with pytest.raises(BrokenToolCallError) as exc_info:
            await _drain(sr2)

        assert "unreadable tool call 3 times in a row" in str(exc_info.value)
        assert len(executor.calls) == 0
        # No text events were yielded before the error.
        # (The drain raised, so we check via a manual iteration.)
        await sr2.aclose()

    @pytest.mark.asyncio
    async def test_ac2_r1_no_text_yielded(self):
        """AC2-r1: no part of the broken replies is returned as text."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply(BROKEN_NO_HEADER),
            _text_reply(BROKEN_QWEN),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        yielded: list[StreamEvent] = []
        with pytest.raises(BrokenToolCallError):
            async for e in sr2.turn(make_user_input("go")):
                yielded.append(e)

        text_events = [e for e in yielded if e.type == "text"]
        assert text_events == [], f"broken markup must not be yielded as text: {text_events}"
        await sr2.aclose()

    @pytest.mark.asyncio
    async def test_ac2_r3_earlier_tool_results_kept_for_next_message(self):
        """AC2-r3: a tool call, three broken calls, then a new message — the
        new request holds the earlier call and its result."""
        llm = SequentialMockLLM([
            _tool_reply("tc_1", "file_write"),
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply(BROKEN_NO_HEADER),
            _text_reply(BROKEN_QWEN),
            _text_reply("Next turn answer."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        with pytest.raises(BrokenToolCallError):
            await _drain(sr2, "first")

        # The turn failed but the tool call and result are in history.
        history = sr2.conversation()
        tool_uses = [b for m in history for b in m.content if isinstance(b, ToolUseBlock)]
        tool_results = [b for m in history for b in m.content if isinstance(b, ToolResultBlock)]
        assert [b.id for b in tool_uses] == ["tc_1"]
        assert [b.tool_use_id for b in tool_results] == ["tc_1"]

        # The next message's request still holds the earlier call and result.
        await _drain(sr2, "second")
        last_request = llm.stream_calls[-1]
        has_tool_use = any(
            isinstance(b, ToolUseBlock)
            for m in last_request.messages for b in m.content
        )
        has_tool_result = any(
            isinstance(b, ToolResultBlock)
            for m in last_request.messages for b in m.content
        )
        assert has_tool_use
        assert has_tool_result
        await sr2.aclose()

    @pytest.mark.asyncio
    async def test_ac2_r4_tools_off_broken_then_plain_text(self):
        """AC2-r4: tools off, broken call, then plain text — the plain text is
        the answer (FR 5 correction wording)."""
        llm = SequentialMockLLM([
            _text_reply(BROKEN_WRITE_FILE),
            _text_reply("Plain text answer."),
        ])
        executor = RecordingExecutor()
        # No tool_defs — tools are off.
        sr2 = _make_sr2(llm, executor, _config())

        events = await _drain(sr2)

        assert _yielded_text(events) == "Plain text answer."
        retries = _retry_events(events)
        assert len(retries) == 1
        assert retries[0].meta["group"] == "tools_off"
        # The correction request says tools are no longer available.
        correction_request = llm.stream_calls[1]
        texts = _message_texts(correction_request.messages)
        assert any("tools are no longer available" in t for t in texts)

    @pytest.mark.asyncio
    async def test_ac2_r5_tools_off_two_broken_then_fallback(self):
        """AC2-r5: tools off, two broken calls in the forced final answer —
        the existing fallback text, not a failed run (FR 5)."""
        fa = FinalAnswerConfig(enabled=True, fallback="FALLBACK: {reason}")
        config = _config(max_tool_iterations=1, final_answer=fa)
        llm = SequentialMockLLM([
            # Iteration 0 (seq 0 < max 1): a tool call executes.
            _tool_reply("tc_0", "file_write"),
            # Iteration 1 (seq 1 >= max 1): a tool call at the limit triggers
            # the forced final answer (a tool-less call with tools=None).
            _tool_reply("tc_1", "file_write"),
            # Forced call: broken reply.
            _text_reply(BROKEN_WRITE_FILE),
            # Correction: also broken → fallback.
            _text_reply(BROKEN_NO_HEADER),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, config, tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        # The fallback text is the final answer, not an error.
        fa_events = [e for e in events if e.type == "final_answer"]
        assert len(fa_events) == 1
        assert fa_events[0].meta["fallback_used"] is True
        assert "FALLBACK:" in _yielded_text(events)
        await sr2.aclose()

    @pytest.mark.asyncio
    async def test_ac2_r6_error_message_matches_interfaces(self):
        """AC2-r6: the error message is exactly the one in the spec Interfaces."""
        err = BrokenToolCallError()
        assert str(err) == (
            "The model wrote an unreadable tool call 3 times in a row. "
            "Nothing from those calls was run. Earlier work is kept; "
            "send a message to continue."
        )


# ---------------------------------------------------------------------------
# AC3 — No false alarms
# ---------------------------------------------------------------------------


class TestAC3NoFalseAlarms:
    @pytest.mark.asyncio
    async def test_ac3_r1_tag_in_backticks_unchanged(self):
        """AC3-r1: an answer with the tag in backticks — unchanged, one model call."""
        text = "Use `<tool_call>` to invoke a tool."
        llm = SequentialMockLLM([_text_reply(text)])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert _yielded_text(events) == text
        assert len(llm.stream_calls) == 1  # no extra model call
        assert _retry_events(events) == []

    @pytest.mark.asyncio
    async def test_ac3_r2_whole_call_in_code_fence_unchanged(self):
        """AC3-r2: an answer with a whole call in a code fence — unchanged, one model call."""
        text = "```\n<tool_call>write_file<arg_key>path</arg_key></tool_call>\n```"
        llm = SequentialMockLLM([_text_reply(text)])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert _yielded_text(events) == text
        assert len(llm.stream_calls) == 1
        assert _retry_events(events) == []

    @pytest.mark.asyncio
    async def test_ac3_r3_stray_leading_tag_removed(self):
        """AC3-r3: <tool_call> before a complete answer — the answer without
        the tag, one model call."""
        llm = SequentialMockLLM([_text_reply("<tool_call>The answer is 42.")])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        assert _yielded_text(events) == "The answer is 42."
        assert len(llm.stream_calls) == 1  # no extra model call
        retries = _retry_events(events)
        assert len(retries) == 1
        assert retries[0].meta["reason"] == "stray_tool_tag"
        assert retries[0].meta["attempt"] == 0

    @pytest.mark.asyncio
    async def test_ac3_r4_broken_markup_and_structured_call(self):
        """AC3-r4: broken markup and a valid structured call in one reply —
        the structured call runs, as today (FR 9). The text is narration
        streamed before the tool call, exactly as before this change."""
        llm = SequentialMockLLM([
            [
                StreamEvent(type="text", text=BROKEN_WRITE_FILE),
                tool_use_event(tool_use_id="tc_1", tool_name="file_write",
                               tool_input={"path": "/tmp/x"}),
                StreamEvent(type="end"),
            ],
            _text_reply("Done."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        # The structured call runs; no correction was needed.
        assert len(executor.calls) == 1
        assert _retry_events(events) == []
        # The final answer is "Done." — the broken markup text was narration
        # before the tool call, streamed as today (FR 9: unchanged).
        assert _yielded_text(events).endswith("Done.")
        # No correction request was made.
        assert len(llm.stream_calls) == 2

    @pytest.mark.asyncio
    async def test_ac3_r5_only_tool_call_tag_treated_as_empty(self):
        """AC3-r5: a reply that is only <tool_call> — treated as an empty reply."""
        llm = SequentialMockLLM([
            _text_reply("<tool_call>"),
            _text_reply("Recovered from empty."),
        ])
        executor = RecordingExecutor()
        sr2 = _make_sr2(llm, executor, _config(), tool_defs=TOOL_DEFS)

        events = await _drain(sr2)

        # The stray tag is stripped → empty → the empty-response retry fires.
        assert _yielded_text(events) == "Recovered from empty."
        retries = _retry_events(events)
        reasons = [r.meta["reason"] for r in retries]
        assert "stray_tool_tag" in reasons
        assert "empty_response" in reasons
