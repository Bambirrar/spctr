from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import patch

import pytest

from sr2.integrations.litellm import LiteLLMCallable
from sr2.models import TextBlock, TokenUsage, ToolUseBlock
from sr2.pipeline.provenance import InMemoryProvenanceStore
from sr2.pipeline.token_counting import CharacterTokenCounter
from sr2.protocols.llm import CompletionResponse, StreamEvent

from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.session import Session
from spctr.tools.builtins.image_read import ImageReadTool
from spctr.tools.registry import ToolRegistry

PNG = b"spctr-65-image"
ENCODED = base64.b64encode(PNG).decode("ascii")


class FakeLLM:
    """Script a tool call once, then answer; retain every compiled request."""

    def __init__(self, paths: list[str]):
        self.model = "test"
        self.paths = paths
        self.requests = []
        self.calls = 0

    async def stream(self, request):
        self.requests.append(request)
        self.calls += 1
        if self.calls == 1:
            yield StreamEvent(
                type="tool_use",
                tool_use_id="read-1",
                tool_name="image_read",
                tool_input={"paths": self.paths},
            )
        else:
            yield StreamEvent(type="text", text="done")
        yield StreamEvent(type="end")

    async def complete(self, request):
        raise AssertionError("stream API expected")


def config(tmp_path: Path, vision: bool = True):
    return SpctrConfig(
        agent=AgentConfig(name="vision-test", default_skills=False),
        models={
            "default": ModelConfig(
                model="test", base_url="http://test", vision=vision
            )
        },
        pipeline={
            "layers": [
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
                    "transformers": [
                        {
                            "type": "image_injection",
                            "config": {
                                "max_bytes": 1000,
                                "max_count": 4,
                                "workspace_root": str(tmp_path),
                            },
                        }
                    ],
                },
            ]
        },
    )


def make_session(tmp_path: Path, llm: FakeLLM, store, vision: bool = True):
    registry = ToolRegistry()
    registry.register(
        "image_read",
        "read",
        {"type": "object"},
        ImageReadTool(workspace_root=str(tmp_path)).__call__,
    )
    return Session(
        frame_id="image-test",
        config=config(tmp_path, vision),
        llm=llm,
        registry=registry,
        provenance_store=store,
    )


def image_parts(request):
    return [
        part
        for message in LiteLLMCallable(model="test")._build_messages(request)
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]


@pytest.mark.asyncio
async def test_ac1_image_reaches_next_request_as_image_url(tmp_path: Path):
    image = tmp_path / "one.png"
    image.write_bytes(PNG)
    llm = FakeLLM([str(image)])
    session = make_session(
        tmp_path, llm, InMemoryProvenanceStore()
    )
    async for event in session.stream_message("look"):
        assert not isinstance(event, Exception)

    assert len(llm.requests) == 2
    parts = image_parts(llm.requests[1])
    assert parts == [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{ENCODED}"},
        }
    ]
    assert all(
        ENCODED not in getattr(block, "text", "")
        for message in llm.requests[1].messages
        for block in message.content
    )


@pytest.mark.asyncio
async def test_ac1_rejects_text_and_paths_outside_workspace(tmp_path: Path):
    text = tmp_path / "notes.txt"
    text.write_text("plain text")
    outside = tmp_path.parent / f"{tmp_path.name}-outside.png"
    outside.write_bytes(PNG)
    for path, error in ((text, "Not an image"), (outside, "outside")):
        tool = ImageReadTool(workspace_root=str(tmp_path))
        with pytest.raises(ValueError, match=error):
            await tool([str(path)])


@pytest.mark.asyncio
@pytest.mark.parametrize("paths,error", [(["x.txt"], "Not an image"), (["a.png", "b.png"], "count cap")])
async def test_ac3_tool_error_names_reason_and_cap(tmp_path: Path, paths, error):
    (tmp_path / "x.txt").write_text("text")
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(PNG)
    llm = FakeLLM(paths)
    session = make_session(tmp_path, llm, InMemoryProvenanceStore())
    registry_tool = ImageReadTool(max_count=1, workspace_root=str(tmp_path))
    session._registry.register(
        "image_read", "read", {"type": "object"}, registry_tool.__call__
    )

    events = [event async for event in session.stream_message("look")]
    result = next(event for event in events if event.type == "tool_result")
    assert result.is_error is True
    assert error in result.content
    assert len(llm.requests) == 2  # the turn continued to the final answer


@pytest.mark.asyncio
async def test_ac3_rejects_large_file_with_byte_cap(tmp_path: Path):
    image = tmp_path / "large.png"
    image.write_bytes(PNG)
    llm = FakeLLM([str(image)])
    session = make_session(tmp_path, llm, InMemoryProvenanceStore())
    tool = ImageReadTool(max_bytes=4, workspace_root=str(tmp_path))
    session._registry.register("image_read", "read", {"type": "object"}, tool.__call__)

    events = [event async for event in session.stream_message("look")]
    result = next(event for event in events if event.type == "tool_result")
    assert result.is_error is True
    assert "byte cap: 4" in result.content
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_ac4_image_replays_in_later_turn_and_after_rebuild(tmp_path: Path):
    image = tmp_path / "one.png"
    image.write_bytes(PNG)
    store = InMemoryProvenanceStore()
    llm = FakeLLM([str(image)])
    session = make_session(tmp_path, llm, store)
    async for _ in session.stream_message("look"):
        pass
    async for _ in session.stream_message("follow up"):
        pass
    assert image_parts(llm.requests[2]) == image_parts(llm.requests[1])

    # Rebuild SR2 from the durable archive, as a later session/resume does.
    rebuilt_llm = FakeLLM([])
    rebuilt = make_session(tmp_path, rebuilt_llm, store)
    async for _ in rebuilt.stream_message("after rebuild"):
        pass
    assert image_parts(rebuilt_llm.requests[0]) == image_parts(llm.requests[1])


@pytest.mark.asyncio
async def test_runtime_wires_image_read_for_real_session(tmp_path: Path, monkeypatch):
    from spctr.runtime import Runtime

    image = tmp_path / "one.png"
    image.write_bytes(PNG)
    monkeypatch.setenv("SR2_WORKSPACE", str(tmp_path))
    cfg = SpctrConfig(
        agent=AgentConfig(name="vision-test", default_skills=False),
        models={"default": ModelConfig(model="test", base_url="http://test", vision=True)},
        pipeline={"layers": config(tmp_path).pipeline.layers[1:]},
        provenance_store_path="",
        memory_store_dsn="",
    )
    llm = FakeLLM([str(image)])
    with patch("spctr.live_llm.LiteLLMCallable", return_value=llm):
        runtime = Runtime(config=cfg)
        session = runtime.new_session(frame_id="runtime-image")

    events = [event async for event in session.stream_message("look")]

    assert not any(isinstance(event, Exception) for event in events)
    assert image_parts(llm.requests[1]) == [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{ENCODED}"},
        }
    ]
