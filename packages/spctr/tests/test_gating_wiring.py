"""Wiring tests: entry points, skill_content_provider pass-through, regression."""

from __future__ import annotations

import importlib.metadata as md
from unittest.mock import patch

import pytest

from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.gating.skill_gate import SkillGateResolver
from spctr.gating.tool_gate import ToolGateProvider
from spctr.skills.core import Skill, SkillRegistry
from sr2.pipeline.dependencies import Dependencies

from tests.test_gating_core import (
    FakeSelectorLLM,
    FakeToolSource,
    make_deps,
    make_skill_gate,
    make_tool_gate,
    selection_payload,
)

_SYSTEM_LAYER_CONFIG = {
    "layers": [
        {
            "name": "system",
            "target": "system",
            "resolvers": [
                {"type": "static", "config": {"text": "You are a helpful AI assistant."}}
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
            "resolvers": [{"type": "input"}],
        },
    ]
}


class _CaptureLLM:
    """Records the compiled requests; stream is the turn entry point."""

    def __init__(self):
        self.requests = []

    async def stream(self, request):
        from sr2.protocols.llm import StreamEvent

        self.requests.append(request)
        yield StreamEvent(type="text", text="fixture reply")
        yield StreamEvent(type="end")

    async def complete(self, request):
        raise AssertionError("journey turns must use the streaming entry point")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


class TestEntryPoints:
    def test_tool_gate_resolves(self):
        eps = [ep for ep in md.entry_points(group="sr2.tool_providers") if ep.name == "tool_gate"]
        assert len(eps) == 1
        assert eps[0].load() is ToolGateProvider

    def test_skill_gate_resolves(self):
        eps = [ep for ep in md.entry_points(group="sr2.resolvers") if ep.name == "skill_gate"]
        assert len(eps) == 1
        assert eps[0].load() is SkillGateResolver


# ---------------------------------------------------------------------------
# skill_content_provider pass-through (mirrors skill_catalog_provider)
# ---------------------------------------------------------------------------


class TestContentProviderWiring:
    def test_session_stores_provider_and_it_reads_the_registry(self):
        from spctr.session import Session
        from spctr.tools.registry import ToolRegistry

        config = SpctrConfig(
            agent=AgentConfig(name="content-wiring"),
            models={"default": ModelConfig(model="fixture", base_url="http://unused")},
            pipeline=_SYSTEM_LAYER_CONFIG,
        )
        registry = SkillRegistry()
        registry.register(Skill(name="alpha", description="Does alpha things", content="BODY"))
        session = Session(
            "content-wiring",
            config,
            _CaptureLLM(),
            ToolRegistry(),
            skill_content_provider=registry.get_content,
        )
        assert session._skill_content_provider == registry.get_content
        assert session._skill_content_provider("alpha") == "BODY"
        session.close()

    def test_session_without_provider_defaults_none(self):
        from spctr.session import Session
        from spctr.tools.registry import ToolRegistry

        config = SpctrConfig(
            agent=AgentConfig(name="content-none"),
            models={"default": ModelConfig(model="fixture", base_url="http://unused")},
            pipeline=_SYSTEM_LAYER_CONFIG,
        )
        session = Session("content-none", config, _CaptureLLM(), ToolRegistry())
        assert session._skill_content_provider is None
        session.close()

    def test_runtime_session_wires_registry_get_content(self):
        from spctr.runtime import Runtime

        config = SpctrConfig(
            agent=AgentConfig(name="content-runtime", tools=[]),
            models={"default": ModelConfig(model="fixture", base_url="http://unused")},
            pipeline=_SYSTEM_LAYER_CONFIG,
        )
        with patch("spctr.live_llm.LiteLLMCallable"):
            runtime = Runtime(config=config)

        session = runtime.new_session("frame-1")
        assert session._skill_content_provider == runtime.skill_registry.get_content

        runtime.skill_registry.register(
            Skill(name="beta", description="Does beta things", content="BETA BODY")
        )
        assert session._skill_content_provider("beta") == "BETA BODY"


# ---------------------------------------------------------------------------
# AC6-r3 — layers without the gates compile exactly as before
# ---------------------------------------------------------------------------


class TestGateFreeRegression:
    async def test_gate_free_pipeline_compiles_unchanged(self):
        """No gate resolvers/providers in config → no gate content, plain tools."""
        from spctr.session import Session
        from spctr.tools.builtins.file_read import FileReadTool
        from spctr.tools.registry import ToolRegistry

        config = SpctrConfig(
            agent=AgentConfig(name="gate-free"),
            models={"default": ModelConfig(model="fixture", base_url="http://unused")},
            pipeline=_SYSTEM_LAYER_CONFIG,
        )
        registry = ToolRegistry()
        registry.register(
            name="file_read",
            description="Read a file",
            input_schema={"type": "object"},
            fn=FileReadTool(),
        )
        llm = _CaptureLLM()
        session = Session("gate-free", config, llm, registry)
        try:
            events = [event async for event in session.stream_message("compile me")]
            assert events
            request = llm.requests[-1]
            assert [block.text for block in request.system or []] == [
                "You are a helpful AI assistant."
            ]
            assert [tool.name for tool in request.tools or []] == ["file_read"]
        finally:
            session.close()

    def test_dependencies_default_is_none(self):
        assert Dependencies().skill_content_provider is None

    def test_gates_build_against_a_tool_source(self):
        gate = make_tool_gate(
            make_deps(
                {"default": FakeSelectorLLM(selection_payload())},
                session_id="wiring-2",
                tool_source=FakeToolSource(),
            )
        )
        assert gate.name == "tool_gate"
        resolver = make_skill_gate(
            make_deps(
                {"default": FakeSelectorLLM(selection_payload())},
                session_id="wiring-3",
            )
        )
        assert resolver.name == "skill_gate"
