"""The run-context provider carries the active model profile name.

Spec: bead spctr-132 (model-conditional instruction layers). Layers condition
injection on the running model via ``condition: "model=..."`` / ``"model!=..."``,
so the provider dict must include ``model`` — the config's active model
profile name (e.g. ``default``, ``glm-5.3``) — on every run.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.core import RunContext, RunMode


def _minimal_pipeline_dict() -> dict:
    return {
        "layers": [
            {
                "name": "system",
                "target": "system",
                "resolvers": [{"type": "static", "config": {"text": "You are helpful."}}],
            },
            {
                "name": "conversation",
                "target": "messages",
                "resolvers": [{"type": "session"}, {"type": "input"}],
            },
        ],
    }


def _make_config(active_model: str) -> SpctrConfig:
    return SpctrConfig(
        agent=AgentConfig(name="test"),
        active_model=active_model,
        models={
            "default": ModelConfig(model="test-model", base_url="http://test:8000"),
            "glm-5.3": ModelConfig(model="GLM-5.3-Flash", base_url="http://test:8000"),
        },
        pipeline=_minimal_pipeline_dict(),
    )


def _provider_for(active_model: str):
    from spctr.agent import Agent

    with patch("spctr.session.SR2") as MockSR2:
        MockSR2.return_value = MagicMock()
        agent = Agent(config=_make_config(active_model))
        return agent, MockSR2.call_args.kwargs["run_context_provider"]


class TestProviderModelKey:
    def test_provider_includes_active_model_name(self) -> None:
        agent, provider = _provider_for("glm-5.3")
        agent.set_run_context(
            RunContext(interface="discord", mode=RunMode.INTERACTIVE, source=None)
        )
        out = provider()
        assert out is not None
        assert out["model"] == "glm-5.3"

    def test_provider_defaults_to_default_profile(self) -> None:
        agent, provider = _provider_for("default")
        agent.set_run_context(
            RunContext(interface="discord", mode=RunMode.INTERACTIVE, source=None)
        )
        assert provider()["model"] == "default"
