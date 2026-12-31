"""AC3 — conversation continuity at the endpoint (FR-2, afterlife-54).

Two requests sharing an X-Session-Id see one conversation; different ids
are isolated; an unknown id starts fresh. The fake agent stands in at the
SR2 boundary: it reports the history length of the conversation it was
handed, which is what SR2 alone would own.
"""
from __future__ import annotations

from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from spctr.core import TurnResult
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app

_AUTH = {"Authorization": "Bearer test-token"}


class FakeAgentSession:
    """Fake agent at the SR2 boundary: its reply reports history length."""

    def __init__(self, frame_id: str) -> None:
        self.frame_id = frame_id
        self.received: list[str] = []

    async def handle_user_message(
        self, text: str, images: list[Any] | None = None
    ) -> TurnResult:
        self.received.append(text)
        return TurnResult(text=f"history={len(self.received)}")


class FakeSessionFactory:
    def __init__(self) -> None:
        self.created: dict[str, FakeAgentSession] = {}

    def __call__(self, frame_id: str) -> FakeAgentSession:
        if frame_id not in self.created:
            self.created[frame_id] = FakeAgentSession(frame_id)
        return self.created[frame_id]


def _serve_config() -> ServeConfig:
    return ServeConfig(token="test-token")


@pytest.fixture
async def interface():
    factory = FakeSessionFactory()
    app = create_app(
        _serve_config(), session_factory=factory, runner=RuntimeTurnRunner()
    )
    async with TestClient(TestServer(app)) as client:
        yield factory, client


async def _post_chat(client: TestClient, text: str, session_id: str | None):
    headers = dict(_AUTH)
    if session_id is not None:
        headers["X-Session-Id"] = session_id
    return await client.post(
        "/v1/chat/completions",
        json={"model": "spctr", "messages": [{"role": "user", "content": text}]},
        headers=headers,
    )


async def test_same_session_id_sees_one_growing_conversation(interface):
    factory, client = interface
    first = await _post_chat(client, "hello there", "s1")
    second = await _post_chat(client, "and again", "s1")
    assert (await first.json())["choices"][0]["message"]["content"] == "history=1"
    second_body = await second.json()
    assert second_body["choices"][0]["message"]["content"] == "history=2"
    # One conversation total, routed under the prefixed SR2 frame id.
    assert list(factory.created) == ["openai-s1"]
    assert factory.created["openai-s1"].received == ["hello there", "and again"]


async def test_different_session_ids_are_isolated(interface):
    factory, client = interface
    first = await (await _post_chat(client, "for a", "a")).json()
    second = await (await _post_chat(client, "for b", "b")).json()
    # Neither conversation saw the other's turn: each stays at length 1.
    assert first["choices"][0]["message"]["content"] == "history=1"
    assert second["choices"][0]["message"]["content"] == "history=1"
    assert set(factory.created) == {"openai-a", "openai-b"}
    assert factory.created["openai-a"].received == ["for a"]
    assert factory.created["openai-b"].received == ["for b"]


async def test_unknown_session_id_starts_fresh(interface):
    factory, client = interface
    body = await (await _post_chat(client, "first words", "never-seen")).json()
    assert body["choices"][0]["message"]["content"] == "history=1"
    assert list(factory.created) == ["openai-never-seen"]


async def test_absent_header_uses_one_default_session(interface):
    factory, client = interface
    first = await (await _post_chat(client, "one", None)).json()
    second = await (await _post_chat(client, "two", None)).json()
    assert first["choices"][0]["message"]["content"] == "history=1"
    assert second["choices"][0]["message"]["content"] == "history=2"
    assert list(factory.created) == ["openai-default"]
