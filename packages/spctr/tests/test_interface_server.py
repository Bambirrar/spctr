"""AC1 — a plain OpenAI-shaped request gets the agent's final message back
(FR-1, afterlife-54): response shape, markup stripped, 400 on bad bodies
with the server keeps serving."""
from __future__ import annotations

from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from spctr.core import TurnResult
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app

_AUTH = {"Authorization": "Bearer test-token"}
_URL = "/v1/chat/completions"

# Marker that must never reach a client, whatever the agent raised.
_TURN_FAILURE_MARKER = "secret-agent-internal-detail"


class ScriptedAgentSession:
    """Fake agent at the SR2 boundary replaying scripted final messages."""

    def __init__(self, frame_id: str, replies: list[str]) -> None:
        self.frame_id = frame_id
        self._replies = list(replies)
        self.received: list[str] = []

    async def handle_user_message(
        self, text: str, images: list[Any] | None = None
    ) -> TurnResult:
        self.received.append(text)
        index = min(len(self.received) - 1, len(self._replies) - 1)
        return TurnResult(text=self._replies[index])


class ExplodingAgentSession:
    async def handle_user_message(
        self, text: str, images: list[Any] | None = None
    ) -> TurnResult:
        raise RuntimeError(_TURN_FAILURE_MARKER)


def _app(replies: list[str] | None = None, failing: bool = False):
    config = ServeConfig(token="test-token")

    if failing:
        factory = lambda frame_id: ExplodingAgentSession()
    else:
        session = ScriptedAgentSession("openai-default", replies or [])
        factory = lambda frame_id: session
    return create_app(
        config, session_factory=factory, runner=RuntimeTurnRunner()
    )


@pytest.fixture
async def client():
    async with TestClient(
        TestServer(_app(["All good [[happy:0.8]] done [[smug:0.5]]."]))
    ) as client:
        yield client


def _chat_body(text: str = "hi", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "spctr",
        "messages": [{"role": "user", "content": text}],
    }
    body.update(extra)
    return body


async def test_completion_carries_final_message_markup_stripped(client):
    response = await client.post(
        _URL, json=_chat_body("how did the build go?"), headers=_AUTH
    )
    assert response.status == 200
    body = await response.json()
    content = body["choices"][0]["message"]["content"]
    assert content == "All good  done ."
    assert "[[" not in content
    # Markup is not lost, only lifted: the companion server's side-channel.
    assert body["emotion_tags"] == [["happy", "0.8"], ["smug", "0.5"]]
    assert body["object"] == "chat.completions"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["finish_reason"] == "stop"


async def test_body_without_messages_is_rejected_and_server_keeps_serving(client):
    response = await client.post(_URL, json={"model": "spctr"}, headers=_AUTH)
    assert response.status == 400
    error = (await response.json())["error"]
    assert error["message"] == "Request body must include a 'messages' array."

    # The server keeps serving: a valid request right after still completes.
    ok = await client.post(
        _URL, json=_chat_body("still there?"), headers=_AUTH
    )
    assert ok.status == 200
    assert (
        (await ok.json())["choices"][0]["message"]["content"]
        == "All good  done ."
    )


@pytest.mark.parametrize(
    "payload",
    [
        None,  # empty body
        b"{not json",  # unparseable
        b'["messages", []]',  # JSON but not an object
        b'{"messages": "nope"}',  # messages not a list
        b'{"messages": []}',  # no user message at all
        b'{"messages": [{"role": "assistant", "content": "hi"}]}',  # no user turn
        b'{"messages": [{"role": "user", "content": ""}]}',  # empty user text
        b'{"messages": [{"role": "user", "content": "   "}]}',  # blank user text
        b'{"messages": [{"role": "user", "content": ""}], "stream": true}',
    ],
)
async def test_malformed_requests_get_json_400(client, payload):
    if payload is None:
        response = await client.post(_URL, data=b"", headers=_AUTH)
    else:
        response = await client.post(_URL, data=payload, headers=_AUTH)
    assert response.status == 400
    body = await response.json()
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]


async def test_stream_true_is_rejected_with_configured_message(client):
    response = await client.post(
        _URL,
        json=_chat_body("hi", stream=True),
        headers=_AUTH,
    )
    assert response.status == 400
    assert (
        (await response.json())["error"]["message"]
        == "Streaming is not supported by this endpoint yet."
    )


async def test_failed_turn_is_500_without_disclosing_the_error(client):
    async with TestClient(TestServer(_app(failing=True))) as client:
        response = await client.post(
            _URL, json=_chat_body("break"), headers=_AUTH
        )
        assert response.status == 500
        raw = await response.text()
        error = (await response.json())["error"]
        assert error["message"] == "The agent failed to complete this turn."
        assert _TURN_FAILURE_MARKER not in raw


async def test_request_model_name_is_echoed_when_present(client):
    body = await (
        await client.post(
            _URL, json=_chat_body("hi", model="companion"), headers=_AUTH
        )
    ).json()
    assert body["model"] == "companion"
