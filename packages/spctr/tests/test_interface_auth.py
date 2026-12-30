"""AC1-r3 — wrong or absent bearer tokens are rejected with 401
(dec-1374, afterlife-54)."""
from __future__ import annotations

import pytest
from aiohttp.test_utils import TestClient, TestServer
from spctr.core import TurnResult
from spctr.interface.agent_adapter import RuntimeTurnRunner
from spctr.interface.auth import is_authorized
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app

_URL = "/v1/chat/completions"
_BODY = {"model": "spctr", "messages": [{"role": "user", "content": "hi"}]}


class _EchoSession:
    """Minimal session so an authorized request completes."""

    async def handle_user_message(self, text: str, images=None):
        return TurnResult(text="echo")


def _app(token: str) -> TestServer:
    return TestServer(
        create_app(
            ServeConfig(token=token),
            session_factory=lambda frame_id: _EchoSession(),
            runner=RuntimeTurnRunner(),
        )
    )


def test_is_authorized_rejects_wrong_and_absent_tokens():
    config = ServeConfig(token="s3cret")
    assert is_authorized(config, {"Authorization": "Bearer s3cret"})
    assert not is_authorized(config, {})
    assert not is_authorized(config, {"Authorization": "Bearer wrong"})
    assert not is_authorized(config, {"Authorization": "s3cret"})
    assert not is_authorized(config, {"Authorization": "Bearer s3cret extra"})


def test_unconfigured_token_fails_closed():
    assert not is_authorized(ServeConfig(token=""), {})


def test_token_resolves_env_reference(monkeypatch):
    monkeypatch.setenv("SPCTR_TEST_TOKEN", "env-token")
    assert ServeConfig(token="${SPCTR_TEST_TOKEN}").token == "env-token"
    monkeypatch.delenv("SPCTR_TEST_TOKEN")
    assert ServeConfig(token="${SPCTR_TEST_TOKEN}").token == "${SPCTR_TEST_TOKEN}"


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "wrong s3cret"},
    ],
)
async def test_rejected_tokens_get_401_json(headers):
    async with TestClient(_app("s3cret")) as client:
        response = await client.post(_URL, json=_BODY, headers=headers)
        assert response.status == 401
        body = await response.json()
        assert body["error"]["message"] == "Invalid or missing API key."


async def test_correct_token_passes_auth():
    async with TestClient(_app("s3cret")) as client:
        response = await client.post(
            _URL,
            json=_BODY,
            headers={"Authorization": "Bearer s3cret"},
        )
        assert response.status == 200
