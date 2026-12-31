"""The OpenAI-compatible chat-completions endpoint (afterlife-54, FR-1).

``POST /v1/chat/completions``: agent-as-model. One request drives one full
spctr agent turn (tool use included); the response body carries the agent's
final message in OpenAI response shape. Companion markup is stripped before
the response leaves (dec-1378); the ``X-Session-Id`` header selects the
conversation (FR-2); auth is a static bearer token (dec-1374).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import aclosing
from typing import Any

from aiohttp import web

from spctr.events import AgentTextDelta
from spctr.interface.agent_adapter import TurnRunner
from spctr.interface.auth import is_authorized
from spctr.interface.config import ServeConfig
from spctr.interface.markup import StreamingMarkupStripper, extract_companion_markup
from spctr.interface.sessions import SessionFactory, SessionMap

logger = logging.getLogger("spctr.interface.server")

# OpenAI chat-completions protocol vocabulary — response shape, not prose.
_OBJECT_CHAT_COMPLETIONS = "chat.completions"
_OBJECT_CHUNK = "chat.completion.chunk"
_ROLE_ASSISTANT = "assistant"
_FINISH_STOP = "stop"
_ERROR_REQUEST = "invalid_request_error"
_ERROR_AUTH = "authentication_error"
_ERROR_SERVER = "server_error"

_CONTENT_TYPE_SSE = "text/event-stream"
_SSE_DONE: bytes = b"data: [DONE]\n\n"

_SESSION_HEADER = "X-Session-Id"

# Typed application keys (aiohttp AppKey) for the endpoint's collaborators.
_CONFIG_KEY: web.AppKey[ServeConfig] = web.AppKey("config", ServeConfig)
_SESSIONS_KEY: web.AppKey[SessionMap] = web.AppKey("sessions", SessionMap)
_RUNNER_KEY: web.AppKey[TurnRunner] = web.AppKey("runner", TurnRunner)


def create_app(
    config: ServeConfig,
    session_factory: SessionFactory,
    runner: TurnRunner,
) -> web.Application:
    """Build the endpoint application.

    Args:
        config: The ServeConfig in force (messages, token, session keys).
        session_factory: Creates a session per SR2 frame id — the real one
            through the shared Runtime; tests stand a fake in.
        runner: Drives one agent turn on a session.
    """
    app = web.Application()
    app[_CONFIG_KEY] = config
    app[_SESSIONS_KEY] = SessionMap(session_factory)
    app[_RUNNER_KEY] = runner
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    return app


def _error_body(message: str, error_type: str) -> dict[str, Any]:
    return {"error": {"message": message, "type": error_type}}


def _extract_user_text(messages: Any) -> str | None:
    """The last user message's text (string content, or its text parts)."""
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
    return None


async def handle_chat_completions(request: web.Request) -> web.Response:
    config: ServeConfig = request.app[_CONFIG_KEY]
    if not is_authorized(config, request.headers):
        return web.json_response(
            _error_body(config.unauthorized_error, _ERROR_AUTH),
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        body = await request.json()
    except Exception:
        return web.json_response(
            _error_body(config.invalid_json_error, _ERROR_REQUEST), status=400
        )
    if not isinstance(body, dict) or "messages" not in body:
        return web.json_response(
            _error_body(config.missing_messages_error, _ERROR_REQUEST),
            status=400,
        )
    user_text = _extract_user_text(body["messages"])
    if not user_text or not user_text.strip():
        return web.json_response(
            _error_body(config.no_user_message_error, _ERROR_REQUEST),
            status=400,
        )

    session_key = request.headers.get(_SESSION_HEADER) or config.default_session_id
    frame_id = f"{config.frame_prefix}-{session_key}"
    model = body.get("model") or config.model_name
    sessions: SessionMap = request.app[_SESSIONS_KEY]
    runner: TurnRunner = request.app[_RUNNER_KEY]
    if body.get("stream"):
        return await _streamed_completion(
            request,
            config,
            runner,
            sessions.get_or_create(frame_id),
            user_text,
            model,
        )
    try:
        final_text = await runner.run_turn(
            sessions.get_or_create(frame_id), user_text
        )
    except Exception:
        # No exception detail leaves the server: the response carries only
        # the configured message; the traceback goes to the server log.
        logger.exception("agent turn failed for session %r", session_key)
        return web.json_response(
            _error_body(config.turn_error, _ERROR_SERVER), status=500
        )

    clean_text, tags = extract_companion_markup(final_text)
    return web.json_response(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": _OBJECT_CHAT_COMPLETIONS,
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": _ROLE_ASSISTANT, "content": clean_text},
                    "finish_reason": _FINISH_STOP,
                }
            ],
            # Side-channel (dec-1384): markup lifted out of the text, for
            # the companion server's emotion frames.
            "emotion_tags": [list(tag) for tag in tags],
        }
    )


def _sse(payload: dict[str, Any]) -> bytes:
    """One SSE data frame."""
    return f"data: {json.dumps(payload)}\n\n".encode()


async def _streamed_completion(
    request: web.Request,
    config: ServeConfig,
    runner: TurnRunner,
    session: Any,
    user_text: str,
    model: str,
) -> web.StreamResponse:
    """The same path with ``"stream": true`` — SSE (afterlife-55, AC2).

    Emits OpenAI chat-completion chunk objects as the turn produces text
    and terminates with ``data: [DONE]``. Companion markup is stripped on
    the way out, even when a tag straddles delta boundaries.

    A client disconnect cancels this handler task (the serve runner sets
    ``handler_cancellation``), which closes the turn generator inside the
    ``aclosing`` block: the run is cancelled server-side, not orphaned.
    """
    response = web.StreamResponse(status=200)
    response.content_type = _CONTENT_TYPE_SSE
    await response.prepare(request)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    stripper = StreamingMarkupStripper()

    def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
        return _sse(
            {
                "id": completion_id,
                "object": _OBJECT_CHUNK,
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
        )

    try:
        # OpenAI shape: the first chunk names the role.
        await response.write(_chunk({"role": _ROLE_ASSISTANT, "content": ""}))
        async with aclosing(runner.stream_turn(session, user_text)) as events:
            async for event in events:
                if isinstance(event, AgentTextDelta):
                    text = stripper.feed(event.text)
                    if text:
                        await response.write(_chunk({"content": text}))
        tail = stripper.flush()
        if tail:
            await response.write(_chunk({"content": tail}))
        await response.write(_chunk({}, _FINISH_STOP))
        await response.write(_SSE_DONE)
        await response.write_eof()
    except asyncio.CancelledError:
        # Client disconnect: nothing is written back; the aclosing block
        # has closed the turn generator, cancelling the run server-side.
        raise
    except ConnectionError:
        # The peer went away mid-stream and a write failed — nothing to
        # send; the turn generator is closed as above.
        logger.info("client disconnected mid-stream")
    except Exception:
        # No exception detail leaves the server: the stream carries only
        # the configured message; the traceback goes to the server log.
        logger.exception("agent turn failed during streaming")
        await response.write(
            _sse({"error": {"message": config.turn_error, "type": _ERROR_SERVER}})
        )
        await response.write(_SSE_DONE)
        await response.write_eof()
    return response
