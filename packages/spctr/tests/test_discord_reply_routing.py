"""spctr-37 (FR 8, AC 7) — a Discord streaming reply answers its OWN topic.

Regression for the 2026-12-14 incident: while generating images for one
conversation, Brokkr "replied into the wrong Discord topic/channel".

Diagnosis (recorded on spctr-31): every send and edit in the streaming
reply path threads the request's own resolved channel id — the delivery
primitives never misroute (pinned below). The wrong-topic leak is the
RUN CONTEXT the reply is generated under. ``_stamp_area`` writes the
area into ONE agent-wide slot on the shared Agent, and
``_channel_session`` mounts a channel's fresh Session from whatever that
slot holds at mount time — outside the turn lock. Two deterministic
windows put another channel's topic into a streaming reply:

1. Concurrent first turns (the incident window had turns in two
   channels at once): each handler stamps its own channel at entry,
   then the turn tasks mount in schedule order — the first-dispatched
   turn mounts its Session under the LAST-stamped channel's area.
2. An entry that never stamps: the native slash path stamps only when
   the interaction's channel object resolves; with only a channel id
   (the interactions gateway) the turn mounts under whatever the slot
   last held — another conversation's topic.

The reply is then composed under the other conversation's topic — the
streaming reply lands in the wrong topic — while every send and edit
still addresses the request's own channel.

spc-159 exoneration: the named-channel resolver is consulted only by the
ReminderTool, for reminder destinations (FR10). Nothing in the reply
path reads it; it plays no part in this incident.

The tests drive the real ``DiscordInterface`` -> ``Agent`` -> ``Session``
-> SR2 path (same harness shape as
``tests/test_discord_concurrent_channel_sessions.py``) with a scripted
model. A ``static_text`` system resolver with an ``{area}`` placeholder
renders the run context in force at pipeline compile time into the
request, and the model echoes it back — so the topic a reply was
actually generated under is visible in both the recorded request and
the delivered reply.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sr2.protocols.llm import StreamEvent
from spctr.agent import Agent
from spctr.config import AgentConfig, ModelConfig, SpctrConfig
from spctr.core import RunContext, RunMode
from spctr.interfaces.discord.config import DiscordConfig
from spctr.interfaces.discord.interface import DiscordInterface

CHANNEL_A = 1001
CHANNEL_B = 2002
AREA_A = "alpha-area"
AREA_B = "bravo-area"
AREA_BLOCK = re.compile(r"AREA=([a-z-]*)")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class AreaEchoLLM:
    """Scripted model that replies ``re:<input> [<area its request used>]``.

    The area is read from the request's compiled system block — the
    run context actually in force when the reply was generated. Each
    input's requests are recorded so a test can pin the compiled area
    independently of the delivered text.
    """

    model = "test-model"

    def __init__(self) -> None:
        self.requests: dict[str, list[Any]] = {}

    async def complete(self, request):
        raise NotImplementedError

    async def stream(self, request):
        current = request.messages[-1].content[0].text
        self.requests.setdefault(current, []).append(request)
        yield StreamEvent(type="text", text=f"re:{current} [{self._area(request)}]")
        yield StreamEvent(type="end")

    @staticmethod
    def _area(request) -> str:
        """The one AREA= system block the request was compiled under."""
        rendered = [
            block.text
            for block in (request.system or [])
            if isinstance(getattr(block, "text", None), str)
            and block.text.startswith("AREA=")
        ]
        assert len(rendered) == 1, f"expected one AREA= block, got {rendered!r}"
        match = AREA_BLOCK.fullmatch(rendered[0])
        assert match is not None, f"AREA= block must render one area: {rendered[0]!r}"
        return match.group(1)


class FakeAdapter:
    """Discord adapter stand-in recording every send/edit per channel."""

    bot_id = 11111
    bot_mentions = ["<@11111>"]

    def __init__(self) -> None:
        # channel_id -> message_id -> text currently displayed.
        self.posted: dict[int, dict[int, str]] = {}
        # Every send/edit in call order: (is_edit, channel_id, msg_id, text).
        self.events: list[tuple[bool, int, int, str]] = []
        # Slash replies: (interaction channel_id, text).
        self.interactions: list[tuple[int, str]] = []
        self._next_id = 500

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def set_message_handler(self, handler) -> None:
        self.handler = handler

    def set_slash_handler(self, handler) -> None:
        self.slash_handler = handler

    def access_allowed(self, event) -> bool:
        return True

    async def interaction_send(self, interaction, text: str) -> None:
        channel_id = getattr(interaction, "channel_id", None)
        self.interactions.append((channel_id, text))

    def is_thread_channel(self, channel_obj) -> bool:
        return False

    def area_channel(self, channel_obj):
        # Mirrors the real adapter for a plain text channel: (id, name).
        return getattr(channel_obj, "id", None), getattr(channel_obj, "name", None)

    def channel_typing(self, channel_id: int):
        class _Typing:
            async def __aenter__(self):
                return None

            async def __aexit__(self, *exc) -> bool:
                return False

        return _Typing()

    async def send_message(self, channel_id: int, text: str):
        self._next_id += 1
        self.posted.setdefault(channel_id, {})[self._next_id] = text
        self.events.append((False, channel_id, self._next_id, text))
        return MagicMock(id=self._next_id)

    async def edit_message(self, channel_id: int, message_id: int, text: str) -> None:
        self.posted.setdefault(channel_id, {})[message_id] = text
        self.events.append((True, channel_id, message_id, text))

    async def send_embed(self, *args, **kwargs) -> None:
        return None

    def shown(self, channel_id: int) -> list[str]:
        """What is currently displayed in a channel, oldest message first."""
        return [
            self.posted[channel_id][k] for k in sorted(self.posted.get(channel_id, {}))
        ]

    def edit_channels_for(self, channel_id: int) -> list[int]:
        """The channel id addressed by every EDIT of a message born (sent)
        in ``channel_id`` — what each edit claimed as destination."""
        born: dict[int, int] = {}
        out: list[int] = []
        for is_edit, ch, msg_id, _text in self.events:
            if not is_edit:
                born.setdefault(msg_id, ch)
            elif born.get(msg_id) == channel_id:
                out.append(ch)
        return out


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _config() -> SpctrConfig:
    """Agent config whose system resolver stamps the run context's area.

    ``static_text`` interpolates ``{area}`` from the run-context provider
    at compile time — the exact consumer seam that decides which topic
    context a reply is generated under. The expected areas are pinned in
    the tests, independent of the implementation.
    """
    return SpctrConfig(
        agent=AgentConfig(name="edi"),
        models={
            "default": ModelConfig(model="test-model", base_url="http://test:8000")
        },
        pipeline={
            "layers": [
                {
                    "name": "system",
                    "target": "system",
                    "resolvers": [
                        {"type": "static_text", "config": {"text": "AREA={area}"}}
                    ],
                },
                {
                    "name": "conversation",
                    "target": "messages",
                    "resolvers": [{"type": "session"}, {"type": "input"}],
                },
            ]
        },
        provenance_store_path="",
        memory_store_dsn="",
    )


def _agent(llm: AreaEchoLLM) -> Agent:
    with patch("spctr.live_llm.LiteLLMCallable", return_value=llm):
        return Agent(config=_config(), session_id="edi-default")


async def _started(llm: AreaEchoLLM) -> tuple[DiscordInterface, FakeAdapter]:
    adapter = FakeAdapter()
    iface = DiscordInterface(
        config=DiscordConfig(
            channel_areas={str(CHANNEL_A): AREA_A, str(CHANNEL_B): AREA_B},
        )
    )
    agent = _agent(llm)
    with patch(
        "spctr.interfaces.discord.interface.DiscordBotAdapter",
        return_value=adapter,
    ):
        await iface.start(agent)
    return iface, adapter


def _message(content: str, channel_id: int, name: str) -> MagicMock:
    message = MagicMock()
    message.content = content
    message.id = hash(content) & 0xFFFF
    channel = MagicMock()
    channel.id = channel_id
    channel.name = name
    message.channel = channel
    message.author = MagicMock(id=99999)
    return message


async def _send(
    iface: DiscordInterface, content: str, channel_id: int, name: str
) -> None:
    await asyncio.wait_for(
        iface._process_message(_message(content, channel_id, name)), timeout=10
    )


async def _send_together(
    iface: DiscordInterface, *msgs: tuple[str, int, str]
) -> None:
    """Deliver messages as concurrent tasks, as discord.py dispatches them."""
    await asyncio.wait_for(
        asyncio.gather(
            *(
                iface._process_message(_message(content, channel_id, name))
                for content, channel_id, name in msgs
            )
        ),
        timeout=10,
    )


def _request_area(llm: AreaEchoLLM, text: str) -> str:
    """The single area the turn for ``text`` was compiled under.

    Pinned to the exact rendered value: the system block must read
    ``AREA=<area>`` — neither the raw ``AREA={area}`` template, an empty
    area, nor another channel's area.
    """
    turns = llm.requests[text]
    assert len(turns) == 1, f"expected one model call for {text!r}, got {len(turns)}"
    request = turns[0]
    rendered = [
        block.text
        for block in (request.system or [])
        if isinstance(getattr(block, "text", None), str)
        and block.text.startswith("AREA=")
    ]
    assert len(rendered) == 1, (
        f"expected exactly one AREA= block in {text!r}'s request, got {rendered!r}"
    )
    match = AREA_BLOCK.fullmatch(rendered[0])
    assert match is not None, f"{text!r} compiled under {rendered[0]!r}"
    return match.group(1)


def _channel(channel_id: int, name: str | None) -> MagicMock:
    channel = MagicMock()
    channel.id = channel_id
    # A name of None models a channel whose name cannot be derived into
    # an area (the "" case of the mapping contract).
    channel.name = name
    return channel


# ---------------------------------------------------------------------------
# AC7-r1 — the reproduction, inverted: each streaming reply is generated
# under its own channel's topic, whatever other channels do meanwhile,
# and every send/edit of a turn lands in its own channel.
# ---------------------------------------------------------------------------


class TestStreamingReplyAnswersOwnTopic:
    async def test_concurrent_first_turns_answer_their_own_topic(self) -> None:
        """THE reproduction: turns in two channels at once (the incident shape).

        Both channels' first-ever turns are dispatched concurrently, as
        discord.py dispatches them. Each handler stamps its own area at
        entry, but the Session mount reads the one agent-wide slot at
        task-start time — so the first-dispatched turn mounts under the
        LAST-stamped channel's area and its streaming reply is composed
        under the other conversation's topic. Post-fix, the turn carries
        its own derived context to its mount.
        """
        llm = AreaEchoLLM()
        iface, adapter = await _started(llm)

        await _send_together(
            iface,
            ("alpha-1", CHANNEL_A, "alpha"),
            ("bravo-1", CHANNEL_B, "bravo"),
        )

        # THE defect clause: each request compiled under its own area.
        assert _request_area(llm, "alpha-1") == AREA_A
        assert _request_area(llm, "bravo-1") == AREA_B
        # And the delivered streaming replies answer their own topic.
        assert adapter.shown(CHANNEL_A) == [f"re:alpha-1 [{AREA_A}]"]
        assert adapter.shown(CHANNEL_B) == [f"re:bravo-1 [{AREA_B}]"]

        # Delivery threading was never the defect; pin it so a "fix" that
        # moves sends instead of context is caught.
        assert set(adapter.edit_channels_for(CHANNEL_A)) == {CHANNEL_A}
        assert set(adapter.edit_channels_for(CHANNEL_B)) == {CHANNEL_B}

    async def test_unstamped_slash_entry_answers_its_own_topic(self) -> None:
        """THE reproduction: a first turn via the interactions gateway.

        The native slash path stamps the agent-wide slot only when the
        interaction's channel object resolves. With only a channel id —
        the gateway case — nothing stamps, and the turn's fresh Session
        mounts under whatever channel stamped the slot last: its
        streaming reply is composed under that other conversation's
        topic. Post-fix, the turn derives its own context from the id.
        """
        llm = AreaEchoLLM()
        iface, adapter = await _started(llm)

        await _send(iface, "alpha-1", CHANNEL_A, "alpha")
        assert _request_area(llm, "alpha-1") == AREA_A

        interaction = MagicMock()
        interaction.channel = None  # the gateway could not resolve it
        interaction.channel_id = CHANNEL_B
        await asyncio.wait_for(
            iface._handle_slash("ask", "bravo-1", interaction), timeout=10
        )

        # THE defect clause: B's request compiled under B's own area —
        # at base it carries alpha-area, the wrong-topic reply.
        assert _request_area(llm, "bravo-1") == AREA_B
        # The streamed reply lands in B's own channel: the interaction
        # ack, then the thinking placeholder edited into the final text.
        assert (CHANNEL_B, "💭 bravo-1") in adapter.interactions
        assert adapter.shown(CHANNEL_B) == [f"re:bravo-1 [{AREA_B}]"]
        # A's turn keeps its own topic across the whole window.
        assert _request_area(llm, "alpha-1") == AREA_A
        assert adapter.shown(CHANNEL_A) == [f"re:alpha-1 [{AREA_A}]"]

    async def test_sequential_turns_keep_answering_their_own_topic(self) -> None:
        """No cross-turn topic bleed over an interleaved sequence."""
        llm = AreaEchoLLM()
        iface, adapter = await _started(llm)

        for content, channel, name in (
            ("alpha-1", CHANNEL_A, "alpha"),
            ("bravo-1", CHANNEL_B, "bravo"),
            ("alpha-2", CHANNEL_A, "alpha"),
            ("bravo-2", CHANNEL_B, "bravo"),
        ):
            await _send(iface, content, channel, name)

        assert _request_area(llm, "alpha-2") == AREA_A
        assert _request_area(llm, "bravo-2") == AREA_B
        assert adapter.shown(CHANNEL_A)[-1] == f"re:alpha-2 [{AREA_A}]"
        assert adapter.shown(CHANNEL_B)[-1] == f"re:bravo-2 [{AREA_B}]"

    async def test_streaming_edits_under_concurrent_turns_stay_in_own_channel(
        self,
    ) -> None:
        """Delivery threading: every edit of a turn addresses its own channel.

        With streaming edits enabled (the production default), two
        channels' second turns run concurrently; the shared
        ``_pending_stream_edit`` future is superseded across channels,
        and every edit must still address the message's own channel.
        """
        llm = AreaEchoLLM()
        iface, adapter = await _started(llm)

        await _send(iface, "alpha-1", CHANNEL_A, "alpha")
        await _send(iface, "bravo-1", CHANNEL_B, "bravo")
        await _send_together(
            iface,
            ("alpha-2", CHANNEL_A, "alpha"),
            ("bravo-2", CHANNEL_B, "bravo"),
        )

        assert set(adapter.edit_channels_for(CHANNEL_A)) == {CHANNEL_A}
        assert set(adapter.edit_channels_for(CHANNEL_B)) == {CHANNEL_B}
        assert adapter.shown(CHANNEL_A)[-1] == f"re:alpha-2 [{AREA_A}]"
        assert adapter.shown(CHANNEL_B)[-1] == f"re:bravo-2 [{AREA_B}]"
        assert _request_area(llm, "alpha-2") == AREA_A
        assert _request_area(llm, "bravo-2") == AREA_B


# ---------------------------------------------------------------------------
# The per-request derivation the fix seats the turn's context from.
# ---------------------------------------------------------------------------


class TestPerRequestRunContext:
    async def test_mapped_channel_derives_its_own_area(self) -> None:
        llm = AreaEchoLLM()
        iface, _ = await _started(llm)

        ctx = iface._run_context_for_channel(_channel(CHANNEL_A, "alpha"))
        assert ctx is not None
        assert ctx.area == AREA_A
        assert ctx.interface == "discord"
        assert ctx.mode == RunMode.INTERACTIVE

    async def test_unmapped_channel_is_explicit_no_area_not_the_stale_slot(self) -> None:
        """An unmapped channel gets "" — never the agent-wide slot's area.

        ``None`` would let area consumers fall through to the process
        default (the silent-substitution bug the area feature exists to
        remove), and the slot's value would be another channel's topic:
        both wrong. The derivation must answer this channel alone.
        """
        llm = AreaEchoLLM()
        iface, _ = await _started(llm)
        iface._agent.set_run_context(
            RunContext(
                interface="discord", mode=RunMode.INTERACTIVE, source=None, area=AREA_A
            )
        )

        ctx = iface._run_context_for_channel(_channel(424242, None))
        assert ctx is not None
        assert ctx.area == ""

    async def test_id_only_channel_derives_from_the_mapping(self) -> None:
        """The gateway case: no channel object, the id resolves the area."""
        llm = AreaEchoLLM()
        iface, _ = await _started(llm)

        ctx = iface._run_context_for_channel(None, CHANNEL_B)
        assert ctx is not None
        assert ctx.area == AREA_B

    async def test_unmapped_id_only_channel_is_explicit_no_area(self) -> None:
        """An id-only channel absent from the mapping gets "" — its own
        no-area, never a previously-stamped channel's topic."""
        llm = AreaEchoLLM()
        iface, _ = await _started(llm)
        iface._agent.set_run_context(
            RunContext(
                interface="discord", mode=RunMode.INTERACTIVE, source=None, area=AREA_A
            )
        )

        ctx = iface._run_context_for_channel(None, 424242)
        assert ctx is not None
        assert ctx.area == ""

    async def test_no_channel_at_all_is_explicit_no_area(self) -> None:
        """Neither object nor id (the derivation's empty boundary): ""."""
        llm = AreaEchoLLM()
        iface, _ = await _started(llm)

        ctx = iface._run_context_for_channel(None, None)
        assert ctx is not None
        assert ctx.area == ""
