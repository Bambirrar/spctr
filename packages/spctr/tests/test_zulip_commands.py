"""spctr-2 — the ``!model`` command in the Zulip interface (AC1–AC5).

The real ``ZulipInterface`` runs against a fake agent whose config carries
the model profiles; a fake transport records the replies. Each command is
routed through ``_handle_message`` exactly as the poller delivers it (the
accepted pre-routing call convention, ``reload=False``), so the intercept
sits where production sits: after the ``!stop`` check, before any Session
machinery.

The expected profile listing follows the config's declaration order, as
AC3's literal message does (base.yaml order) — not REPL's sorted() form.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from spctr.cli import resolve_config
from spctr.events import AgentTextDelta
from spctr.interfaces.zulip import ZulipConfig, ZulipInterface
from spctr.interfaces.zulip.client import ZulipCredentials
from spctr.interfaces.zulip.interface import is_model_command, parse_model_command
from sr2 import LoadResult

DIEGO_ID = 5
CHANNEL = 2
TOPIC = "status"

# The profiles the fake config declares, in declaration order — AC3's
# literal listing format against a current config.
PROFILES = [
    "default",
    "qwen3.6",
    "coding",
    "instruct",
    "default-xtx",
    "default-5090",
    "uncensored",
]
AVAILABLE = ", ".join(PROFILES)


class _FakeConfig:
    """Minimal stand-in for ``SpctrConfig``'s model-switch surface."""

    def __init__(self, active_model: str = "default") -> None:
        self.agent = SimpleNamespace(name="EDI")
        self.models = {name: SimpleNamespace(name=name) for name in PROFILES}
        self.active_model = active_model

    def model_copy(self, update: dict[str, Any]) -> "_FakeConfig":
        copy = _FakeConfig(self.active_model)
        for key, value in update.items():
            setattr(copy, key, value)
        return copy


class _FakeSession:
    async def restore_history(self) -> LoadResult:
        return LoadResult(0, interrupted=False, failed=False)

    async def _import_history(self, messages):
        self.history = getattr(self, "history", []) + list(messages)

    @property
    def sr2(self):
        return SimpleNamespace(import_history=self._import_history)

    def __init__(self) -> None:
        self.turns: list[str] = []

    def set_run_context(self, context: Any) -> None:
        pass

    async def stream_message(self, text: str) -> Any:
        self.turns.append(text)
        yield AgentTextDelta(text=f"reply to {text}")

    def close(self) -> None:
        pass


class _FakeAgent:
    def __init__(self, active_model: str = "default") -> None:
        self.config = _FakeConfig(active_model)
        self.applied: list[str] = []
        self.sessions: dict[str, _FakeSession] = {}
        self.creations = 0

    def create_session(self, frame_id: str) -> _FakeSession:
        self.creations += 1
        session = _FakeSession()
        self.sessions[frame_id] = session
        return session

    def apply_config(self, config: Any) -> None:
        self.applied.append(getattr(config, "active_model", ""))
        self.config = config

    @property
    def turns(self) -> list[str]:
        return [t for s in self.sessions.values() for t in s.turns]


class _FakeClient:
    def __init__(self) -> None:
        self.sends: list[dict] = []

    async def register(self) -> dict:
        return {"queue_id": "q", "last_event_id": 0}

    async def get_events(self, queue_id: str, last_event_id: int) -> dict:
        return {"events": []}

    async def get_topic_messages(self, channel_id: int, topic: str, **_query) -> dict:
        return {"messages": []}

    async def send_message(self, **kwargs: Any) -> int:
        self.sends.append(kwargs)
        return len(self.sends)

    async def update_message(self, message_id: int, content: str) -> None:
        self.sends[message_id - 1] = {**self.sends[message_id - 1], "content": content}

    async def aclose(self) -> None:
        pass


_next_id = [1000]


def _msg(content: str, sender: int = DIEGO_ID) -> dict:
    _next_id[0] += 1
    return {"id": _next_id[0], "type": "stream", "stream_id": CHANNEL,
            "display_recipient": "sandbox", "subject": TOPIC,
            "sender_id": sender, "content": content}


def _iface(active_model: str = "default"):
    config = ZulipConfig(
        zuliprc="/unused.zuliprc", api_url="http://zulip.test",
        users=[DIEGO_ID], edit_stream_interval=0,
    )
    iface = ZulipInterface(config)
    agent = _FakeAgent(active_model)
    iface._agent = agent
    iface._client = _FakeClient()
    iface._credentials = ZulipCredentials(
        email="b@test.local", api_key="k", site="http://zulip.test")
    iface._bot_ids = set()
    iface._bot_names = set()
    iface._bot_user_id = None
    iface._bot_full_name = None
    return iface, agent


async def _settle(iface: ZulipInterface) -> None:
    await asyncio.gather(
        *iface._topic_tails.values(), return_exceptions=True
    )


async def _send(iface: ZulipInterface, content: str) -> None:
    await iface._handle_message(_msg(content), reload=False)
    await _settle(iface)


def _reply(client: _FakeClient) -> str:
    assert len(client.sends) == 1
    return client.sends[0]["content"]


# ---------------------------------------------------------------------------
# Helpers under test
# ---------------------------------------------------------------------------


def test_is_model_command_matches_prefix_and_bare():
    assert is_model_command("!model coding")
    assert is_model_command("!model")
    assert is_model_command("  !model coding  ")
    assert is_model_command("!MODEL coding")
    assert not is_model_command("!modeling coding")
    assert not is_model_command("!modelcoding")
    assert not is_model_command("!stop")
    assert not is_model_command("regular chat")


def test_parse_model_command_extracts_and_lowers():
    assert parse_model_command("!model Coding") == "coding"
    assert parse_model_command("!MODEL  DEFAULT ") == "default"
    assert parse_model_command("!model") == ""


# ---------------------------------------------------------------------------
# AC1 — a valid profile switches the active model; no session, no turn
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def pointer(tmp_path, monkeypatch):
    path = tmp_path / "agent.active_model"
    monkeypatch.setenv("SR2_ACTIVE_MODEL_FILE", str(path))
    return path


async def test_ac1_valid_profile_switches_model(pointer):
    iface, agent = _iface()
    await _send(iface, "!model coding")

    assert agent.config.active_model == "coding"
    assert _reply(iface._client) == "Switched to model 'coding'."
    assert agent.creations == 0 and agent.turns == []
    assert pointer.read_text() == "coding\n"
    config = pointer.parent / "agent.yaml"
    config.write_text(
        "agent: {name: test}\nmodels: {default: {model: a}, coding: {model: b}}\n"
        "pipeline: {layers: []}\nactive_model: default\n"
    )
    env = {"SR2_HOME": str(pointer.parent), "SR2_ACTIVE_MODEL_FILE": str(pointer)}
    assert resolve_config(config, cwd=pointer.parent, env=env).active_model == "coding"


async def test_unset_pointer_warns_and_switches(monkeypatch):
    monkeypatch.delenv("SR2_ACTIVE_MODEL_FILE")
    iface, agent = _iface()
    await _send(iface, "!model coding")
    assert agent.config.active_model == "coding"
    assert "Restarting will undo this switch" in _reply(iface._client)


async def test_failed_save_preserves_profile_and_pointer(pointer, monkeypatch):
    pointer.write_text("default\n")
    def fail_replace(src, dest):
        raise PermissionError

    monkeypatch.setattr("os.replace", fail_replace)
    iface, agent = _iface()
    await _send(iface, "!model coding")
    assert _reply(iface._client) == iface._config.model_save_failed_message
    assert agent.config.active_model == "default"
    assert iface._active_model_override is None
    assert pointer.read_text() == "default\n"
    assert list(pointer.parent.iterdir()) == [pointer]


@pytest.mark.parametrize("command,sender", [
    ("!model", DIEGO_ID), ("!model invalid", DIEGO_ID), ("!model coding", DIEGO_ID + 1),
])
async def test_non_switch_preserves_pointer(pointer, command, sender):
    pointer.write_text("default\n")
    iface, agent = _iface()
    await iface._handle_message(_msg(command, sender), reload=False)
    await _settle(iface)
    assert pointer.read_text() == "default\n"
    assert agent.config.active_model == "default"


# ---------------------------------------------------------------------------
# AC2 — !model default switches back to the default profile
# ---------------------------------------------------------------------------


async def test_ac2_default_switches_back():
    iface, agent = _iface(active_model="coding")
    await _send(iface, "!model default")

    assert agent.config.active_model == "default"
    assert _reply(iface._client) == "Switched to model 'default'."


# ---------------------------------------------------------------------------
# AC3 — an unknown profile errors with the declaration-order listing
# ---------------------------------------------------------------------------


async def test_ac3_unknown_profile_lists_available():
    iface, agent = _iface()
    await _send(iface, "!model invalid_profile")

    assert _reply(iface._client) == (
        f"Unknown model 'invalid_profile'. Available: {AVAILABLE}"
    )
    # No switch happened and no override was recorded.
    assert agent.config.active_model == "default"
    assert iface._active_model_override is None


# ---------------------------------------------------------------------------
# AC4 — the command prefix is case-insensitive
# ---------------------------------------------------------------------------


async def test_ac4_prefix_case_insensitive():
    for text in ("!Model coding", "!MODEL coding", "!MoDeL coding"):
        iface, agent = _iface()
        await _send(iface, text)
        assert agent.config.active_model == "coding", text
        assert _reply(iface._client) == "Switched to model 'coding'."


# ---------------------------------------------------------------------------
# AC5 — non-command messages are processed normally
# ---------------------------------------------------------------------------


async def test_ac5_non_commands_unchanged():
    iface, agent = _iface()

    await _send(iface, "hello there")
    assert agent.creations == 1 and agent.turns == ["hello there"]
    assert iface._client.sends, "the turn still answers"

    # A word sharing the prefix is a regular message, not the command.
    iface2, agent2 = _iface()
    await _send(iface2, "!modeling coding")
    assert agent2.creations == 1 and agent2.turns == ["!modeling coding"]
    assert agent2.config.active_model == "default"


# ---------------------------------------------------------------------------
# A bare !model lists without switching
# ---------------------------------------------------------------------------


async def test_bare_model_lists_without_switching():
    iface, agent = _iface()
    await _send(iface, "!model")

    # FR 5 (spctr-27): the listing marks the profile in force, here
    # "default", and {active} names it.
    marker = _marker(iface._config)
    listed = ", ".join(
        f"{name}{marker}" if name == "default" else name for name in PROFILES
    )
    assert _reply(iface._client) == f"Available models: {listed} (active: default)"
    assert agent.config.active_model == "default"
    assert iface._active_model_override is None


# ---------------------------------------------------------------------------
# The selection survives a whole-config reload (the on-disk active_model
# would otherwise clobber it on the next inbound batch)
# ---------------------------------------------------------------------------


async def test_model_switch_survives_config_reload():
    iface, agent = _iface()
    await _send(iface, "!model coding")
    assert agent.config.active_model == "coding"

    # A config edit reloads the whole file: its own active_model is
    # 'default' again, and the Zulip slice is a fresh read.
    disk = _FakeConfig(active_model="default")
    iface._view = SimpleNamespace(
        reload=lambda: iface._config,
        source=SimpleNamespace(current=disk),
    )
    iface._reload_config()

    assert agent.config.active_model == "coding"


async def test_reload_without_switch_is_unchanged():
    iface, agent = _iface()
    disk = _FakeConfig(active_model="coding")
    iface._view = SimpleNamespace(
        reload=lambda: iface._config,
        source=SimpleNamespace(current=disk),
    )
    iface._reload_config()

    assert agent.config.active_model == "coding"


# ---------------------------------------------------------------------------
# spc-1122 — !model reply texts come from ZulipConfig fields
# ---------------------------------------------------------------------------
CUSTOM = {
    "model_none_message": "NONE-X",
    "model_list_message": "LIST<{names}>",
    "model_unknown_message": "UNK<{name}|{names}>",
    "model_switched_message": "SW<{name}>",
}


def test_defaults_equal_previous_literals():
    config = ZulipConfig(zuliprc="/unused.zuliprc")
    assert config.model_none_message == "No models are configured."
    assert config.model_list_message == (
        "Available models: {names} (active: {active})"
    )
    assert config.model_unknown_message == (
        "Unknown model '{name}'. Available: {names}"
    )
    assert config.model_switched_message == "Switched to model '{name}'."


def _custom_iface():
    iface, agent = _iface()
    iface._config = iface._config.model_copy(update=CUSTOM)
    return iface, agent


async def test_custom_none_message():
    iface, agent = _custom_iface()
    agent.config.models = {}
    await _send(iface, "!model coding")
    assert _reply(iface._client) == "NONE-X"


async def test_custom_list_message():
    iface, _ = _custom_iface()
    await _send(iface, "!model")
    # A custom template without {active} still renders, and still marks.
    assert _reply(iface._client) == (
        f"LIST<{', '.join(f'{n}{_marker(iface._config)}' if n == 'default' else n for n in PROFILES)}>"
    )


async def test_custom_unknown_message():
    iface, agent = _custom_iface()
    await _send(iface, "!model nope")
    assert _reply(iface._client) == f"UNK<nope|{AVAILABLE}>"
    assert agent.config.active_model == "default"


async def test_custom_switched_message():
    iface, agent = _custom_iface()
    await _send(iface, "!model coding")
    assert _reply(iface._client) == "SW<coding>"
    assert agent.config.active_model == "coding"


# ---------------------------------------------------------------------------
# spctr-27 — the bare listing marks the profile in force (FR 5), every reply
# text stays a config field (FR 8), and the marker never leaks onto a
# switch or unknown reply.
#
# The rows of the bead's case table that gate ``!model`` on topic ownership
# (AC1–AC4) live in ``test_zulip_topic_ownership.py``, where the two-bot
# ownership harness already exists; the rows here are the flag-off listing,
# the marker's scope and the FR 8 docs pin.
# ---------------------------------------------------------------------------

# The five reply/listing texts the bead's config surface names.
MODEL_TEXT_FIELDS = (
    "model_none_message",
    "model_list_message",
    "model_unknown_message",
    "model_switched_message",
    "model_active_marker",
)


def _marker(config=None) -> str:
    """The marker text *config* declares, or the spec's default.

    ``model_active_marker`` is the field this bead adds; until it exists
    the spec's Interfaces value (``" ← active"``) is the marker under test,
    and once it exists this reads the real configured value, so an
    implementer who ships a different default fails the field/default test
    above rather than passing these listings by accident.
    """
    config = config or ZulipConfig(zuliprc="/unused.zuliprc")
    return getattr(config, "model_active_marker", " ← active")


def test_model_text_fields_exist_on_zulip_config_with_spec_defaults():
    """FR 8: the five reply/listing texts are ``ZulipConfig`` fields.

    Asserted one field per statement so a missing field names itself rather
    than hiding behind the whole set.
    """
    assert "model_none_message" in ZulipConfig.model_fields
    assert "model_list_message" in ZulipConfig.model_fields
    assert "model_unknown_message" in ZulipConfig.model_fields
    assert "model_switched_message" in ZulipConfig.model_fields
    assert "model_active_marker" in ZulipConfig.model_fields


def test_model_text_fields_documented_in_reference_and_example():
    """FR 8 / AC5-r1: each of the five texts owns a row in the Zulip field
    table of ``docs/CONFIG-REFERENCE.md`` and a named entry in
    ``config.example.yaml``.

    ``test_zulip_config_docs.py`` enforces this mechanically for every
    ``ZulipConfig`` field once the fields land (a new field without a row
    fails it), so this is the narrow pin naming the five texts this bead
    owns: the field-table scope and the example-block line form are read the
    same way that test reads them, and it fails with these field names when
    one of them ships undocumented. At this bead's base only
    ``model_active_marker`` lacks a row and an example entry. That row and
    entry must name the post-bead default — FR 8 documents the reply texts,
    and the ``model_list_message`` row's and example entry's *wording*
    (``{names} (active: {active})``) is checked by role G against the
    spec's Interfaces block, not mechanically here.
    """
    root = Path(__file__).resolve().parents[1]
    reference = (root / "docs" / "CONFIG-REFERENCE.md").read_text()
    start = reference.index("## Zulip Interface")
    end = reference.index("## Reminders")
    rows = {
        line.strip().strip("|").split("|")[0].strip().strip("`")
        for line in reference[start:end].splitlines()
        if line.startswith("|")
    }
    undocumented = [name for name in MODEL_TEXT_FIELDS if name not in rows]
    assert undocumented == [], (
        f"!model texts with no row in the CONFIG-REFERENCE Zulip field "
        f"table: {undocumented}"
    )
    example = (root / "config.example.yaml").read_text()
    unlisted = [
        name for name in MODEL_TEXT_FIELDS
        if not any(
            line.lstrip().startswith(f"#   {name}:")
            or line.lstrip().startswith(f"#  {name}:")
            for line in example.splitlines()
        )
    ]
    assert unlisted == [], (
        f"!model texts absent from the stream-mode example block in "
        f"config.example.yaml: {unlisted}"
    )


async def test_active_resolves_through_the_in_process_override():
    """``{active}`` is the profile in force after the interface's in-process
    override — the agent's ``active_model``, not the on-disk value."""
    iface, agent = _iface(active_model="default")
    await _send(iface, "!model uncensored")
    assert agent.config.active_model == "uncensored"

    await _send(iface, "!model")
    listing = iface._client.sends[-1]["content"]
    assert f"uncensored{_marker(iface._config)}" in listing
    assert "(active: uncensored)" in listing


async def test_bare_model_lists_declaration_order_marks_active_full_row():
    """AC2-r1's full outcome in one literal: ``{names}`` in declaration
    order, ``{active}`` the profile in force, the marker on that entry only,
    and nothing switched."""
    iface, agent = _iface(active_model="coding")
    await _send(iface, "!model")

    marker = _marker(iface._config)
    expected = "Available models: " + ", ".join(
        f"{name}{marker}" if name == "coding" else name for name in PROFILES
    ) + " (active: coding)"
    assert _reply(iface._client) == expected
    # Nothing switched, and no override was recorded.
    assert agent.applied == []
    assert agent.config.active_model == "coding"
    assert iface._active_model_override is None


async def test_ac3_r1_switch_reply_then_bare_listing_marks_new_active():
    """AC3-r1 literally: ``!model instruct`` answers
    ``Switched to model 'instruct'.`` (the config's own text, so a
    deployment that reworded it still names the new profile), the switch is
    applied process-wide through ``apply_config``, and the bare ``!model``
    that follows marks ``instruct`` — the marker moved with the profile in
    force, not with the on-disk value."""
    iface, agent = _iface(active_model="default")
    await _send(iface, "!model instruct")

    assert _reply(iface._client) == "Switched to model 'instruct'."
    assert agent.applied == ["instruct"], "the switch goes through apply_config"
    assert agent.config.active_model == "instruct"

    # A deployment's own wording still names the newly active profile (FR 6).
    iface._config = iface._config.model_copy(
        update={"model_switched_message": "SW<{name}>"}
    )
    await _send(iface, "!model coding")
    assert iface._client.sends[-1]["content"] == "SW<coding>"

    # The listing that follows marks the profile the switch put in force.
    marker = _marker(iface._config)
    await _send(iface, "!model")
    listed = ", ".join(
        f"{name}{marker}" if name == "coding" else name for name in PROFILES
    )
    assert iface._client.sends[-1]["content"] == (
        f"Available models: {listed} (active: coding)"
    )
    assert agent.config.active_model == "coding"


async def test_ac3_r1_unknown_reply_then_listing_still_marks_the_old_active():
    """AC3-r1's shape one step further: a failed switch leaves the profile in
    force unchanged, and the listing that follows still marks that profile —
    so only a real switch moves the marker. The literal switch reply of the
    row is pinned in ``test_ac1_valid_profile_switches_model`` /
    ``test_marker_never_reaches_switch_or_unknown_reply``."""
    iface, agent = _iface(active_model="coding")
    await _send(iface, "!model nosuch")
    assert iface._client.sends[0]["content"] == (
        f"Unknown model 'nosuch'. Available: {AVAILABLE}"
    )
    assert agent.config.active_model == "coding"
    assert iface._active_model_override is None

    await _send(iface, "!model")
    listing = iface._client.sends[-1]["content"]
    marker = _marker(iface._config)
    assert listing == "Available models: " + ", ".join(
        f"{name}{marker}" if name == "coding" else name for name in PROFILES
    ) + " (active: coding)"


async def test_marker_never_reaches_switch_or_unknown_reply():
    """FR 5 scopes ``model_active_marker`` to the bare listing: neither the
    switch reply nor the unknown reply gains it — their base texts, pinned
    in ``test_defaults_equal_previous_literals`` and
    ``test_ac3_unknown_profile_lists_available``, stay exact."""
    iface, agent = _iface(active_model="coding")
    await _send(iface, "!model coding")
    assert _reply(iface._client) == "Switched to model 'coding'."
    assert agent.config.active_model == "coding"

    iface2, agent2 = _iface(active_model="coding")
    await _send(iface2, "!model nosuch")
    assert iface2._client.sends[0]["content"] == (
        f"Unknown model 'nosuch'. Available: {AVAILABLE}"
    )
    assert agent2.config.active_model == "coding"


async def test_custom_list_message_marks_active_and_stays_config_driven():
    """A deployment's own texts keep driving the reply (FR 5, FR 8): the
    listing template is read from the config at reply time, its ``{active}``
    placeholder is filled, the marker is the config's own, and a template
    that omits ``{active}`` still renders."""
    iface, _ = _iface(active_model="coding")
    iface._config = iface._config.model_copy(update={
        "model_list_message": "MODELS[{names}]|{active}",
        "model_active_marker": "*",
    })
    await _send(iface, "!model")
    marked = [f"{name}*" if name == "coding" else name for name in PROFILES]
    assert _reply(iface._client) == f"MODELS[{', '.join(marked)}]|coding"

    # A config whose template omits {active} still renders (FR 5).
    iface2, _ = _iface(active_model="coding")
    iface2._config = iface2._config.model_copy(
        update={"model_list_message": "MODELS[{names}]"}
    )
    await _send(iface2, "!model")
    marked = [
        f"{name}{_marker(iface2._config)}" if name == "coding" else name
        for name in PROFILES
    ]
    assert _reply(iface2._client) == f"MODELS[{', '.join(marked)}]"
