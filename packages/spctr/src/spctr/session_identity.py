"""Current session identity — per-turn ContextVar (spc-137).

Leaf module: imports nothing from ``spctr`` so any module (session,
tools) can import it without cycles.

One process hosts many Sessions, so a process-wide environment variable
cannot name *the* session. A ContextVar names it per task: ``Session``
sets it at the start of every turn, and tools read it at call time. The
SR2 pipeline awaits the tool executor inline in the turn flow, so a set
at turn start is visible to the tool calls that turn makes.

Mirrors the documented ``turn_scope`` idiom in
``spctr.reminders.tool``: consumers must treat a ``ContextVar.set``
inside a function's own frame as making that function a coroutine whose
context attaches to whoever awaits it (PEP 550) — the set/new here
lives in ``Session.stream_message``, which is an async generator started
by the turn's own task.
"""
from __future__ import annotations

from contextvars import ContextVar

# This turn's session identity: the session log stem when logging is on,
# otherwise the frame_id. None outside a session turn — consumers (the
# terminal tool) then behave exactly as if this feature did not exist.
current_session_id: ContextVar[str | None] = ContextVar(
    "spctr_session_id", default=None
)

# This turn's interface name (e.g. "discord", "zulip", "repl"): set by
# Session at turn start from the run context, so tools and resolvers read
# the interface of the turn that is running (spctr-38). None outside a
# turn or when no run context is set — consumers then treat it as "no
# interface" (generic delivery instruction, no interface guidance).
current_interface: ContextVar[str | None] = ContextVar(
    "spctr_interface", default=None
)

# Per-interface delivery instructions for media tools (spctr-40). Tool-
# naming entries contain a ``{tool}`` placeholder: the caller supplies the
# name from the interface tool contract registered for this turn, or uses
# the generic fallback when no contract is registered. Keeping the text
# here, beside the ContextVar, makes the interface identity and its
# delivery guidance one data source.
_INTERFACE_DELIVERY_INSTRUCTIONS: dict[str, str] = {
    "discord": (
        "deliver via the `{tool}` tool, or place the absolute path in your "
        "final reply where the image should appear (the interface "
        "auto-attaches it)"
    ),
    "zulip": (
        "deliver via `{tool}`, include the returned URL in your reply"
    ),
    "repl": "tell the user the file path",
    "tui": "tell the user the file path",
}

_GENERIC_DELIVERY_INSTRUCTION = "state the absolute path in your reply"


def delivery_instruction(
    interface: str | None, tool_name: str | None
) -> str:
    """Return the delivery instruction for this turn's interface.

    ``tool_name`` is the registered interface tool's name, or None when no
    media tool contract is registered. Interfaces without a media tool use
    their own instruction; an unknown interface or a missing tool contract
    uses the generic absolute-path instruction.
    """
    if interface in ("repl", "tui"):
        return _INTERFACE_DELIVERY_INSTRUCTIONS[interface]
    template = _INTERFACE_DELIVERY_INSTRUCTIONS.get(interface)
    if template is None or tool_name is None:
        return _GENERIC_DELIVERY_INSTRUCTION
    return template.format(tool=tool_name)
