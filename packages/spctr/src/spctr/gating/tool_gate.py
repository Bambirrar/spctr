"""ToolGateProvider: prompt-gated tool definitions (spctr-146).

Registered as ``tool_gate`` under the ``sr2.tool_providers`` entry-point
group. On a turn's user input it shares the selector's decision and returns
only the enabled tools' definitions; below-threshold tools are named in an
injected available-not-enabled notice definition, and ``always_on`` tools
are always returned. A failed selector call fails open with all registry
definitions. The selector call itself happens at most once per turn and is
shared with the skill gate (see ``spctr.gating.core``).

Model-facing config keys: ``selector_prompt`` (shared with the skill gate —
whichever gate fires first on a turn sends its prompt) and ``notice_text``
(the injected available-not-enabled notice, with a ``{names}`` placeholder
for the below-threshold tool list). Defaults keep the original hardcoded
text (spctr-157).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sr2.models import ToolDefinition
from sr2.pipeline.events import EventSubscription

from spctr.gating.core import GateRuntime, has_user_input

if TYPE_CHECKING:
    from sr2.config.models import ToolProviderConfig
    from sr2.pipeline.dependencies import Dependencies

_NOTICE_NAME = "available_tools"
_NOTICE_SCHEMA: dict = {"type": "object", "properties": {}}

# Default value of the tool gate config's ``notice_text`` key.
_DEFAULT_NOTICE_TEXT = (
    "Notice (not a tool): tools available this turn but NOT enabled — {names}. "
    "They cannot be called now; naming one in your next message makes it "
    "eligible for the next turn's selection."
)

# The gates re-fire on usage/turn-end events to feed metrics; extra firings
# return nothing injectable, so the layer's tool list stays stable.
_DEFAULT_SUBSCRIPTIONS = [
    EventSubscription(event_name="user_input"),
    EventSubscription(event_name="tool_use_emitted"),
    EventSubscription(event_name="assistant_response"),
    EventSubscription(event_name="assistant_iteration_response"),
    EventSubscription(event_name="turn_end"),
]


class ToolGateProvider:
    """SR2 ToolProvider that returns only the selector-enabled tools."""

    name: str = "tool_gate"

    def __init__(self, runtime: GateRuntime, always_on: list[str], notice_text: str) -> None:
        self._runtime = runtime
        self._always_on = frozenset(always_on)
        self._notice_text = notice_text
        self.subscriptions: list[EventSubscription] = list(_DEFAULT_SUBSCRIPTIONS)
        self.max_executions: int = 10_000
        self.execution_count: int = 0

    @classmethod
    def build(cls, config: "ToolProviderConfig", deps: "Dependencies") -> "ToolGateProvider":
        if deps.tool_source is None:
            raise RuntimeError(
                "ToolGateProvider requires deps.tool_source; "
                "pass it via SR2(tool_source=registry)."
            )
        cfg = config.config or {}
        always_on = cfg.get("always_on", [])
        if not isinstance(always_on, list) or not all(isinstance(n, str) for n in always_on):
            raise ValueError("tool_gate always_on must be a list of tool names.")
        notice_text = cfg.get("notice_text", _DEFAULT_NOTICE_TEXT)
        if not isinstance(notice_text, str) or not notice_text.strip():
            raise ValueError("tool_gate notice_text must be a nonempty string.")
        try:
            notice_text.format(names="")
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                "tool_gate notice_text must use '{names}' as its only placeholder."
            ) from exc
        return cls(
            runtime=GateRuntime(cls.name, cfg, deps),
            always_on=list(always_on),
            notice_text=notice_text,
        )

    async def provide(self, events: list) -> list["ToolDefinition"]:
        self.execution_count += 1
        selection = await self._runtime.selection_for_turn(events)
        self._runtime.observe(events)
        self._runtime.flush_if_turn_end(events)

        if not has_user_input(events):
            # Usage/turn-end firing: metrics only, nothing injectable.
            return []

        defs = list(self._runtime._deps.tool_source.to_sr2_definitions())
        if selection.error is not None:
            return defs  # fail-open: all registry definitions

        tool_candidates = [c for c in selection.candidates if c.kind == "tool"]
        enabled = {
            c.name
            for c in tool_candidates[: self._runtime.max_injected]
            if c.confidence >= self._runtime.threshold
        }
        out = [d for d in defs if d.name in self._always_on or d.name in enabled]
        shortlist = [
            c
            for c in selection.candidates
            if c.kind == "tool" and c.confidence < self._runtime.threshold
        ]
        if shortlist:
            out.append(self._notice(shortlist))
        return out

    def _notice(self, shortlist: list) -> "ToolDefinition":
        named = ", ".join(c.name for c in shortlist)
        return ToolDefinition(
            name=_NOTICE_NAME,
            description=self._notice_text.format(names=named),
            input_schema=_NOTICE_SCHEMA,
        )
