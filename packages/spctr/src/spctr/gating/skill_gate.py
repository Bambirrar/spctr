"""SkillGateResolver: prompt-gated skill injection (spctr-146).

Registered as ``skill_gate`` under the ``sr2.resolvers`` entry-point group.
On a turn's user input it shares the selector's decision and injects each
enabled skill's full content directly (no ``load_skill`` hop); below-
threshold skills get a description-only shortlist line. A failed selector
call injects nothing — the plain ``skill_catalog`` resolver and the
``load_skill`` tool stay enabled as the safety net. The selector call
itself happens at most once per turn and is shared with the tool gate
(see ``spctr.gating.core``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sr2.models import TextBlock
from sr2.pipeline.events import EventSubscription
from sr2.pipeline.models import ResolvedContent
from sr2.pipeline.token_counting import CHARS_PER_TOKEN
from sr2.pipeline.utils import PHASE_MAP, build_subscriptions

from spctr.gating.core import GateRuntime, has_user_input

if TYPE_CHECKING:
    from sr2.config.models import ResolverConfig
    from sr2.pipeline.dependencies import Dependencies

_DEFAULT_ENTRY_FORMAT = "- {name}: {description}"

# The gate re-fires on usage/turn-end events to feed metrics; those firings
# inject nothing, so the layer's content stays stable within the turn.
_DEFAULT_SUBSCRIPTIONS = [
    EventSubscription(event_name="user_input"),
    EventSubscription(event_name="tool_use_emitted"),
    EventSubscription(event_name="assistant_response"),
    EventSubscription(event_name="assistant_iteration_response"),
    EventSubscription(event_name="turn_end"),
]


class SkillGateResolver:
    """SR2 Resolver that injects selector-enabled skill content."""

    name: str = "skill_gate"

    def __init__(
        self,
        runtime: GateRuntime,
        content_provider,
        entry_format: str,
    ) -> None:
        self._runtime = runtime
        self._content_provider = content_provider
        self._entry_format = entry_format
        self.max_executions: int = 10_000
        self.execution_count: int = 0
        self.subscriptions: list[EventSubscription] = list(_DEFAULT_SUBSCRIPTIONS)

    @classmethod
    def build(cls, config: "ResolverConfig", deps: "Dependencies") -> "SkillGateResolver":
        cfg = config.config or {}
        entry_format = cfg.get("entry_format", _DEFAULT_ENTRY_FORMAT)
        if not isinstance(entry_format, str) or not entry_format:
            raise ValueError("skill_gate entry_format must be a nonempty string.")
        return cls(
            runtime=GateRuntime(cls.name, cfg, deps),
            content_provider=deps.skill_content_provider,
            entry_format=entry_format,
        )

    async def resolve(self, events: list) -> ResolvedContent:
        self.execution_count += 1
        selection = await self._runtime.selection_for_turn(events)
        self._runtime.observe(events)
        self._runtime.flush_if_turn_end(events)

        if not has_user_input(events) or selection.error is not None:
            # Usage/turn-end firing, no prompt yet, or fail-open: inject nothing.
            return ResolvedContent(resolver_name=self.name, source_layer=self.name)

        blocks: list[TextBlock] = []
        skill_candidates = [c for c in selection.candidates if c.kind == "skill"]
        for candidate in skill_candidates[: self._runtime.max_injected]:
            if candidate.confidence < self._runtime.threshold:
                continue
            content = (
                self._content_provider(candidate.name)
                if self._content_provider is not None
                else None
            )
            if content:
                blocks.append(TextBlock(text=content))
        shortlist = [c for c in skill_candidates if c.confidence < self._runtime.threshold]
        if shortlist:
            lines = [
                self._entry_format.format(
                    name=c.name, description=selection.descriptions.get(c.name, "")
                )
                for c in shortlist
            ]
            blocks.append(TextBlock(text="\n".join(lines)))

        tokens = sum(len(block.text) for block in blocks) // CHARS_PER_TOKEN
        return ResolvedContent(
            resolver_name=self.name,
            source_layer=self.name,
            content=blocks,
            token_count=tokens,
        )
