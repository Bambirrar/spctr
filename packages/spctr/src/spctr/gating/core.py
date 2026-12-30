"""Shared selector core for the skill & tools gate (spctr-146).

One LLM call per turn: the first gate to fire on a turn's user input builds
a compact manifest of the available tools and skills, sends it with the
prompt to the configured selector model, and caches the parsed selection
anchored to that turn's ``user_input`` event. The other gate reads the
cache, so the selection is stable across a turn's repeated firings and
re-runs on each new user input. A failed or unparseable selector call
fails open (the gate is an optimization, not a dependency).

The selector's model-facing system prompt is the shared ``selector_prompt``
config key (spctr-157): each gate's runtime holds its own copy, and the
gate that fires first on a turn sends its configured prompt — set the same
value on both gates to make it deterministic. The default is the original
hardcoded text.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import Any

from sr2.config.models import ConfigError
from sr2.models import Message, TextBlock
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.utils import extract_user_input_text
from sr2.protocols.llm import CompletionRequest

from spctr.gating.metrics import SelectionMetrics, shared_sink

logger = logging.getLogger(__name__)

_DEFAULT_THRESHOLD = 0.5
_DEFAULT_MAX_INJECTED = 4
_PROMPT_EXCERPT_CHARS = 200

# Default value of the gate config's ``selector_prompt`` key.
_SELECTOR_SYSTEM = (
    "You gate tools and skills for one turn of an agent conversation. "
    "Pick the manifest entries that are useful for the user prompt. "
    "Respond with ONLY a JSON object of the form "
    '{"selections": [{"name": str, "kind": "tool" | "skill", '
    '"confidence": 0.0-1.0}]}. Every name must come from the manifest.'
)


@dataclasses.dataclass
class Candidate:
    """One manifest entry as the selector returned it."""

    name: str
    kind: str  # "tool" | "skill"
    confidence: float
    used: bool = False
    """Usage proxy (AC5): an enabled tool called, or the skill name
    mentioned / load_skill-called, during the recorded turn."""


@dataclasses.dataclass
class Selection:
    """The selector's raw output for one turn, shared by both gates."""

    prompt: str = ""
    candidates: list[Candidate] = dataclasses.field(default_factory=list)
    descriptions: dict[str, str] = dataclasses.field(default_factory=dict)
    error: str | None = None
    """Fixed reason token when the selection failed open (no retry)."""


@dataclasses.dataclass
class _TurnEntry:
    event: object
    """The turn's ``user_input`` Event, kept as the identity anchor: a new
    user input is a fresh Event object even with byte-identical text, and a
    repeated firing within the turn re-delivers the same object."""
    selection: Selection


_turn_cache: dict[str, _TurnEntry] = {}


def reset_shared_state() -> None:
    """Clear per-session turn caches and metrics sinks (test seam)."""
    _turn_cache.clear()
    from spctr.gating.metrics import reset_sinks

    reset_sinks()


def has_user_input(events: list) -> bool:
    """True when the firing batch carries the turn's prompt.

    The engine drains ``turn_start`` before the prompt is queued, so gates
    must not select (or inject) on a batch without ``user_input``.
    """
    return any(event.name == "user_input" for event in events)


def _resolve_selector_llm(gate_name: str, config: dict, deps: Dependencies):
    """Resolve the selector model the way SummarizationTransformer does."""
    if deps.llm is None:
        raise ConfigError(f"gate '{gate_name}' requires an LLM but none was provided")
    key = config.get("model") or None
    if key is not None:
        # Explicit model key: must be present — no silent fallback.
        if key not in deps.llm:
            raise ConfigError(
                f"gate '{gate_name}' configured model={key!r} "
                f"but that key is absent from deps.llm (available: {list(deps.llm.keys())!r})"
            )
        return deps.llm[key]
    # No model key in config: use "default" if present, else raise.
    if "default" not in deps.llm:
        raise ConfigError(
            f"gate '{gate_name}' has no 'model' config key and "
            f"deps.llm has no 'default' entry (available: {list(deps.llm.keys())!r})"
        )
    return deps.llm["default"]


def _build_manifest(tool_defs: list, skill_catalog: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    if tool_defs:
        lines.append("tools:")
        lines.extend(f"- {d.name}: {d.description}" for d in tool_defs)
    if skill_catalog:
        lines.append("skills:")
        lines.extend(f"- {name}: {description}" for name, description in skill_catalog)
    return "\n".join(lines)


def _build_prompt(prompt: str, manifest: str) -> str:
    return f"User prompt:\n{prompt}\n\nManifest:\n{manifest}"


def _parse_selection(text: str) -> list[Candidate]:
    """One parse attempt, no retries — malformed output raises ValueError."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("selector output is not a JSON object")
    selections = data.get("selections")
    if not isinstance(selections, list):
        raise ValueError("selector output has no 'selections' array")
    candidates: list[Candidate] = []
    for item in selections:
        if not isinstance(item, dict):
            raise ValueError("selector entry is not an object")
        name = item.get("name")
        kind = item.get("kind")
        confidence = item.get("confidence")
        if not isinstance(name, str) or not name:
            raise ValueError("selector entry has no name")
        if kind not in ("tool", "skill"):
            raise ValueError(f"selector entry kind {kind!r} is not tool|skill")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("selector entry has no numeric confidence")
        candidates.append(Candidate(name=name, kind=kind, confidence=float(confidence)))
    return candidates


class GateRuntime:
    """Config, resolved selector model, and the per-turn selection routine.

    One instance per adapter; the turn cache and metrics sink behind it are
    shared per session, so the first gate to fire on a turn runs the single
    selector call and the other reads the cache.
    """

    def __init__(self, gate_name: str, config: dict, deps: Dependencies) -> None:
        self.gate_name = gate_name
        self.threshold = float(config.get("confidence_threshold", _DEFAULT_THRESHOLD))
        self.max_injected = int(config.get("max_injected", _DEFAULT_MAX_INJECTED))
        self._selector_system = config.get("selector_prompt", _SELECTOR_SYSTEM)
        if not isinstance(self._selector_system, str) or not self._selector_system.strip():
            raise ValueError(
                f"gate '{gate_name}' selector_prompt must be a nonempty string."
            )
        self._deps = deps
        self._llm = _resolve_selector_llm(gate_name, config, deps)
        self._sink: SelectionMetrics | None = (
            shared_sink(deps.session_id) if config.get("metrics", True) else None
        )

    async def selection_for_turn(self, events: list) -> Selection:
        """Return the turn's selection, running the selector call at most once."""
        event = next((e for e in events if e.name == "user_input"), None)
        entry = _turn_cache.get(self._deps.session_id)
        if event is None:
            # Mid-turn firing (or a turn_start drain): reuse the turn's
            # selection; with no prompt seen yet there is nothing to select.
            return entry.selection if entry is not None else Selection(error="no_prompt")
        if entry is not None and entry.event is event:
            return entry.selection
        selection = await self._run_selection(event)
        _turn_cache[self._deps.session_id] = _TurnEntry(event=event, selection=selection)
        return selection

    async def _run_selection(self, event) -> Selection:
        prompt = extract_user_input_text([event])
        tool_defs = (
            list(self._deps.tool_source.to_sr2_definitions())
            if self._deps.tool_source is not None
            else []
        )
        catalog = (
            list(self._deps.skill_catalog_provider())
            if self._deps.skill_catalog_provider is not None
            else []
        )
        if not tool_defs and not catalog:
            return Selection(prompt=prompt)
        descriptions = {d.name: d.description for d in tool_defs}
        descriptions.update({name: desc for name, desc in catalog})
        try:
            response = await self._llm.complete(
                CompletionRequest(
                    system=[TextBlock(text=self._selector_system)],
                    messages=[
                        Message(
                            role="user",
                            content=[TextBlock(text=_build_prompt(prompt, _build_manifest(tool_defs, catalog)))],
                        )
                    ],
                )
            )
            text = "".join(
                block.text for block in response.content if isinstance(block, TextBlock)
            )
            candidates = _parse_selection(text)
        except Exception as exc:  # fail-open: the gate is an optimization
            logger.warning(
                "%s selector failed (%s); failing open", self.gate_name, type(exc).__name__
            )
            if self._sink is not None:
                self._sink.record_selection(prompt, [], self.threshold, error="selector_error")
            return Selection(prompt=prompt, descriptions=descriptions, error="selector_error")
        if self._sink is not None:
            self._sink.record_selection(prompt, candidates, self.threshold)
        return Selection(prompt=prompt, candidates=candidates, descriptions=descriptions)

    def observe(self, events: list) -> None:
        """Feed usage proxies (tool calls, skill mentions) to the sink."""
        if self._sink is None:
            return
        tool_names: set[str] = set()
        skill_names: set[str] = set()
        output_parts: list[str] = []
        for event in events:
            if event.name == "tool_use_emitted":
                for block in event.data or []:
                    tool_names.add(block.name)
                    if block.name == "load_skill":
                        arg = block.input.get("skill_name")
                        if isinstance(arg, str):
                            skill_names.add(arg)
            elif event.name in ("assistant_response", "assistant_iteration_response"):
                content = getattr(event.data, "content", None) or []
                output_parts.extend(
                    block.text for block in content if isinstance(block, TextBlock)
                )
        self._sink.observe(
            tool_names=tool_names, skill_names=skill_names, output_text=" ".join(output_parts)
        )

    def flush_if_turn_end(self, events: list) -> None:
        if self._sink is not None and any(e.name == "turn_end" for e in events):
            self._sink.flush()
