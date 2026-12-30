"""JSONL metrics sink for the skill & tools gate (spctr-146).

One append-only file per session under the spctr state dir
(``gates/<session_id>/selections.jsonl``). Each selection appends one JSON
line once the turn ends: timestamp, turn identity, prompt excerpt, and the
per-candidate name/kind/confidence/decision plus the usage proxy. Writes
are best-effort — a metrics failure never breaks the turn.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from typing import TYPE_CHECKING

from spctr.config import resolve_sr2_home

if TYPE_CHECKING:
    from spctr.gating.core import Candidate

logger = logging.getLogger(__name__)

_PROMPT_EXCERPT_CHARS = 200

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe_segment(session_id: str) -> str:
    """Keep the session id path-safe: it becomes a directory name."""
    return _SAFE_SEGMENT_RE.sub("_", session_id) or "session"


class SelectionMetrics:
    """Buffers the current turn's selection and appends it at turn end.

    The pending record holds the live ``Candidate`` objects from the shared
    selection, so usage proxies observed later in the turn land in the same
    line. A turn that never reaches ``turn_end`` is flushed by the next
    ``record_selection`` instead of being lost.
    """

    def __init__(self, session_id: str, directory: Path | None = None) -> None:
        self._session = _safe_segment(session_id)
        self._directory = directory
        self._pending: dict | None = None
        self._turn = 0

    def record_selection(
        self,
        prompt: str,
        candidates: "list[Candidate]",
        threshold: float,
        error: str | None = None,
    ) -> None:
        if self._pending is not None:
            self.flush()
        self._turn += 1
        self._pending = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "session": self._session,
            "turn": self._turn,
            "prompt": prompt[:_PROMPT_EXCERPT_CHARS],
            "candidates": candidates,
            "threshold": threshold,
            "error": error,
        }

    def observe(
        self,
        tool_names: set[str],
        skill_names: set[str],
        output_text: str,
    ) -> None:
        """Mark usage proxies on the pending record's candidates (AC5-r2)."""
        pending = self._pending
        if pending is None:
            return
        for candidate in pending["candidates"]:
            if candidate.kind == "tool" and candidate.name in tool_names:
                candidate.used = True
            if candidate.kind == "skill" and (
                candidate.name in skill_names or candidate.name in output_text
            ):
                candidate.used = True

    def flush(self) -> None:
        pending = self._pending
        if pending is None:
            return
        self._pending = None
        record = {
            "ts": pending["ts"],
            "session": pending["session"],
            "turn": pending["turn"],
            "prompt": pending["prompt"],
            "candidates": [
                {
                    "name": c.name,
                    "kind": c.kind,
                    "confidence": c.confidence,
                    "decision": "enabled" if c.confidence >= pending["threshold"] else "shortlist",
                    "used": c.used,
                }
                for c in pending["candidates"]
            ],
            "error": pending["error"],
        }
        try:
            path = self.path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.warning("gate metrics write failed (%s); skipping record", type(exc).__name__)

    @property
    def path(self) -> Path:
        if self._directory is not None:
            return self._directory / "selections.jsonl"
        return (
            resolve_sr2_home()
            / "state"
            / "gates"
            / self._session
            / "selections.jsonl"
        )


_SINKS: dict[str, SelectionMetrics] = {}


def shared_sink(session_id: str) -> SelectionMetrics:
    """Per-session sink, shared by both gates so the turn has one record."""
    sink = _SINKS.get(session_id)
    if sink is None:
        sink = SelectionMetrics(session_id)
        _SINKS[session_id] = sink
    return sink


def reset_sinks() -> None:
    """Drop per-session sinks (test seam)."""
    _SINKS.clear()
