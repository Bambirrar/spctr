"""Companion markup handling (dec-1378, dec-1384).

The companion persona emits inline ``[[name:intensity]]`` tags via prompt
convention. The interface layer strips them from the plain-text response so
unknown clients get clean text, and lifts them out as a side-channel the
companion server consumes.
"""
from __future__ import annotations

import re

# [[name:intensity]] — the name carries no colon or brackets; the intensity
# runs to the closing brackets.
_TAG_RE = re.compile(r"\[\[[^:\[\]]+:[^\[\]]*\]\]")


def extract_companion_markup(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split companion markup out of an agent message.

    Returns ``(clean_text, tags)``: every tag removed from the text, and
    the tags as ``(name, intensity)`` string pairs in order of appearance.
    """
    tags: list[tuple[str, str]] = []

    def _capture(match: re.Match[str]) -> str:
        name, _, intensity = match.group(0)[2:-2].partition(":")
        tags.append((name.strip(), intensity.strip()))
        return ""

    return _TAG_RE.sub(_capture, text), tags


def strip_companion_markup(text: str) -> str:
    """The agent message with companion markup removed."""
    return extract_companion_markup(text)[0]


def _split_before_partial_tag(buf: str) -> tuple[str, str]:
    """Split ``buf`` into ``(emit, hold)`` so no partial tag is emitted.

    A tag that has started but not closed (``[[`` with no ``]]`` after it,
    or a trailing lone ``[`` that a later delta may complete to ``[[``) is
    held back until the next ``feed`` or ``flush``.
    """
    start = buf.rfind("[[")
    if start != -1 and "]]" not in buf[start:]:
        return buf[:start], buf[start:]
    if buf.endswith("["):
        return buf[:-1], "["
    return buf, ""


class StreamingMarkupStripper:
    """Strips companion markup from a delta stream (afterlife-55).

    A tag may straddle delta boundaries; text is withheld only while it
    could still become part of a tag and is released by ``flush`` at the
    end of the turn. Tags are dropped: the SSE chunk protocol has no
    side-channel field (dec-1384 is the non-streaming response's shape).
    """

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, text: str) -> str:
        """The emit-able part of the next delta."""
        buf = _TAG_RE.sub("", self._pending + text)
        emit, self._pending = _split_before_partial_tag(buf)
        return emit

    def flush(self) -> str:
        """Everything still held, at the end of the turn."""
        tail, self._pending = _TAG_RE.sub("", self._pending), ""
        return tail
