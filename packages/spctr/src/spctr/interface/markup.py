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
