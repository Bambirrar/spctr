"""Pure detector for tool-call markup that the model server returned as text.

sr2-213 (spec broken-tool-call-replies.md FR 1, 8, 9): the server returns an
unreadable tool call as ordinary text. This module classifies reply text so
the orchestrator can correct or strip the markup instead of posting it as
the final answer. It is pure: text in, a verdict out, no I/O.

Verdicts:
- ``broken``: an unquoted ``<tool_call>`` is followed by a call marker
  (``</tool_call>``, ``<arg_key>``, ``</arg_key>``, ``<arg_value>``,
  ``</arg_value>`` or ``<function=``). The Qwen ``<function=...>`` form is
  recognised on its own (AC1-r3).
- ``stray``: an unquoted ``<tool_call>`` with no marker after it (and no
  Qwen form). The orchestrator removes the tag and keeps the rest.
- ``clean``: no unquoted tag at all — quoted tags (code fence, inline
  backticks) and plain text stay untouched (FR 9).

A tag is quoted when it sits inside a fenced code block or inline backticks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Verdict = Literal["broken", "stray", "clean"]

#: Markers that make an unquoted ``<tool_call>`` a broken call (FR 1).
_BROKEN_MARKERS = (
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<function=",
)

_TAG = "<tool_call>"
_QWEN = "<function="


@dataclass(frozen=True)
class Detection:
    """Result of :func:`detect_tool_call_text`.

    ``verdict`` is ``broken``, ``stray`` or ``clean``. ``cleaned`` is the
    reply with the stray tag removed (only meaningful for ``stray``);
    ``index`` is the position of the offending tag/marker in the original
    text, or ``-1`` when clean. ``group`` and ``tool_name`` classify the
    broken call for the retry event (spec Interfaces): ``unknown_tool``
    when the header after the tag is a plain name (carried in
    ``tool_name``), ``unreadable`` for anything else, ``stray_tag`` for a
    stray tag. ``tools_off`` is set by the caller when no tools were
    offered.
    """

    verdict: Verdict
    cleaned: str
    index: int = -1
    group: str = ""
    tool_name: str | None = None


def _quoted_mask(text: str) -> list[bool]:
    """True at every position inside a code fence or inline backticks."""
    mask = [False] * len(text)
    i = 0
    fence = False
    n = len(text)
    while i < n:
        if text.startswith("```", i):
            fence = not fence
            i += 3
            continue
        if not fence and text[i] == "`":
            # Inline backtick span: skip to the closing backtick.
            end = text.find("`", i + 1)
            if end == -1:
                # Unterminated inline code: quote to end of line.
                end = text.find("\n", i + 1)
                if end == -1:
                    end = n
            for j in range(i, min(end + 1, n)):
                mask[j] = True
            i = end + 1
            continue
        if fence:
            mask[i] = True
        i += 1
    return mask


def _plain_name(header: str) -> str | None:
    """A bare tool name (letters, digits, underscore, dash) or None."""
    name = header.strip()
    if name and all(c.isalnum() or c in "_-" for c in name):
        return name
    return None


def detect_tool_call_text(text: str) -> Detection:
    """Classify reply ``text`` per spec FR 1, 8, 9. Pure function."""
    if not text:
        return Detection(verdict="clean", cleaned=text)
    mask = _quoted_mask(text)

    # Qwen form: an unquoted <function= anywhere is a broken call.
    start = 0
    while True:
        idx = text.find(_QWEN, start)
        if idx == -1:
            break
        if not mask[idx]:
            return Detection(verdict="broken", cleaned=text, index=idx,
                             group="unreadable")
        start = idx + 1

    # First unquoted <tool_call> tag.
    start = 0
    while True:
        idx = text.find(_TAG, start)
        if idx == -1:
            return Detection(verdict="clean", cleaned=text)
        if not mask[idx]:
            break
        start = idx + 1

    after = text[idx + len(_TAG):]
    # A marker that follows the tag (before any quoted region) makes it broken.
    marker_pos = -1
    for marker in _BROKEN_MARKERS:
        pos = after.find(marker)
        if pos != -1 and (marker_pos == -1 or pos < marker_pos):
            marker_pos = pos
    if marker_pos != -1:
        abs_pos = idx + len(_TAG) + marker_pos
        # The marker itself must be unquoted too.
        if not mask[abs_pos]:
            header = after[:marker_pos]
            name = _plain_name(header)
            if name is not None:
                return Detection(verdict="broken", cleaned=text,
                                 index=idx, group="unknown_tool",
                                 tool_name=name)
            return Detection(verdict="broken", cleaned=text,
                             index=idx, group="unreadable")

    # No marker: a stray tag — remove it and keep the rest.
    cleaned = text[:idx] + text[idx + len(_TAG):]
    return Detection(verdict="stray", cleaned=cleaned, index=idx,
                     group="stray_tag")
