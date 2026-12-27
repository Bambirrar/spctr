"""Tests for sr2-213 — pure detector for broken tool-call markup in text.

Spec: broken-tool-call-replies.md FR 1, 8, 9. The detector is a pure
function: reply text in, a verdict (broken / stray / clean) out.
"""

from __future__ import annotations

from sr2.tool_call_text import detect_tool_call_text


# ---------------------------------------------------------------------------
# FR 1 — broken calls: unquoted <tool_call> + a call marker
# ---------------------------------------------------------------------------


def test_broken_wrong_tool_name():
    """AC1-r1: write_file call as text — unknown_tool group, tool_name set."""
    d = detect_tool_call_text(
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>/tmp/x</arg_value></tool_call>"
    )
    assert d.verdict == "broken"
    assert d.group == "unknown_tool"
    assert d.tool_name == "write_file"


def test_broken_missing_header():
    """AC1-r2: opening tag then argument with no tool name — unreadable."""
    d = detect_tool_call_text(
        "<tool_call><arg_key>path</arg_key><arg_value>/tmp/x</arg_value></tool_call>"
    )
    assert d.verdict == "broken"
    assert d.group == "unreadable"
    assert d.tool_name is None


def test_broken_qwen_function_form():
    """AC1-r3: Qwen <function=...> call as text — broken, unreadable."""
    d = detect_tool_call_text(
        '<function=write_file><arg_key>path</arg_key><arg_value>/tmp/x</arg_value></function>'
    )
    assert d.verdict == "broken"
    assert d.group == "unreadable"


def test_broken_closing_tool_call_marker():
    """FR 1: </tool_call> after the opening tag is a broken marker."""
    d = detect_tool_call_text("<tool_call>some text</tool_call>")
    assert d.verdict == "broken"


def test_broken_arg_value_closing_marker():
    """FR 1: </arg_value> after the opening tag is a broken marker."""
    d = detect_tool_call_text("<tool_call><arg_value>x</arg_value>")
    assert d.verdict == "broken"


# ---------------------------------------------------------------------------
# FR 8 — stray tag: unquoted <tool_call> with no marker after it
# ---------------------------------------------------------------------------


def test_stray_leading_tag_removed():
    """AC3-r3: <tool_call> before a complete answer — tag removed, rest kept."""
    d = detect_tool_call_text("<tool_call>The answer is 42.")
    assert d.verdict == "stray"
    assert d.cleaned == "The answer is 42."
    assert d.group == "stray_tag"


def test_stray_only_tag():
    """AC3-r5: a reply that is only <tool_call> — stray, cleaned is empty."""
    d = detect_tool_call_text("<tool_call>")
    assert d.verdict == "stray"
    assert d.cleaned == ""


# ---------------------------------------------------------------------------
# FR 9 — clean: quoted tags and plain text
# ---------------------------------------------------------------------------


def test_clean_tag_in_backticks():
    """AC3-r1: the tag in inline backticks — unchanged, clean."""
    text = "Use `<tool_call>` to call a tool."
    d = detect_tool_call_text(text)
    assert d.verdict == "clean"
    assert d.cleaned == text


def test_clean_whole_call_in_code_fence():
    """AC3-r2: a whole call in a code fence — unchanged, clean."""
    text = "```\n<tool_call>write_file<arg_key>path</arg_key></tool_call>\n```"
    d = detect_tool_call_text(text)
    assert d.verdict == "clean"
    assert d.cleaned == text


def test_clean_plain_text():
    """No tag at all — clean."""
    d = detect_tool_call_text("Just a normal answer.")
    assert d.verdict == "clean"


def test_clean_empty():
    """Empty reply — clean."""
    d = detect_tool_call_text("")
    assert d.verdict == "clean"


# ---------------------------------------------------------------------------
# Mixed: broken markup + structured call is the caller's concern (FR 9)
# ---------------------------------------------------------------------------


def test_broken_with_surrounding_text():
    """Broken markup embedded in other text is still detected."""
    d = detect_tool_call_text(
        "Let me write that file.\n<tool_call>write_file<arg_key>path</arg_key></tool_call>"
    )
    assert d.verdict == "broken"
    assert d.group == "unknown_tool"
    assert d.tool_name == "write_file"
