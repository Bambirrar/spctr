"""spctr-34 (increment 2): REPL message styling — the input area carries the user background.

Rewritten from the increment-1 file (spctr-29) per the contract's "Note for A":
increment 2 deletes the post-submit ``You:`` echo — live review showed prompt_toolkit
leaves the submitted ``> text`` line in scrollback, so the echo duplicated the
message.  These tests transcribe the spctr-34 case table:

* AC1-r1 (pty)  the submitted line appears exactly once, on the user background,
                and no ``You:`` echo line is printed.
* AC1-r2 (unit) ``render_user_echo`` is gone from the module.
* AC2-r1 (pty)  a multi-line buffer keeps one background across its continuation rows.
* AC3-r1 (unit) committed agent Markdown carries AGENT_MSG_STYLE, distinct from the
                input-area background, in the final-round and per-tool-call commits.
* AC4-r1 (unit) NO_COLOR=1: the prompt session applies no background to the default
                token and the commit print carries ``style=None``.
* AC5-r1        the pyte erase-guard scenarios in tests/test_repl_pty.py, unchanged.

The pty rows (AC1-r1, AC2-r1) live in tests/test_repl_pty.py, which drives the
whole REPL through a real terminal and replays the bytes through pyte; this file
covers the unit rows and pins the increment-2 module surface.

Known prompt_toolkit quirk this bead's implementation note depends on: the spec
writes the default-token key as ``'.'``, but prompt_toolkit 3.0.53 only treats a
rule with an *empty* class-name key as the default-token rule (a literal ``'.'``
key never matches, because the renderer asks for style string ``''`` and ``'.'``
is parsed as an inline color).  So no test here inspects the style *dict*; they
ask the constructed session's resolved renderer style for the default-token
attributes, and the pty rows read what the terminal emulator actually shows.
"""
from __future__ import annotations

import re

from spctr.interfaces import repl as _repl_mod

# The production prompt-session factory, captured at import time — i.e. before
# any test (and therefore any monkeypatch) runs.  The run-loop rows patch
# ``spctr.interfaces.repl._make_prompt_session`` to feed scripted inputs; the
# rows that inspect the constructed session's style must build through the
# real factory regardless of when they call the helper.
_REAL_MAKE_PROMPT_SESSION = _repl_mod._make_prompt_session

_SGR = re.compile(r"\x1b\[[0-9;]*m")
_ANSI_ALL = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _line_sink():
    """In-memory write sink for a Rich console (test_repl_streaming idiom)."""

    class _LineSink:
        def __init__(self) -> None:
            self.chunks: list[str] = []

        def write(self, s: str) -> int:
            self.chunks.append(s)
            return len(s)

        def flush(self) -> None:
            pass

    return _LineSink()


def _make_repl_with_sink():
    """Build a REPLInterface with an in-memory Rich console; returns (iface, sink)."""
    from rich.console import Console
    from spctr.interfaces.repl import REPLInterface

    sink = _line_sink()
    iface = REPLInterface(console=Console(file=sink, force_terminal=True, width=100))
    return iface, sink


def _output(sink) -> str:
    """The plain (SGR-stripped) stream the sink received."""
    return _SGR.sub("", "".join(sink.chunks))


def _as_style(style) -> object | None:
    """Coerce None | str | Style into a Rich Style (None stays None).

    The spec fixes the constants' roles, not their values; an implementer may
    hold them as strings or as Rich Style objects, and print kwargs may carry
    either.  Tests compare resolved styles, never spellings.
    """
    from rich.style import Style

    if style is None:
        return None
    if isinstance(style, Style):
        return style
    return Style.parse(str(style))


def _style_bg(style):
    """The background color a Rich style (or style string) carries, else None."""
    resolved = _as_style(style)
    return resolved.bgcolor if resolved is not None else None


def _is_markdown(obj) -> bool:
    """True for a committed agent round (a markdown renderable).

    Accepts the module's render_markdown return type plus stock Rich Markdown:
    which class an implementation commits through is an implementation detail
    pinned elsewhere; what AC 3 pins is the background the print renders with.
    """
    import spctr.interfaces.repl as repl_mod
    from rich.markdown import Markdown

    return isinstance(obj, (type(repl_mod.render_markdown("x")), Markdown))


def _make_prompt_session_isolated(monkeypatch, tmp_path):
    """One REAL session from spctr's own ``_make_prompt_session`` factory.

    ``_history_file`` is the path seam the factory uses, kept off the
    developer's ``~/.spctr/history``.  Builds through the original
    ``_make_prompt_session`` (``_REAL_MAKE_PROMPT_SESSION``, captured at
    import), so a call after ``_drive_turn`` has patched the factory still
    yields a real ``PromptSession`` (spec Interfaces: "tests patch this
    function; unit rows can inspect the constructed session's style
    directly").  Function (not fixture) so tests that set NO_COLOR can build
    the session *after* the env var is in place.
    """
    from spctr.interfaces import repl as repl_mod

    monkeypatch.setattr(repl_mod, "_history_file", lambda: tmp_path / "history")
    return _REAL_MAKE_PROMPT_SESSION(None)


def _default_token_bg(session):
    """The background the session resolves for the default (unstyled) token.

    prompt_toolkit merges the session ``style`` into the application's renderer
    style; the renderer asks that merged style for the attributes of the empty
    style string for every character of typed text (spy-verified: buffer cells
    carry style string ``''``, the prefix ``class:prompt``).  ``bgcolor == ''``
    means "no background".
    """
    merged = session.app.renderer.style
    return merged.get_attrs_for_style_str("").bgcolor


def _session_prompt_attrs_bg(session):
    """Background resolved for the prompt-prefix style string ('class:prompt')."""
    merged = session.app.renderer.style
    return merged.get_attrs_for_style_str("class:prompt").bgcolor


class _PrintRecorder:
    """console.print replacement recording every print, passing through."""

    def __init__(self, console) -> None:
        self.entries: list[tuple[tuple, dict]] = []
        self._real = console.print

    def __call__(self, *args, **kwargs):
        self.entries.append((args, kwargs))
        return self._real(*args, **kwargs)


async def _drive_turn(monkeypatch, inputs, stream_events=None, env=None):
    """Run a real REPLInterface.run() loop over scripted prompt inputs.

    Same harness as the accepted increment-1 tests (test_repl_streaming's
    run-loop idiom): the prompt-session factory seam is patched, so the loop
    itself — banner, dispatch, turn, commits — is the production code.
    Returns (iface, sink, recorder).
    """
    from spctr.events import AgentDone

    if env:
        for k, v in env.items():
            monkeypatch.setenv(k, v)

    sentinel = object()
    queue = iter([*inputs, sentinel])

    class FakeSession:
        def __init__(self, it) -> None:
            self._it = it

        async def prompt_async(self):
            value = next(self._it)
            if value is sentinel:
                raise EOFError
            return value

    monkeypatch.setattr(
        "spctr.interfaces.repl._make_prompt_session",
        lambda completer: FakeSession(queue),
    )

    iface, sink = _make_repl_with_sink()
    recorder = _PrintRecorder(iface.console)
    monkeypatch.setattr(iface.console, "print", recorder)

    events = list(stream_events) if stream_events else [AgentDone(tool_calls_executed=0)]

    class _FakeAgent:
        session_id = "abcdef123456"
        config = None

        def __init__(self) -> None:
            self.history = []

        def apply_config(self, config) -> None:  # freshness hook; no-op
            return None

        async def stream_message(self, text):
            for ev in events:
                yield ev

    await iface.run(_FakeAgent())
    return iface, sink, recorder


# ---------------------------------------------------------------------------
# AC1-r2 — unit: the echo is deleted, and the seam constants exist
# ---------------------------------------------------------------------------


def test_ac1_r2_render_user_echo_gone_from_module() -> None:
    """AC1-r2: importing spctr.interfaces.repl yields no ``render_user_echo``
    attribute (increment 2 deletes the echo; spec AC1: "`render_user_echo` is
    gone from the module")."""
    import spctr.interfaces.repl as repl_mod

    assert not hasattr(repl_mod, "render_user_echo"), (
        "increment 2 deletes render_user_echo; it is still present on the module"
    )


def test_ac1_r2_supporting_seam_module_surface() -> None:
    """Supporting seam (spec Interfaces): the increment-2 module keeps the two
    Rich constants, gains PROMPT_INPUT_BG (prompt_toolkit syntax, equivalent
    grey to USER_MSG_STYLE) and the ``_make_prompt_session`` test seam.

    Row AC1-r1 depends on this surface; pinning it here separates "module
    surface missing" from "rendered background absent" when rows go red."""
    import spctr.interfaces.repl as repl_mod

    assert hasattr(repl_mod, "_make_prompt_session")
    for name in ("USER_MSG_STYLE", "AGENT_MSG_STYLE", "PROMPT_INPUT_BG"):
        assert hasattr(repl_mod, name), f"{name} must remain in the module"

    user_bg = _style_bg(repl_mod.USER_MSG_STYLE)
    agent_bg = _style_bg(repl_mod.AGENT_MSG_STYLE)
    assert user_bg is not None, "USER_MSG_STYLE must carry a background"
    assert agent_bg is not None, "AGENT_MSG_STYLE must carry a background"
    assert user_bg != agent_bg, "user and agent backgrounds must stay distinct"

    # PROMPT_INPUT_BG is prompt_toolkit syntax: parse it with prompt_toolkit
    # (NOT Rich — the spec notes the two renderers spell backgrounds
    # differently) and check it names a real background colour.
    from prompt_toolkit.styles import Style as PromptStyle

    attrs = PromptStyle.from_dict({"x": repl_mod.PROMPT_INPUT_BG}).get_attrs_for_style_str(
        repl_mod.PROMPT_INPUT_BG
    )
    assert attrs.bgcolor, (
        f"PROMPT_INPUT_BG {repl_mod.PROMPT_INPUT_BG!r} must set a background in "
        "prompt_toolkit syntax"
    )


# ---------------------------------------------------------------------------
# AC3-r1 — unit: committed agent rounds carry AGENT_MSG_STYLE, distinct from
#          the input-area background (final round + per-tool-call round)
# ---------------------------------------------------------------------------


def _assert_commit_bg(entry_kwargs, agent_bg) -> None:
    """The commit print must carry the agent background on its style kwarg."""
    style_bg = _style_bg(entry_kwargs.get("style"))
    assert style_bg == agent_bg, (
        f"committed agent round style {entry_kwargs.get('style')!r} must render "
        f"on AGENT_MSG_STYLE's background {agent_bg!r}, got {style_bg!r}"
    )


async def test_ac3_r1_final_round_commit_carries_agent_bg_distinct_from_input_area(
    monkeypatch, tmp_path
) -> None:
    """AC3-r1 (final round): a turn's final commit prints Markdown with
    ``style=`` equal to AGENT_MSG_STYLE, and that background differs from the
    background the real prompt session applies to the input area."""
    from spctr.events import AgentTextDelta
    from spctr.interfaces.repl import AGENT_MSG_STYLE

    agent_bg = _style_bg(AGENT_MSG_STYLE)
    assert agent_bg is not None, "AGENT_MSG_STYLE must carry a background"

    _iface, sink, printed = await _drive_turn(
        monkeypatch, ["hi"], [AgentTextDelta(text="**done**")]
    )

    commits = [(a, k) for a, k in printed.entries if a and _is_markdown(a[0])]
    assert commits, "the final round must commit its text as Markdown"
    _final_args, final_kwargs = commits[-1]
    _assert_commit_bg(final_kwargs, agent_bg)

    # The input area's own background (real session object) exists and differs.
    input_bg = _default_token_bg(_make_prompt_session_isolated(monkeypatch, tmp_path))
    assert input_bg, "the prompt session must apply a background to the input area"
    assert agent_bg != input_bg, (
        "agent reply background must stay distinguishable from the input-area "
        f"background ({agent_bg!r} vs {input_bg!r})"
    )

    # The committed text actually reaches scrollback.
    assert "done" in _output(sink)


async def test_ac3_r1_per_tool_call_round_commits_carry_agent_bg(
    monkeypatch, tmp_path
) -> None:
    """AC3-r1 (per-tool-call rounds): a turn with one tool call commits twice
    (narration round + final round); every committed print carries
    AGENT_MSG_STYLE, and that background differs from the input-area one."""
    from spctr.events import (
        AgentDone,
        AgentTextDelta,
        AgentToolResult,
        AgentToolStart,
    )
    from spctr.interfaces.repl import AGENT_MSG_STYLE

    agent_bg = _style_bg(AGENT_MSG_STYLE)
    assert agent_bg is not None

    _iface, sink, printed = await _drive_turn(
        monkeypatch,
        ["check it"],
        [
            AgentTextDelta(text="Let me check."),
            AgentToolStart(name="terminal", input={"command": "ls"}),
            AgentToolResult(name="terminal", is_error=False),
            AgentTextDelta(text="It is **fine**."),
            AgentDone(tool_calls_executed=1),
        ],
    )

    commits = [(a, k) for a, k in printed.entries if a and _is_markdown(a[0])]
    assert len(commits) == 2, (
        "expected two committed rounds (per-tool-call narration + final); "
        f"found {len(commits)}"
    )
    for _args, kwargs in commits:
        _assert_commit_bg(kwargs, agent_bg)

    input_bg = _default_token_bg(_make_prompt_session_isolated(monkeypatch, tmp_path))
    assert input_bg and agent_bg != input_bg

    # Reading order and content preserved: narration, tool line, answer.
    plain = _output(sink)
    assert plain.index("Let me check.") < plain.index("⚙ terminal")
    assert plain.index("⚙ terminal") < plain.index("fine")


# ---------------------------------------------------------------------------
# AC4-r1 — unit: NO_COLOR=1 strips the input-area background and the commit
#          style lands as None
# ---------------------------------------------------------------------------


def test_ac4_r1_prompt_session_applies_no_bg_under_no_color(monkeypatch, tmp_path) -> None:
    """AC4-r1 (input area): with NO_COLOR=1 in the environment, the session
    built by ``_make_prompt_session`` resolves no background for the default
    token (nor for the prompt prefix).  Green at base — base has no style —
    and it discriminates against an implementation that applies
    PROMPT_INPUT_BG without the ``_no_color()`` gate."""
    monkeypatch.setenv("NO_COLOR", "1")

    session = _make_prompt_session_isolated(monkeypatch, tmp_path)
    assert _default_token_bg(session) == "", (
        "NO_COLOR must strip the input-area background; the session resolves "
        f"bgcolor {_default_token_bg(session)!r} for the default token"
    )
    assert _session_prompt_attrs_bg(session) == "", (
        "NO_COLOR must not background the prompt prefix either"
    )


async def test_ac4_r1_commit_print_style_none_under_no_color(monkeypatch) -> None:
    """AC4-r1 (committed reply): with NO_COLOR=1 the commit print carries
    ``style=None`` and the reply text still lands plainly.  Green at base —
    increment 1's ``_commit`` already gates on ``_no_color()`` — and it
    discriminates against a commit that applies AGENT_MSG_STYLE regardless.
    The Console must read NO_COLOR at construction (Rich snapshots it in
    ``Console.__init__``), which the spec's "the ``_no_color()`` gate drives
    both ... style" requires."""
    from spctr.events import AgentTextDelta

    monkeypatch.setenv("NO_COLOR", "1")

    _iface, sink, printed = await _drive_turn(
        monkeypatch, ["hello agent"], [AgentTextDelta(text="**done**")]
    )

    commits = [(a, k) for a, k in printed.entries if a and _is_markdown(a[0])]
    assert commits, "the committed reply must still print under NO_COLOR"
    for _args, kwargs in commits:
        assert kwargs.get("style") is None, (
            "under NO_COLOR the commit print must carry style=None, got "
            f"{kwargs.get('style')!r}"
        )

    # Still rendered, plainly.
    plain = _output(sink)
    assert "done" in plain


# ---------------------------------------------------------------------------
# Increment-2 module surface: the deleted echo leaves no caller, and the
# prompt-side touch point is singular (spec FR1: "no separate You: echo line
# is printed anywhere in REPLInterface.run").
# ---------------------------------------------------------------------------


async def test_ac1_run_loop_prints_no_you_label(monkeypatch) -> None:
    """AC1 (support, unit side of r1): a submitted non-slash message produces
    no printed line beginning with ``You:`` anywhere in the run loop's output,
    while the turn still runs and commits."""
    from spctr.events import AgentTextDelta

    _iface, sink, _printed = await _drive_turn(
        monkeypatch, ["hello agent"], [AgentTextDelta(text="reply body")]
    )
    out = _output(sink)
    assert not re.search(r"(?m)^You:", out), (
        "increment 2 prints no separate You: echo line; found one in the run "
        "loop's output"
    )
    assert "reply body" in out, "the agent turn must still run and commit"
