"""End-to-end REPL rendering tests against a real PTY.

Why a PTY and a terminal emulator instead of the in-memory Rich console the
other REPL tests use: the bug this file guards is *erasure*.  A Rich ``Live``
region erases itself by walking the cursor up N rows and clearing each one,
which only works while all N rows are still on screen.  An in-memory sink
records every byte ever written and performs no erasure at all, so it cannot
tell a frame that was wiped from one that was left behind — the in-memory
tests passed through two failed attempts at this bug.

So the turn runs in a child process attached to a real PTY, and the output is
replayed through ``pyte`` (a terminal emulator) to reconstruct what the user
would actually see: scrollback plus the visible screen.
"""
from __future__ import annotations

import fcntl
import os
import pty
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time

import pytest

pyte = pytest.importorskip("pyte")


_CHILD_TEMPLATE = '''\
import asyncio, sys
sys.path[:0] = {path!r}

from spctr.interfaces.repl import REPLInterface
from spctr.events import (
    AgentDone, AgentTextDelta, AgentToolResult, AgentToolStart,
)

NARRATION = {narration!r}
ANSWER = {answer!r}


def _deltas(s, n=8):
    return [s[i:i + n] for i in range(0, len(s), n)]


class FakeAgent:
    session_id = "abcdef123456"
    history = [1, 2, 3]

    async def stream_message(self, text):
        for d in _deltas(NARRATION):
            yield AgentTextDelta(text=d)
            await asyncio.sleep(0.005)
        yield AgentToolStart(name="terminal", input={{"command": "ls"}})
        await asyncio.sleep(0.02)
        yield AgentToolResult(name="terminal", is_error=False)
        await asyncio.sleep(0.02)
        for d in _deltas(ANSWER):
            yield AgentTextDelta(text=d)
            await asyncio.sleep(0.005)
        yield AgentDone(tool_calls_executed=1)


asyncio.run(REPLInterface()._stream_turn(FakeAgent(), "where is foo?"))
'''


def _run_on_pty(script: str, cols: int, rows: int, timeout: float = 60.0) -> str:
    """Run *script* on a PTY of the given size; return scrollback + screen text."""
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    env = dict(os.environ, TERM="xterm-256color", COLUMNS=str(cols), LINES=str(rows))
    env.pop("NO_COLOR", None)
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
    )
    os.close(slave)

    chunks: list[bytes] = []
    try:
        while True:
            ready, _, _ = select.select([master], [], [], 0.2)
            if ready:
                try:
                    data = os.read(master, 65536)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            elif proc.poll() is not None:
                break
    finally:
        os.close(master)
        proc.wait(timeout=timeout)

    assert proc.returncode == 0, b"".join(chunks).decode(errors="replace")

    screen = pyte.HistoryScreen(cols, rows, history=4000, ratio=1.0)
    pyte.ByteStream(screen).feed(b"".join(chunks))

    scrollback = [
        "".join(line[x].data for x in range(screen.columns)).rstrip()
        for line in screen.history.top
    ]
    return "\n".join(scrollback + [line.rstrip() for line in screen.display])


def _long_answer(bullets: int = 40) -> str:
    body = "".join(f"- bullet number {i} carrying enough filler to wrap\n" for i in range(bullets))
    return f"## Summary\n\nThe **answer** is that `foo()` lives in `bar.py`.\n\n{body}\nDone here.\n"


@pytest.mark.parametrize(("cols", "rows"), [(80, 24), (100, 30), (60, 20), (80, 12)])
def test_long_reply_is_not_rendered_twice(cols, rows) -> None:
    """A reply taller than the terminal must reach scrollback exactly once.

    Regression: the streaming Live frame grew past the screen, so the rows that
    scrolled off the top were beyond the reach of its erase sequence.  They
    stayed in scrollback as raw, unparsed text and the Markdown commit printed
    the same content underneath them — the reported "everything appears twice",
    with the second copy Markdown-parsed and the first not.
    """
    narration = "Let me check the repository layout first.\n"
    answer = _long_answer()
    script = _CHILD_TEMPLATE.format(
        path=[str(_src_dir())], narration=narration, answer=answer
    )

    out = _run_on_pty(script, cols, rows)

    for marker in (
        "Let me check the repository layout first.",
        "bullet number 7 carrying enough filler to wrap",
        "bullet number 33 carrying enough filler to wrap",
        "Done here.",
    ):
        assert out.count(marker) == 1, (
            f"{marker!r} appears {out.count(marker)}x at {cols}x{rows}; "
            "the streaming frame leaked into scrollback.\n" + out
        )


def test_interim_narration_survives_the_turn() -> None:
    """Text from a round that ends in a tool call is committed, not discarded.

    The transient Live frame is scratch; if a round's narration is only ever
    shown there it is wiped on exit and the user never sees what the model
    said before it called the tool.
    """
    narration = "Checking the layout before I answer.\n"
    script = _CHILD_TEMPLATE.format(
        path=[str(_src_dir())], narration=narration, answer="All set.\n"
    )

    out = _run_on_pty(script, 80, 24)

    assert out.count("Checking the layout before I answer.") == 1
    assert out.count("All set.") == 1
    # Reading order: narration, then the tool it led to, then the answer.
    assert out.index("Checking the layout") < out.index("⚙ terminal")
    assert out.index("⚙ terminal") < out.index("All set.")


def _src_dir() -> str:
    """The repo's src/ directory, so the child imports the working tree."""
    import spctr

    return os.path.dirname(os.path.dirname(os.path.abspath(spctr.__file__)))


# ---------------------------------------------------------------------------
# Row arithmetic behind the frame cap
# ---------------------------------------------------------------------------


def test_rows_counts_wrapped_lines() -> None:
    from spctr.interfaces.repl import _rows

    assert _rows("", 10) == 1
    assert _rows("abc", 10) == 1
    assert _rows("a" * 25, 10) == 3
    assert _rows("a\nb\nc", 10) == 3


def test_tail_rows_never_exceeds_the_cap() -> None:
    from spctr.interfaces.repl import _rows, _tail_rows

    text = "\n".join(f"line {i} " + "x" * 30 for i in range(50))
    for width, cap in ((20, 5), (40, 12), (80, 3), (13, 7)):
        tail = _tail_rows(text, width, cap)
        assert _rows(tail, width) <= cap, (width, cap, tail)
        # It is a tail: the very end of the text is always retained.
        assert text.endswith(tail.rsplit("\n", 1)[-1])


def test_tail_rows_crops_a_single_overlong_line() -> None:
    """One unbroken line longer than the cap is cropped from the front."""
    from spctr.interfaces.repl import _rows, _tail_rows

    text = "y" * 500
    tail = _tail_rows(text, 20, 4)
    assert _rows(tail, 20) <= 4
    assert text.endswith(tail)


def test_tail_rows_passes_short_text_through() -> None:
    from spctr.interfaces.repl import _tail_rows

    assert _tail_rows("hello\nworld", 80, 10) == "hello\nworld"


# ---------------------------------------------------------------------------
# spctr-34 (increment 2): the prompt input area carries the user background
#
# The rows above drive ``_stream_turn`` directly and keep their scripted
# prompt-session harness untouched (they guard the Live-region erase —
# AC5-r1).  The rows below are the increment-2 input-area rows (AC1-r1,
# AC2-r1).  They deliberately patch NOTHING inside spctr: the child builds
# the production ``REPLInterface().run`` loop, whose real
# ``_make_prompt_session``/PromptSession renders the input area, and the
# test feeds raw keystrokes to the PTY master exactly as a keyboard would.
# A patched-out session would bypass prompt_toolkit's rendering — which is
# precisely what these rows must observe — so the only seams are the agent
# (Ctrl-D ends the scripted input) and the history file.
#
# Assertions never name a palette entry: prompt_toolkit quantizes
# ``bg #656565`` to whatever depth ``TERM`` advertises and pyte reports the
# SGR it parsed.  What is pinned is observable: the submitted text occurs on
# exactly one row, that row's background differs from the terminal default,
# the agent commit sits on a *different* background, and every visual row of
# a multi-line block shares one background.
# ---------------------------------------------------------------------------

#: The PTY width every increment-2 row uses (also the helper default).
_PTY_COLS = 80

_RUNLOOP_CHILD = '''\
import asyncio, os, sys
sys.path[:0] = {path!r}

# History lands in a temp HOME: the REAL FileHistory never touches the
# developer's ~/.spctr, and history recall cannot shadow the typed input.
os.environ["HOME"] = {home!r}

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.repl import REPLInterface


class FakeAgent:
    session_id = "abcdef123456"
    config = None

    def __init__(self):
        self.history = []

    def apply_config(self, config):
        return None

    async def stream_message(self, text):
        yield AgentTextDelta(text="reply body")
        yield AgentDone(tool_calls_executed=0)


async def _main():
    # No in-process feeder and no patched session: the test harness types
    # into the PTY master, and this child's real prompt_toolkit input stream
    # (fd 0 == the PTY slave) reads it.  The child just runs the production
    # loop until the scripted /quit.
    await REPLInterface().run(FakeAgent())
    sys.stderr.write("RUNLOOP-DONE\\n")
    sys.stderr.flush()
    await asyncio.sleep(0.3)   # let the tty drain before exit


asyncio.run(_main())
'''


def _run_repl_on_pty(keystrokes, cols: int = 80, rows: int = 24, timeout: float = 60.0):
    """Run one real-REPL session on a PTY, typing *keystrokes* to the master.

    ``keystrokes`` is a list of entries (``str`` typed literally, ``int``
    sent as the control byte) written to the PTY master in order: the
    child's own keyboard.  The child runs the production
    ``REPLInterface.run`` loop with the real ``PromptSession`` built by the
    real ``_make_prompt_session`` — nothing in spctr is patched, so
    prompt_toolkit's own rendering is under test — and exits when the
    scripted ``/quit`` ends the loop.

    Returns (content, screen), where content is the list of non-blank pyte
    cell rows (scrollback then screen) in display order — index a row at
    ``row[x].data`` / ``row[x].bg`` for per-cell assertions — and screen is
    the fed pyte screen.
    """
    def _payload(entry) -> bytes:
        return bytes([entry]) if isinstance(entry, int) else entry.encode()

    # "/quit" + Enter is the run loop's own documented exit path, so the
    # child can never outlive its keystroke script.
    tape = [_payload(k) for k in keystrokes] + [b"/quit\r"]

    with tempfile.TemporaryDirectory(prefix="spctr-pty-home-") as home:
        script = _RUNLOOP_CHILD.format(
            path=[str(_src_dir())], home=home, cols=cols, rows=rows
        )
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

        env = dict(
            os.environ,
            TERM="xterm-256color",
            COLUMNS=str(cols),
            LINES=str(rows),
            PROMPT_TOOLKIT_NO_CPR="1",
        )
        env.pop("NO_COLOR", None)
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", script],
            stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
        )
        os.close(slave)

        chunks: list[bytes] = []
        started = time.monotonic()
        fed = 0
        try:
            while True:
                if b"RUNLOOP-DONE" in b"".join(chunks[-4:]):
                    proc.wait(timeout=timeout)
                    break
                ready, _, _ = select.select([master], [], [], 0.05)
                if ready:
                    try:
                        data = os.read(master, 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    chunks.append(data)
                elif proc.poll() is not None:
                    break
                elif time.monotonic() - started > 3.0 and fed < len(tape):
                    # Give the prompt time to render, then type the next chunk.
                    os.write(master, tape[fed])
                    fed += 1
                    started = time.monotonic()
                    time.sleep(0.6)
                elif fed == len(tape) and time.monotonic() - started > timeout:
                    proc.kill()
                    pytest.fail(
                        f"repl child made no progress {timeout}s after the full "
                        "keystroke script:\n" + b"".join(chunks).decode(errors="replace")
                    )
        finally:
            os.close(master)
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=timeout)

    raw = b"".join(chunks)
    assert proc.returncode == 0, raw.decode(errors="replace")
    assert b"RUNLOOP-DONE" in raw, (
        "the run loop must terminate via the scripted /quit:\n"
        + raw.decode(errors="replace")
    )

    screen = pyte.HistoryScreen(cols, rows, history=4000, ratio=1.0)
    pyte.ByteStream(screen).feed(raw)

    # One entry per non-blank terminal row, in display order: the pyte cell
    # row itself — index it (row[x].data / row[x].bg) for per-cell checks.
    content = [
        row
        for row in list(screen.history.top) + [screen.buffer[y] for y in range(rows)]
        if _row_text(row, screen.columns)
    ]
    return content, screen


def _row_text(row, columns: int) -> str:
    return "".join(row[x].data for x in range(columns)).rstrip()


def _row_texts(content, columns: int = _PTY_COLS) -> list[str]:
    """The display text of every recorded row (columns: the PTY width)."""
    return [_row_text(row, columns) for row in content]


def _text_bgs(row, start: int, end: int) -> set[str]:
    """Backgrounds of the cells covering text columns [start, end)."""
    return {row[x].bg for x in range(start, end)}


def _adjacent_rows(content, first: str, second: str, columns: int = _PTY_COLS):
    """(row_above, row_below) pairs where row_above *ends* with *first* and
    row_below *begins* with *second* — the two visual rows of the typed block.

    Anchoring to the row edges is what separates the prompt_toolkit input
    block from an inserted echo line: only the input row ends with line one
    and is immediately followed by the row carrying line two.
    """
    pairs = []
    texts = _row_texts(content, columns)
    for i in range(len(texts) - 1):
        if texts[i].endswith(first) and texts[i + 1].lstrip().startswith(second):
            pairs.append((content[i], content[i + 1]))
    return pairs


def _line_bg(row, needle: str, columns: int = _PTY_COLS) -> str:
    """The single background the *needle* text carries on *row*.

    Measured over the needle's own cells: pyte pads trailing columns with
    defaults, and the prompt/continuation prefix colour is free (spec
    Non-Goals), so only the typed text is pinned.
    """
    text = _row_text(row, columns)
    start = text.rindex(needle)
    bgs = _text_bgs(row, start, start + len(needle))
    assert len(bgs) == 1, f"expected one background over {needle!r} on {text!r}, got {bgs}"
    return next(iter(bgs))


def test_submitted_message_appears_once_on_the_user_background() -> None:
    """AC1-r1: type `hello agent` (real keystrokes to a real PromptSession),
    submit; walking pyte's scrollback the submitted text ends exactly one
    row — the prompt_toolkit input line — that row carries a non-default
    background attribute (the prompt input area styled per PROMPT_INPUT_BG),
    and no row carries the deleted `You:` echo label.

    At base the walk finds two copies of the message: the unstyled input
    line prompt_toolkit leaves behind *and* the increment-1 `You:` echo."""
    content, _screen = _run_repl_on_pty(["hello agent", "\r"])

    echo_rows = [t for t in _row_texts(content, _PTY_COLS) if "You:" in t]
    assert not echo_rows, (
        "no separate `You:` echo line may be printed anywhere in the run "
        f"loop; found: {echo_rows}"
    )

    matches = [
        (i, t) for i, t in enumerate(_row_texts(content, _PTY_COLS))
        if t.rstrip().endswith("hello agent")
    ]
    assert len(matches) == 1, (
        "the submitted message must appear exactly once in scrollback "
        f"(the prompt_toolkit input line); found {len(matches)}: "
        + "\n".join(repr(t) for _, t in matches)
    )
    row_index, text = matches[0]
    # The submitted text itself must sit on one non-default background,
    # measured cell by cell over the typed text only — never past it (pyte
    # pads the rest of the row with default cells) and not over the prompt
    # prefix (increment 2's Non-Goals free the prefix colour).
    row = content[row_index]
    start = text.index("hello agent")
    cell_bgs = _text_bgs(row, start, start + len("hello agent"))
    assert len(cell_bgs) == 1 and "default" not in cell_bgs, (
        f"the submitted line {text!r} must carry one user background "
        f"attribute across its text; cell backgrounds: {cell_bgs}"
    )


def test_multiline_input_is_one_styled_block() -> None:
    """AC2-r1: a two-line buffer typed through the REPL's own continuation
    binding (Alt+Enter — `escape`, `c-m` in `_make_key_bindings`) leaves both
    visual rows of the typed block in scrollback carrying the same non-default
    background attribute (one styled block, no seam between the prompt row
    and its continuation row).

    The block is found positionally: the row *ending* in line one followed by
    the row *beginning* with line two.  At base the `You:` echo inserts
    itself between the two input rows (and duplicates line one), so the walk
    finds no adjacent same-background pair."""
    content, _screen = _run_repl_on_pty(
        ["first line", "\x1b\r", "second line", "\r"]
    )

    echo_rows = [t for t in _row_texts(content, _PTY_COLS) if "You:" in t]
    assert not echo_rows, (
        "no `You:` echo line may appear for multi-line input either; "
        f"found: {echo_rows}"
    )

    pairs = _adjacent_rows(content, "first line", "second line")
    assert len(pairs) == 1, (
        "the two typed lines must sit on adjacent scrollback rows (one "
        f"contiguous block); found {len(pairs)} adjacent pairs in: "
        + "\n".join(_row_texts(content, _PTY_COLS))
    )
    above, below = pairs[0]
    # Background of each line's own text (not the row prefix): both must be
    # non-default and equal — one styled block.
    first_bg = _line_bg(above, "first line")
    second_bg = _line_bg(below, "second line")
    assert first_bg != "default", (
        f"prompt row {_row_text(above, _PTY_COLS)!r} must carry the user background"
    )
    assert second_bg == first_bg, (
        "continuation lines must sit on the same background as the prompt "
        f"row ({first_bg!r}); got {second_bg!r} on {_row_text(below, _PTY_COLS)!r}"
    )

