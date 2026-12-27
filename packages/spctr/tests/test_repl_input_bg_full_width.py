"""spctr-112: the prompt input area carries the user background across its
FULL row width — trailing empty cells included — while typing, across
multi-line buffers, and across in-flight prompt_toolkit redraws.

Case table (bead spctr-112, orchestrator-constructed):

* r1 | AC1 | type a short single-line input into the real REPL prompt over a
             PTY (pyte screen replay), inspecting cell background attributes
             mid-typing -> every cell of the input row, including trailing
             empty cells out to the terminal width, carries PROMPT_INPUT_BG
             (bg:#656565) from the first keystroke.  journey (pty).
* r2 | AC2 | submit a multi-line input (Shift+Enter inserts a newline) over a
             PTY, inspecting each input row -> every input row gets the
             full-width background, not only rows holding text.  The scenario
             is driven by each real newline encoding the REPL maps: Alt+Enter
             (`\\x1b\\r`), xterm modifyOtherKeys=2 (`\\x1b[27;2;13~`) and
             kitty/CSI-u (`\\x1b[13;2u`).  journey (pty).
* r3 | AC3 | in-flight prompt_toolkit redraws while the prompt is active:
             terminal resize, and async output rendered while the prompt is
             active -> the input rows keep the full-width background across
             redraws.  journey.
* r4 | AC4 | run the frozen suites test_repl_message_style.py and
             test_repl_pty.py unchanged at head -> every existing row passes
             unchanged; the persisted user-message row is untouched.
             regression, no new test row (enforced by running them).
* r5 | AC5 | run the REPL prompt with NO_COLOR set over a PTY, inspecting the
             input area -> truly style-free: no background emitted on the
             input area at all.  journey.

Why a PTY: the defect lives in prompt_toolkit's own renderer (the default
token style paints only the cells that hold characters; the trailing cells of
the input row keep the terminal default), so the assertion must read what the
terminal emulator actually shows, cell by cell, not a style dict.

Harness: the child runs the production ``REPLInterface().run`` loop with the
real ``_make_prompt_session`` — nothing in spctr is patched, so
prompt_toolkit's own rendering is under test.  The only seams are the agent
(a scripted fake that yields one reply) and the history file (a temp HOME, so
the real ``FileHistory`` never touches ``~/.spctr``).  Keystrokes are written
to the PTY master exactly as a keyboard would; output is replayed through
pyte.

Background pinning: prompt_toolkit quantizes ``bg:#656565`` to the colour
depth ``TERM`` advertises (``xterm-256color`` -> ``48;5;241`` -> pyte reports
``626262``), so the tests do not hard-code the SGR.  They pin the *resolved*
input background — the background pyte reports over the typed text cells of
the input row — and require every cell of the row, text and trailing empty
cells alike, to carry exactly that background.  The typed text is what makes
the row identifiable; the trailing cells are what AC1-AC3 pin.
"""
from __future__ import annotations

import fcntl
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time

import pytest

pyte = pytest.importorskip("pyte")

_PTY_COLS = 80
_PTY_ROWS = 24

# SGR background selectors (38/48 ;5 ;2 and the 40-49 / 100-107 ranges).
_BG_SGR = re.compile(rb"\x1b\[[0-9;]*(?:48|4[0-9]|10[0-7])(?:;[0-9]+)*m")


def _src_dir() -> str:
    """The repo's src/ directory, so the child imports the working tree."""
    import spctr

    return os.path.dirname(os.path.dirname(os.path.abspath(spctr.__file__)))


# ---------------------------------------------------------------------------
# Child: the production run loop, real PromptSession, scripted fake agent.
# ---------------------------------------------------------------------------

_RUNLOOP_CHILD = '''\
import asyncio, os, sys
sys.path[:0] = {path!r}

# History lands in a temp HOME: the REAL FileHistory never touches the
# developer's ~/.spctr, and history recall cannot shadow the typed input.
os.environ["HOME"] = {home!r}

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces.repl import REPLInterface

# Async output rendered while the prompt is active (AC3).  When ASYNC_EVERY
# is 0 the task is not started at all.
ASYNC_EVERY = {async_every!r}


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
    iface = REPLInterface()
    if ASYNC_EVERY:
        async def _printer():
            n = 0
            while True:
                await asyncio.sleep(ASYNC_EVERY)
                n += 1
                iface.console.print(f"ASYNC-OUTPUT {{n}}")

        asyncio.create_task(_printer())
    await iface.run(FakeAgent())
    sys.stderr.write("RUNLOOP-DONE\\n")
    sys.stderr.flush()
    await asyncio.sleep(0.3)   # let the tty drain before exit


asyncio.run(_main())
'''


class _ReplPty:
    """One real REPL session on a PTY, replayed through pyte.

    The child runs the production ``REPLInterface.run`` loop whose real
    ``_make_prompt_session``/PromptSession renders the input area; the test
    writes raw keystrokes to the PTY master and reads the emulator's cells.
    """

    def __init__(
        self,
        cols: int = _PTY_COLS,
        rows: int = _PTY_ROWS,
        *,
        async_every: float = 0.0,
        no_color: bool = False,
    ) -> None:
        self.cols, self.rows = cols, rows
        self._home = tempfile.TemporaryDirectory(prefix="spctr-112-pty-home-")
        script = _RUNLOOP_CHILD.format(
            path=[_src_dir()], home=self._home.name, async_every=async_every
        )
        self.master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

        env = dict(
            os.environ,
            TERM="xterm-256color",
            COLUMNS=str(cols),
            LINES=str(rows),
            PROMPT_TOOLKIT_NO_CPR="1",
        )
        env.pop("NO_COLOR", None)
        if no_color:
            env["NO_COLOR"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", script],
            stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
        )
        os.close(slave)

        self.screen = pyte.HistoryScreen(cols, rows, history=4000, ratio=1.0)
        self.stream = pyte.ByteStream(self.screen)
        self.raw = bytearray()

    # -- io ---------------------------------------------------------------

    def pump(self, seconds: float = 0.4) -> None:
        """Drain the PTY into the pyte screen for *seconds*."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ready, _, _ = select.select([self.master], [], [], 0.05)
            if ready:
                try:
                    data = os.read(self.master, 65536)
                except OSError:
                    return
                if not data:
                    return
                self.raw += data
                self.stream.feed(data)

    def send(self, data) -> None:
        os.write(self.master, data if isinstance(data, bytes) else data.encode())

    def wait_for(self, predicate, timeout: float = 20.0, what: str = "condition") -> None:
        """Pump until *predicate()* is true, else fail with the screen dump."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump(0.2)
            if predicate():
                return
        pytest.fail(f"timed out waiting for {what}:\n{self.dump()}")

    def resize(self, cols: int, rows: int) -> None:
        """Resize the PTY and deliver SIGWINCH, as a terminal resize does."""
        self.cols, self.rows = cols, rows
        fcntl.ioctl(
            self.master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0)
        )
        os.kill(self.proc.pid, signal.SIGWINCH)
        self.screen.resize(rows, cols)

    def close(self) -> None:
        """End the session via the run loop's own /quit and reap the child."""
        try:
            self.send("/quit\r")
            self.pump(2.0)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=30)
            os.close(self.master)
            self._home.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- screen inspection -------------------------------------------------

    def screen_rows(self):
        """(y, text, [bg per cell]) for every visible screen row."""
        out = []
        for y in range(self.screen.lines):
            row = self.screen.buffer[y]
            text = "".join(row[x].data for x in range(self.screen.columns)).rstrip()
            bgs = [row[x].bg for x in range(self.screen.columns)]
            out.append((y, text, bgs))
        return out

    def dump(self) -> str:
        lines = [f"screen {self.screen.columns}x{self.screen.lines}:"]
        for y, text, bgs in self.screen_rows():
            styled = any(b != "default" for b in bgs)
            if not text and not styled:
                continue
            lines.append(f"  row {y:2d} text={text!r} bgs={bgs!r}")
        return "\n".join(lines)

    def input_row(self, needle: str):
        """The visible row whose text contains *needle*; (y, text, bgs).

        The typed text anchors the row: it is the prompt_toolkit input line,
        and the assertion then covers every cell of that row — including the
        trailing empty cells out to the terminal width.
        """
        matches = [(y, t, b) for y, t, b in self.screen_rows() if needle in t]
        assert len(matches) == 1, (
            f"expected exactly one visible row containing {needle!r}; "
            f"found {len(matches)}:\n{self.dump()}"
        )
        return matches[0]

    def input_bg(self, needle: str) -> str:
        """The background the typed text itself carries on its input row."""
        _y, text, bgs = self.input_row(needle)
        start = text.index(needle)
        cell_bgs = set(bgs[start:start + len(needle)])
        assert len(cell_bgs) == 1, (
            f"the typed text {needle!r} must sit on one background; got {cell_bgs}\n"
            f"{self.dump()}"
        )
        return next(iter(cell_bgs))

    def input_block(self, first_y: int, last_y: int):
        """Every visible cell of the input block from *first_y* to *last_y*."""
        return [
            (y, self.screen.buffer[y][x].bg)
            for y in range(first_y, last_y + 1)
            for x in range(self.screen.columns)
        ]

    def assert_input_block_bg(self, first_y: int, last_y: int, bg: str, what: str) -> None:
        """Every cell in the input block, including its wrapped cursor row."""
        cells = self.input_block(first_y, last_y)
        bad = [
            (y, x)
            for y in range(first_y, last_y + 1)
            for x in range(self.screen.columns)
            if self.screen.buffer[y][x].bg != bg
        ]
        assert not bad, (
            f"{what}: every cell of input rows {first_y}..{last_y} must carry "
            f"background {bg!r}, including the wrapped cursor row and all "
            f"trailing cells; bad cells {bad[:10]} out of {len(cells)}\n{self.dump()}"
        )

    def assert_full_width_bg(self, needle: str, bg: str, what: str) -> None:
        """Every cell of the input row carrying *needle* is *bg*, to the width.

        This is the AC1/AC2/AC3 assertion: the row is not just styled over
        its text — the trailing empty cells out to the terminal width carry
        the same background, so the grey block reads exactly like the
        persisted user-message row.
        """
        y, text, bgs = self.input_row(needle)
        bad = [x for x, b in enumerate(bgs) if b != bg]
        assert not bad, (
            f"{what}: input row {y} ({text!r}) must carry background {bg!r} on "
            f"EVERY cell out to the terminal width ({len(bgs)} cells); cells "
            f"{bad[:10]}{'...' if len(bad) > 10 else ''} do not "
            f"(backgrounds: {sorted(set(bgs))!r})\n{self.dump()}"
        )


# ---------------------------------------------------------------------------
# r1 / AC1 — full-width input background from the first keystroke
# ---------------------------------------------------------------------------


def test_ac1_r1_every_cell_of_input_row_bg_from_first_keystroke() -> None:
    """AC1-r1: type a short single-line input into the real REPL prompt over a
    PTY; mid-typing, every cell of the input row — including the trailing
    empty cells out to the terminal width — carries the input background
    from the FIRST keystroke.

    At base only the typed text cells carry the background (prompt_toolkit
    styles the characters, not the row), so the trailing-cell assertion fails.
    """
    with _ReplPty() as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt",
        )
        # First keystroke: one character is enough to be "typing".
        s.send("z")
        s.wait_for(
            lambda: any(t.startswith("> z") for _y, t, _b in s.screen_rows()),
            what="the first typed character to render",
        )
        s.pump(0.5)
        bg = s.input_bg("z")
        assert bg != "default", (
            f"the typed text must carry the input background, got {bg!r}\n{s.dump()}"
        )
        s.assert_full_width_bg("z", bg, "AC1: from the first keystroke")

        # A second character keeps the whole row on the same background.
        s.send("q")
        s.wait_for(
            lambda: any(t.startswith("> zq") for _y, t, _b in s.screen_rows()),
            what="the second typed character to render",
        )
        s.pump(0.5)
        s.assert_full_width_bg("zq", bg, "AC1: after typing more")


# ---------------------------------------------------------------------------
# r2 / AC2 — every input row of a multi-line buffer gets the full width
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "newline",
    [
        pytest.param("\x1b\r", id="alt-enter"),
        pytest.param("\x1b[27;2;13~", id="shift-enter-xterm-modifyOtherKeys"),
        pytest.param("\x1b[13;2u", id="shift-enter-kitty-csi-u"),
    ],
)
def test_ac2_r1_every_multiline_input_row_full_width_bg(newline: str) -> None:
    """AC2-r1: a multi-line input (Shift+Enter inserts a newline) over a PTY;
    every input row gets the full-width background, not only rows holding
    text.

    Each parameter drives the multi-line scenario with one real newline
    encoding the production REPL maps to "insert newline":

    * Alt+Enter (`escape`, `c-m`) — what most terminals send;
    * `\\x1b[27;2;13~` (xterm modifyOtherKeys=2) and `\\x1b[13;2u`
      (kitty / CSI-u keyboard protocol) — the two encodings the production
      ``_SHIFT_ENTER_SEQUENCES`` in ``spctr.interfaces.repl`` re-points at
      ``Keys.ControlJ`` so the newline binding can claim them.  Shift+Enter
      has no encoding of its own in a default terminal (it sends the same
      "\\r" as Enter), so these modifier-carrying sequences are how a real
      terminal delivers it.

    Both visual rows of the typed block are inspected, row by row, cell by
    cell out to the terminal width, for every encoding.
    """
    with _ReplPty() as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt",
        )
        s.send("first line")
        s.wait_for(
            lambda: any("first line" in t for _y, t, _b in s.screen_rows()),
            what="the first input line to render",
        )
        s.send(newline)  # inserts a newline (Shift+Enter / Alt+Enter encoding)
        s.pump(0.6)
        s.send("second line")
        s.wait_for(
            lambda: any("second line" in t for _y, t, _b in s.screen_rows()),
            what="the continuation input line to render",
        )
        s.pump(0.5)

        first_bg = s.input_bg("first line")
        second_bg = s.input_bg("second line")
        assert first_bg != "default" and second_bg != "default", (
            f"both input rows must carry a background; got {first_bg!r} and "
            f"{second_bg!r}\n{s.dump()}"
        )
        # One styled block: the continuation row shares the prompt row's
        # background (the spctr-34 pin), and now each row is full width.
        assert second_bg == first_bg, (
            f"the continuation row must share the input background "
            f"({first_bg!r}), got {second_bg!r}\n{s.dump()}"
        )
        s.assert_full_width_bg("first line", first_bg, "AC2: prompt row")
        s.assert_full_width_bg("second line", second_bg, "AC2: continuation row")

        # The multi-line buffer is submitted, not abandoned: the run loop
        # receives it as one message (the fake agent answers once).
        s.send("\r")
        s.wait_for(
            lambda: any("reply body" in t for _y, t, _b in s.screen_rows()),
            what="the agent reply to the submitted multi-line message",
        )


# ---------------------------------------------------------------------------
# r3 / AC3 — in-flight redraws keep the full-width background
# ---------------------------------------------------------------------------


def test_ac3_r1_resize_keeps_full_width_input_bg() -> None:
    """AC3-r1 (resize): a terminal resize while the prompt is active repaints
    the input rows; they keep the full-width background across the redraw.
    """
    with _ReplPty() as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt",
        )
        s.send("abc")
        s.wait_for(
            lambda: any(t.startswith("> abc") for _y, t, _b in s.screen_rows()),
            what="the typed text to render",
        )
        s.pump(0.5)
        bg = s.input_bg("abc")
        s.assert_full_width_bg("abc", bg, "AC3: before resize")

        s.resize(100, 30)
        s.pump(1.5)
        assert s.screen.columns == 100, "the emulator must follow the resize"
        s.assert_full_width_bg("abc", bg, "AC3: after resize to 100x30")

        # Typing after the resize redraws again; the row stays full width at
        # the new width.
        s.send("d")
        s.wait_for(
            lambda: any(t.startswith("> abcd") for _y, t, _b in s.screen_rows()),
            what="typing after the resize",
        )
        s.pump(0.5)
        s.assert_full_width_bg("abcd", bg, "AC3: typing after resize")


def test_ac3_r2_async_output_redraw_keeps_full_width_input_bg() -> None:
    """AC3-r1 (async output): Rich output printed while the prompt is active
    forces prompt_toolkit redraws; the input row keeps its full-width
    background across them.

    The child prints one line every 0.4s through the REPL's own Rich console
    while the prompt waits for input.  Between prints the input row must be
    fully painted, not just over the typed text.
    """
    with _ReplPty(async_every=0.4) as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt",
        )
        s.send("abc")
        s.wait_for(
            lambda: any(t.startswith("> abc") for _y, t, _b in s.screen_rows()),
            what="the typed text to render",
        )
        # Let several async prints land while the prompt is active.
        s.wait_for(
            lambda: sum("ASYNC-OUTPUT" in t for _y, t, _b in s.screen_rows()) >= 3,
            what="async output lines while the prompt is active",
        )
        s.pump(0.5)
        bg = s.input_bg("abc")
        s.assert_full_width_bg("abc", bg, "AC3: with async output while prompting")


# ---------------------------------------------------------------------------
# r5 / AC5 — NO_COLOR stays truly style-free
# ---------------------------------------------------------------------------


def test_ac5_r1_no_color_input_area_emits_no_background() -> None:
    """AC5-r1: with NO_COLOR set, the REPL prompt over a PTY emits no
    background on the input area at all — no SGR background selector anywhere
    in the byte stream, and no non-default background cell on the input row.
    """
    with _ReplPty(no_color=True) as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt under NO_COLOR",
        )
        s.send("hello")
        s.wait_for(
            lambda: any(t.startswith("> hello") for _y, t, _b in s.screen_rows()),
            what="the typed text under NO_COLOR",
        )
        s.pump(0.5)

        _y, _text, bgs = s.input_row("hello")
        assert set(bgs) == {"default"}, (
            f"NO_COLOR must leave every input-area cell on the terminal "
            f"default background; got {sorted(set(bgs))!r}\n{s.dump()}"
        )

        bg_sgrs = _BG_SGR.findall(bytes(s.raw))
        assert not bg_sgrs, (
            f"NO_COLOR must emit no background SGR at all on the input area; "
            f"found {bg_sgrs[:5]!r} in the raw byte stream"
        )


# ---------------------------------------------------------------------------
# G n=4 exact-fill boundary — AC1 and AC2 on a real PTY
# ---------------------------------------------------------------------------


def _assert_exact_fill_input_block(s: _ReplPty, n_chars: int, what: str) -> None:
    """Paint every cell of the input block at an exact text-width multiple."""
    row_capacity = s.screen.columns - 2  # two cells for the prompt prefix
    assert n_chars > 0 and n_chars % row_capacity == 0
    first_y = next(
        y for y, text, _bgs in s.screen_rows() if text.startswith("> ")
    )
    # The first typed cell pins the resolved input background.  The cursor
    # marks the end of the input block, including its wrapped cursor row.
    bg = s.screen.buffer[first_y][2].bg
    assert bg != "default"
    last_y = s.screen.cursor.y
    expected_last_y = first_y + n_chars // row_capacity
    assert last_y == expected_last_y, (
        f"the exact-fill text must wrap its cursor space onto visual row "
        f"{expected_last_y}; cursor is on row {last_y}\n{s.dump()}"
    )
    s.assert_input_block_bg(first_y, last_y, bg, what)


@pytest.mark.parametrize("wraps", [1, 2], ids=["one-row", "two-full-rows"])
def test_ac1_exact_fill_every_input_row_cell_full_width_bg(wraps: int) -> None:
    """AC1: at n = wraps * row_capacity, every input-block cell is painted.

    The final, otherwise empty visual row holds only the wrapped cursor
    space.  It and every trailing cell out to the terminal width must carry
    the input background, not the terminal default.  ``wraps=2`` covers the
    second full visual row and its wrapped cursor row (AC2's every-row
    requirement for a wrapping input as well as AC1).
    """
    with _ReplPty(cols=_PTY_COLS, rows=_PTY_ROWS) as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt",
        )
        row_capacity = s.screen.columns - 2
        n_chars = wraps * row_capacity
        s.send("a" * n_chars)
        s.wait_for(
            lambda: any(t.count("a") >= 10 for _y, t, _b in s.screen_rows()),
            what=f"{n_chars} typed characters to render",
        )
        s.pump(1.0)
        _assert_exact_fill_input_block(s, n_chars, "AC1/AC2: exact fill")


# ---------------------------------------------------------------------------
# G n=4 exact-fill boundary — AC3 on resize
# ---------------------------------------------------------------------------


def test_ac3_resize_onto_exact_fill_every_input_row_cell_full_width_bg() -> None:
    """AC3: resizing onto an exact-fill width keeps the redraw fully painted.

    Start below capacity so the initial rendering has ordinary padding.  A
    resize then makes the existing text an exact multiple of the new row
    capacity; the wrapped cursor row and all trailing cells must still carry
    the input background after the redraw.
    """
    with _ReplPty(cols=_PTY_COLS, rows=_PTY_ROWS) as s:
        s.wait_for(
            lambda: any(t.rstrip() == ">" for _y, t, _b in s.screen_rows()),
            what="the initial prompt",
        )
        old_capacity = s.screen.columns - 2
        n_chars = old_capacity - 2
        s.send("a" * n_chars)
        s.wait_for(
            lambda: any(t.count("a") >= 10 for _y, t, _b in s.screen_rows()),
            what="the typed text before resize",
        )
        s.pump(0.8)
        assert n_chars % old_capacity != 0

        new_cols = n_chars + 2
        s.resize(new_cols, _PTY_ROWS)
        s.pump(1.5)
        assert s.screen.columns == new_cols
        assert n_chars % (s.screen.columns - 2) == 0
        _assert_exact_fill_input_block(s, n_chars, "AC3: resize onto exact fill")


# ---------------------------------------------------------------------------
# r4 / AC4 — regression: the frozen suites stay green, unchanged
# ---------------------------------------------------------------------------


def test_ac4_r1_frozen_style_and_pty_suites_pass_unchanged() -> None:
    """AC4-r1: the frozen, B-approved suites
    ``test_repl_message_style.py`` and ``test_repl_pty.py`` pass unchanged at
    head — the persisted user-message row (AC1-r1, AC2-r1) and the AC5
    erase-guard scenarios are untouched by the full-width input background.

    This test runs them as a subprocess so a failure here names the frozen
    suite, not this module; it asserts on the pytest summary line.
    """
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = dict(os.environ)
    proc = subprocess.run(
        [
            sys.executable, "-m", "pytest",
            "packages/spctr/tests/test_repl_message_style.py",
            "packages/spctr/tests/test_repl_pty.py",
            "-q", "-p", "no:cacheprovider",
        ],
        cwd=root, env=env, capture_output=True, text=True, timeout=600,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, (
        "the frozen spctr-34 suites must pass unchanged (AC4); pytest said:\n" + out
    )
    assert re.search(r"\d+ passed", out), (
        f"expected a pytest pass summary from the frozen suites; got:\n{out}"
    )
