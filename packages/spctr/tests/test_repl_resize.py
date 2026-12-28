"""Tests for terminal-resize redraw in the REPL (spctr-128).

A resize mid-turn used to leave the live frame erased against stale
geometry: Rich's erase walk clears exactly the rows of the last render,
from wherever the cursor now sits, and the next redraw waited for the
next delta or the 4 fps refresh thread — leaving duplicated status bars
and stray fragments on screen.  _stream_turn now installs a SIGWINCH
handler for the Live's lifetime that re-crops the frame to the fresh
size and redraws immediately.
"""
from __future__ import annotations

import asyncio
import signal
from unittest.mock import MagicMock

import pytest
from rich.console import Console
from rich.live import Live as RealLive

from spctr.events import AgentDone, AgentTextDelta
from spctr.interfaces import repl as repl_mod
from spctr.interfaces.repl import REPLInterface


class _LineSink:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, s: str) -> int:
        self.chunks.append(s)
        return len(s)

    def flush(self) -> None:
        pass


def _make_repl(width: int = 100, height: int | None = None):
    sink = _LineSink()
    console = Console(file=sink, force_terminal=True, width=width)
    if height is not None:
        console.size = (width, height)
    return REPLInterface(console=console), sink


def _spy_live(monkeypatch) -> list:
    """Replace rich.live.Live with a recording subclass (imported in-function)."""
    updates: list = []

    class _SpyLive(RealLive):
        def __init__(self, renderable, console=None, **kwargs):
            super().__init__(renderable, console=console, **kwargs)

        def update(self, renderable, **kwargs):
            updates.append(renderable)
            return super().update(renderable, **kwargs)

    import rich.live

    monkeypatch.setattr(rich.live, "Live", _SpyLive)
    return updates


def _gated_agent(monkeypatch, text: str):
    """A mock agent whose stream pauses on a gate after the first delta.

    Returns (agent, reached, gate): the stream yields one large text delta,
    signals *reached*, then blocks on *gate* before finishing.
    """
    agent = MagicMock()
    agent.session_id = "test-session"
    agent.history = []

    reached = asyncio.Event()
    gate = asyncio.Event()

    async def _stream(_text: str):
        yield AgentTextDelta(text=text)
        reached.set()
        await gate.wait()
        yield AgentDone(tool_calls_executed=0)

    agent.stream_message = lambda _text: _stream(_text)
    return agent, reached, gate


@pytest.mark.asyncio
async def test_stream_turn_installs_and_removes_sigwinch_handler(
    make_mock_agent, monkeypatch
) -> None:
    """A SIGWINCH handler is registered on the loop for the turn and removed after.

    Registered on the *live loop* (the same add_signal_handler call pattern
    as the SIGINT handler in _run_turn); removed once the stream ends, and
    the process-level disposition is restored untouched.
    """
    loop = asyncio.get_running_loop()
    registered: dict[int, object] = {}
    removed: list[int] = []
    disposition_before = signal.getsignal(signal.SIGWINCH)

    def fake_add(sig, cb, *args):
        registered[sig] = cb

    monkeypatch.setattr(loop, "add_signal_handler", fake_add)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: removed.append(sig))

    agent = make_mock_agent(stream_events=[
        AgentTextDelta(text="Hello "),
        AgentDone(tool_calls_executed=0),
    ])
    iface, _sink = _make_repl()
    await iface._stream_turn(agent, "hi")

    assert registered.get(signal.SIGWINCH) is not None, (
        "no SIGWINCH handler was installed during the turn"
    )
    assert removed == [signal.SIGWINCH], (
        f"handler not removed exactly once after the turn: {removed}"
    )
    assert signal.getsignal(signal.SIGWINCH) is disposition_before


@pytest.mark.asyncio
async def test_sigwinch_handler_recrops_frame_to_new_geometry(
    monkeypatch,
) -> None:
    """Firing the handler after a shrink redraws a frame within the new cap.

    The row cap is baked into the queued Text at update time; re-rendering
    the stale Text at a smaller terminal would wrap it taller than the new
    cap and breach erase totality (the AC5 leak).  The handler must call
    _frame() again so the cap is recomputed against the fresh size.
    """
    updates = _spy_live(monkeypatch)
    loop = asyncio.get_running_loop()
    registered: dict[int, object] = {}
    monkeypatch.setattr(
        loop, "add_signal_handler", lambda sig, cb, *a: registered.__setitem__(sig, cb)
    )
    monkeypatch.setattr(loop, "remove_signal_handler", lambda sig: None)

    agent, reached, gate = _gated_agent(monkeypatch, "word " * 500)
    iface, sink = _make_repl(width=100, height=30)

    task = asyncio.create_task(iface._stream_turn(agent, "hi"))
    await asyncio.wait_for(reached.wait(), 5)

    # Shrink the terminal, then deliver what SIGWINCH would.
    iface.console.size = (100, 12)
    handler = registered.get(signal.SIGWINCH)
    assert callable(handler), "no SIGWINCH handler registered at the gate"
    handler()

    gate.set()
    await asyncio.wait_for(task, 5)

    # Pre-shrink, 2500 chars at width 100 wraps past any small cap; the
    # handler-time update must fit the new cap (max(3, 12 - 4) = 8 rows).
    fits_new_cap = [
        u for u in updates
        if getattr(u, "plain", "") and len(u.plain.splitlines()) <= 8
    ]
    assert fits_new_cap, (
        "no update payload was re-cropped to the shrunk terminal; "
        f"payload row counts: {[len(getattr(u, 'plain', '').splitlines()) for u in updates]}"
    )
    assert any("word" in u.plain for u in fits_new_cap)

    # The full reply is still committed once, after the frame.
    committed = "".join(sink.chunks)
    assert "word" in committed


@pytest.mark.asyncio
async def test_stream_turn_completes_when_sigwinch_uninstallable(
    make_mock_agent, monkeypatch
) -> None:
    """Where the loop refuses the handler (Windows), the turn still streams."""
    loop = asyncio.get_running_loop()

    def refuse(sig, cb, *args):
        raise NotImplementedError("posix-only")

    monkeypatch.setattr(loop, "add_signal_handler", refuse)

    agent = make_mock_agent(stream_events=[
        AgentTextDelta(text="Hello "),
        AgentDone(tool_calls_executed=0),
    ])
    iface, sink = _make_repl()
    await iface._stream_turn(agent, "hi")

    assert "Hello" in "".join(sink.chunks)
