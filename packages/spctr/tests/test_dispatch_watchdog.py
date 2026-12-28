"""spc-1140: dispatch names the busy thread when a turn times out.

AC2: on a forced timeout, the log carries a thread-CPU table showing the
     spinner.
AC3: a normal (non-hanging) dispatch writes the identical envelope shape
     and exit codes.

spctr-94: the repeating faulthandler dump that shipped with spc-1140 is
gone, because it crashed the process when it fired on a busy interpreter.

No test here makes a model call: the "turn" is a fake agent whose awaited
turn either finishes at once or never resolves, plus a real CPU-spinning
thread. The subprocess tests drive the real CLI end-to-end with
``spctr.dispatch.Agent`` replaced by a test stub imported at interpreter
startup; the in-process tests cover the CPU-table helpers directly.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


from spctr.cli import resolve_config
from spctr.dispatch import (
    DispatchEnvelope,
    STATUS_EXIT_CODES,
    _thread_cpu_snapshots,
    _thread_cpu_table,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# AC2: forced timeout logs a thread-CPU table naming the spinner
# ---------------------------------------------------------------------------


def test_ac2_forced_timeout_logs_thread_cpu_table(tmp_path, monkeypatch):
    """A turn that never resolves while a dedicated thread spins must
    produce a thread-CPU table in the dispatch log on timeout, and the
    spinning thread must appear in it by OS tid with a positive utime
    delta.

    _dispatch_async drives a stub whose turn never returns while a named
    spinner thread burns CPU; the table row for the spinner's
    ``native_id`` must show real utime growth. Logging goes through a
    real FileHandler at the SPCTR_DISPATCH_LOG path (the incident's
    log-writing path). No model call.
    """
    import logging

    from spctr import dispatch

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_file = log_dir / "spctr-dispatch.log"
    monkeypatch.setenv("SPCTR_DISPATCH_LOG", str(log_file))

    stop = threading.Event()

    def _spin():
        while not stop.is_set():
            _ = sum(range(20000))

    spinner = threading.Thread(target=_spin, name="spc1140ac2spin")
    spinner.start()

    # Patch the turn body: the real Agent/SingleShotInterface machinery
    # is not under test here — only the timeout post-mortem around it.
    class _StubAgent:
        def __init__(self, config, session_id=None, tracer=None):
            pass

        async def initialize(self):
            pass

        async def aclose(self):
            pass

        async def handle_user_message(self, text):
            # The turn never resolves before the 1.5 s timeout.
            await asyncio.Event().wait()

    class _StubInterface:
        name = "single_shot"

        def __init__(self, prompt=None):
            pass

        async def start(self, agent):
            pass

        async def stop(self):
            pass

    # The real _dispatch_async reads Agent/SingleShotInterface as module
    # globals; patch them for this test only (monkeypatch restores the
    # originals at teardown).
    monkeypatch.setattr(dispatch, "Agent", _StubAgent)
    monkeypatch.setattr(dispatch, "SingleShotInterface", _StubInterface)

    # Log to the SPCTR_DISPATCH_LOG file (the incident's path) with a
    # bare formatter: the multi-line table must land there verbatim.
    handler = logging.FileHandler(log_file)
    handler.setFormatter(logging.Formatter("%(message)s"))
    dispatch_logger = logging.getLogger("spctr.dispatch")
    dispatch_logger.addHandler(handler)
    try:
        envelope = asyncio.run(
            dispatch._dispatch_async(
                None, "ac2-fake", "spin", "ac2-session", 1.5
            )
        )
    finally:
        stop.set()
        spinner.join(timeout=5)
        dispatch_logger.removeHandler(handler)
        handler.close()

    assert envelope.status == "timeout"
    assert envelope.exit_code == STATUS_EXIT_CODES["timeout"]

    log_text = log_file.read_text(encoding="utf-8", errors="replace")
    table_marker = "thread CPU over the timed-out turn"
    assert table_marker in log_text, (
        f"no thread-CPU table in the dispatch log:\n{log_text[-3000:]}"
    )
    # The spinner's row (label "tid comm") must show a POSITIVE d-utime,
    # pinned to the spinner's own OS thread id.
    rows = _parse_table_rows(log_text[log_text.index(table_marker):])
    spinner_rows = [r for r in rows if r[0].startswith(f"{spinner.native_id} ")]
    assert spinner_rows, (
        f"spinner tid {spinner.native_id} missing from the table:\n"
        f"{log_text[table_marker and log_text.index(table_marker):]}"
    )
    assert spinner_rows[0][1] > 0, (
        f"spinner's d-utime is not positive: {spinner_rows[0]!r}"
    )


def test_thread_cpu_table_shows_delta_and_cpu_share():
    """The table formats per-thread deltas and a cpu% column; a thread
    that burned 100 ticks of 2 s wall time at 100 Hz shows 50.0%."""
    hz = 100
    before = {"1 main": (10, 5), "2 worker": (0, 0)}
    after = {"1 main": (10, 5), "2 worker": (100, 0)}
    table = _thread_cpu_table(before, after, elapsed_s=2.0, hertz=hz)
    lines = table.splitlines()
    header = lines[0].split()
    assert header == ["thread", "d-utime", "d-stime", "cpu%"]
    rows = {l.split()[0]: l.split() for l in lines[1:]}
    assert rows["2"] == ["2", "worker", "100", "0", "50.0%"]
    assert rows["1"] == ["1", "main", "0", "0", "0.0%"]
    # elapsed_s=0 must not raise (same-second timeout): shares fall to 0.
    table0 = _thread_cpu_table(before, after, elapsed_s=0.0, hertz=hz)
    assert "0.0%" in table0


def test_thread_cpu_snapshots_degrades_quiet_without_proc(monkeypatch):
    """Where /proc is absent, _thread_cpu_snapshots returns {} — it must
    not raise, because the timeout post-mortem is logged before the
    envelope goes out and must never crash the turn."""
    import pathlib

    import spctr.dispatch as d

    def _no_proc(_self):
        raise OSError("no /proc here")

    monkeypatch.setattr(pathlib.Path, "iterdir", _no_proc, raising=False)
    assert d._thread_cpu_snapshots() == {}


def test_thread_cpu_snapshots_reads_real_deltas():
    """Grounding: on this Linux container the snapshots are keyed
    "tid comm" (the kernel thread name, set at birth from the executable
    name) and a pure-Python spin on a thread raises that thread's utime
    delta — the table's spinner evidence is real."""
    stop = threading.Event()

    def _spin():
        while not stop.is_set():
            _ = sum(range(1000))

    # Snapshot AFTER the spinner is born so its tid is in the baseline:
    # the assertion is about utime growth, not thread existence.
    thread = threading.Thread(target=_spin, name="spc1140snapspin")
    thread.start()
    time.sleep(0.05)
    before = _thread_cpu_snapshots()
    assert before, "expected /proc/self/task to be readable on Linux"
    spinner_key = next(
        (k for k in before if k.split(maxsplit=1)[0] == str(thread.native_id)),
        None,
    )
    assert spinner_key is not None, (
        f"spinner tid {thread.native_id} missing from snapshots: {sorted(before)}"
    )
    tid, comm = spinner_key.split(maxsplit=1)
    assert tid.isdigit() and comm  # "tid comm" shape
    time.sleep(0.4)
    after = _thread_cpu_snapshots()
    stop.set()
    thread.join(timeout=5)
    assert set(after) >= set(before)
    assert spinner_key in after
    assert after[spinner_key][0] - before[spinner_key][0] > 0, (
        f"pure-Python spin did not raise the thread's utime: "
        f"before={before[spinner_key]} after={after[spinner_key]}"
    )


# ---------------------------------------------------------------------------
# AC3 + AC2 (end-to-end): real CLI subprocess, stubbed turn
# ---------------------------------------------------------------------------


# A startup stub (imported via `python -m sitecustomize` before spctr)
# that replaces the Agent class dispatch builds. The turn either finishes
# at once (AC3) or never resolves (AC2 e2e); a pure-Python spinner
# sibling keeps the interpreter fully busy, like the incident.
_STUB_AGENT_TEMPLATE = """
import asyncio
import os
import threading

import spctr.dispatch as d

_spin_stop = threading.Event()


def _spin():
    while not _spin_stop.is_set():
        _ = sum(range(1000))


class _StubAgent:
    def __init__(self, config, session_id=None, tracer=None):
        self._spinner = threading.Thread(target=_spin)
        self._spinner.start()

    async def initialize(self):
        pass

    async def aclose(self):
        _spin_stop.set()
        self._spinner.join(timeout=5)

    async def handle_user_message(self, text):
        if os.environ.get("SPCTR_TEST_TURN_TIMEOUT") == "1":
            # The turn never resolves: the --timeout must fire anyway.
            await asyncio.Event().wait()
        await asyncio.sleep(0.05)
        from types import SimpleNamespace
        return SimpleNamespace(text="VERDICT: DONE")

    def set_run_context(self, ctx):
        # SingleShotInterface.start() calls this on the agent; the stub
        # accepts and ignores it.
        pass


d.Agent = _StubAgent
"""


def _stub_env(home: Path, workdir: Path, **extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SR2_HOME", "SR2_ACTIVE_MODEL_FILE", "SPCTR_MEMORY_DSN")
    }
    env["SR2_HOME"] = str(home)
    stub_dir = workdir / "stub"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "sitecustomize.py").write_text(
        _STUB_AGENT_TEMPLATE, encoding="utf-8"
    )
    # The site module imports sitecustomize from sys.path at startup,
    # before __main__ — putting the stub dir first replaces Agent before
    # dispatch.run_dispatch runs, exactly once per process.
    env["PYTHONPATH"] = str(stub_dir)
    env.update(extra)
    return env


def _write_isolated_home(workdir: Path) -> Path:
    """Isolated SR2_HOME + a minimal agent yaml (the stub never touches
    the model; resolve_config still needs a valid-looking agent config)."""
    home = workdir / "sr2-home"
    agents = home / "agents"
    agents.mkdir(parents=True)
    (agents / "watchdog.yaml").write_text(
        """
agent:
  name: watchdog
  default_skills: false
  tools: []
  skills: []
  skills_dirs: []
  mcp_servers: []

models:
  default:
    model: fake-model
    base_url: http://127.0.0.1:1/v1
    api_key: dummy

active_model: default
provenance_store_path: ""

pipeline:
  token_budget: 8192
  max_tool_iterations: 2
  layers:
    - name: system
      target: system
      resolvers:
        - type: static
          config:
            text: "stub"
    - name: tools
      target: tools
      resolvers: []
      tool_providers: []
    - name: conversation
      target: messages
      resolvers:
        - type: session
        - type: input
""",
        encoding="utf-8",
    )
    return home


def _child_cli() -> list[str]:
    return [sys.executable, "-m", "spctr.cli", "dispatch"]


def test_ac3_cli_stubbed_turn_envelope_and_no_thread_dump(tmp_path):
    """AC3: a clean (non-hanging) dispatch through the real CLI writes the
    identical envelope shape and exit code (done/0).

    spctr-94: it writes no thread dump, even with the retired interval
    variable still set in the environment.
    """
    home = _write_isolated_home(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_file = log_dir / "spctr-dispatch.log"
    out_file = tmp_path / "result.json"

    env = _stub_env(
        home,
        tmp_path,
        SPCTR_DISPATCH_LOG=str(log_file),
        SPCTR_DISPATCH_HANG_DUMP_INTERVAL="0.01",
    )

    proc = subprocess.run(
        _child_cli()
        + [
            "--agent", "watchdog",
            "--agents-dir", str(home / "agents"),
            "--prompt", "hello",
            "--out", str(out_file),
            "--timeout", "10",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=60,
    )
    assert proc.returncode == STATUS_EXIT_CODES["done"], (
        f"exit {proc.returncode}\nstdout: {proc.stdout[-2000:]}\n"
        f"stderr: {proc.stderr[-2000:]}"
    )

    # AC3: identical envelope shape — the exact field set of
    # DispatchEnvelope — and the done status/exit code.
    envelope = json.loads(out_file.read_text(encoding="utf-8"))
    expected_fields = set(
        DispatchEnvelope(
            agent="", session_id="", status="", exit_code=0,
            duration_s=0.0, message="",
        ).__dict__
    )
    assert set(envelope) == expected_fields, (
        f"envelope shape changed: got {sorted(envelope)}, "
        f"expected {sorted(expected_fields)}"
    )
    assert envelope["status"] == "done"
    assert envelope["exit_code"] == STATUS_EXIT_CODES["done"]
    assert envelope["agent"] == "watchdog"
    assert envelope["message"] == "VERDICT: DONE"
    # stdout stays clean with --out (existing contract).
    assert proc.stdout.strip() == ""

    assert list(log_dir.glob("*.hang-dumps")) == []


def test_ac2_cli_forced_timeout_envelope_table_and_log_order(tmp_path):
    """AC2 (end-to-end): with SPCTR_TEST_TURN_TIMEOUT=1 the stubbed turn
    never resolves; the turn timeout fires, the dispatch log carries the
    thread-CPU table naming the spinning thread, and the envelope is
    timeout/4. The table is also a regression guard for the log being
    flushed before the process exits.

    No model call: the stubbed Agent never touches the network.
    """
    home = _write_isolated_home(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_file = log_dir / "spctr-dispatch.log"
    out_file = tmp_path / "result.json"

    env = _stub_env(
        home,
        tmp_path,
        SPCTR_DISPATCH_LOG=str(log_file),
        SPCTR_TEST_TURN_TIMEOUT="1",
    )

    proc = subprocess.run(
        _child_cli()
        + [
            "--agent", "watchdog",
            "--agents-dir", str(home / "agents"),
            "--prompt", "hang",
            "--out", str(out_file),
            "--timeout", "3",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=60,
    )
    assert proc.returncode == STATUS_EXIT_CODES["timeout"], (
        f"exit {proc.returncode}\nstdout: {proc.stdout[-2000:]}\n"
        f"stderr: {proc.stderr[-2000:]}"
    )
    envelope = json.loads(out_file.read_text(encoding="utf-8"))
    assert envelope["status"] == "timeout"
    assert envelope["exit_code"] == STATUS_EXIT_CODES["timeout"]

    log_text = log_file.read_text(encoding="utf-8", errors="replace")
    assert "dispatch: turn timed out after 3s" in log_text, (
        f"timeout line missing:\n{log_text[-3000:]}"
    )
    assert "thread CPU over the timed-out turn" in log_text, (
        f"no thread-CPU table in the dispatch log:\n{log_text[-3000:]}"
    )
    # Row shape: "<tid> <comm> <d-utime> <d-stime> <cpu%>" (the table
    # header precedes it). Every row parses; at least one thread burned
    # >= 1.5 CPU-seconds of the 3 s turn — the spinner, not idle work.
    table_start = log_text.index("thread CPU over the timed-out turn")
    rows = _parse_table_rows(log_text[table_start:])
    assert len(rows) >= 2, f"expected multiple thread rows in:\n{log_text[table_start:]}"
    hz = os.sysconf("SC_CLK_TCK")
    assert any(
        d_utime + d_stime >= hz * 1.5 for _label, d_utime, d_stime in rows
    ), f"no thread burned >= 1.5 CPU-seconds during the 3s turn:\n{log_text[table_start:]}"


def _parse_table_rows(text: str) -> list[tuple[str, int, int]]:
    """Data rows of the thread-CPU table: (label, d_utime, d_stime)."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5 or not parts[0].isdigit() or not parts[2].isdigit():
            continue  # header, timestamp continuation, or non-row line
        rows.append((f"{parts[0]} {parts[1]}", int(parts[2]), int(parts[3])))
    return rows


def test_config_with_retired_dispatch_block_still_loads(tmp_path):
    """spctr-94: deployed configs still carry ``dispatch:
    hang_dump_interval_s``; it is ignored, never a config error."""
    home = _write_isolated_home(tmp_path)
    agent_file = home / "agents" / "watchdog.yaml"
    agent_file.write_text(
        agent_file.read_text(encoding="utf-8")
        + "\ndispatch:\n  hang_dump_interval_s: 86400\n",
        encoding="utf-8",
    )
    config = resolve_config(agent_file, cwd=tmp_path, env={"SR2_HOME": str(home)})
    assert config.agent.name == "watchdog"
