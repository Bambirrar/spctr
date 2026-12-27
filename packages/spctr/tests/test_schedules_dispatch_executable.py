"""Agent dispatch executable resolution (spc-1198, AC1–AC4).

The dispatch path must resolve the spctr binary from the daemon's own
interpreter — ``Path(sys.executable).with_name("spctr")`` first, with
``shutil.which("spctr")`` only as fallback when that sibling is absent.
Neither candidate resolving must fail loudly (logged error naming the
schedule and the attempts) instead of a bare FileNotFoundError from deep
in asyncio, and the engine must log one startup warning when the resolved
dispatch path is missing.

All subprocess boundaries are faked: no real dispatch is ever spawned.
Case rows R1–R4 of the bead's case table map to the tests below.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from spctr.schedules import ScheduleEngine, ScheduleStore
from spctr.schedules import agent as agent_mod

UTC = ZoneInfo("UTC")
NOW = datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Fixtures: fake interpreter bin dir, fake PATH, no real dispatch
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_bin(tmp_path: Path) -> Path:
    """A fake bin dir holding the daemon interpreter and (optionally) spctr."""
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").write_text("#!/bin/sh\n")
    return bin_dir


@pytest.fixture
def path_bin(tmp_path: Path) -> Path:
    """A separate fake PATH dir holding a DIFFERENT spctr entry."""
    path_dir = tmp_path / "path-bin"
    path_dir.mkdir()
    entry = path_dir / "spctr"
    entry.write_text("#!/bin/sh\n")
    entry.chmod(0o755)
    return path_dir


@pytest.fixture
def no_spawn(monkeypatch):
    """Fail loudly if any test path tries to spawn a real subprocess."""
    calls: list[tuple] = []

    async def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError(
            "create_subprocess_exec must not be called by these tests"
        )

    monkeypatch.setattr(agent_mod.asyncio, "create_subprocess_exec", forbidden)
    return calls


def _resolve(**kwargs):
    """Call the resolution helper the implementation must provide."""
    helper = getattr(agent_mod, "resolve_dispatch_executable", None)
    assert helper is not None, (
        "spctr.schedules.agent.resolve_dispatch_executable is missing: "
        "dispatch still resolves spctr from PATH first (spc-1198)"
    )
    return helper(**kwargs)


# ---------------------------------------------------------------------------
# R1 (AC1): sibling next to the interpreter wins over a PATH entry
# ---------------------------------------------------------------------------


class TestR1SiblingWins:
    def test_resolution_picks_sibling_not_path(self, tmp_path, fake_bin, path_bin):
        sibling = fake_bin / "spctr"
        sibling.write_text("#!/bin/sh\n")
        sibling.chmod(0o755)
        path_entry = path_bin / "spctr"

        executable, attempted = _resolve(
            executable=str(fake_bin / "python"), path=str(path_bin)
        )

        assert Path(executable) == sibling
        assert Path(executable) != path_entry
        # The PATH candidate is only a fallback: the sibling is tried first.
        assert Path(attempted[0]) == sibling

    async def test_dispatch_spawns_the_sibling_path(self, tmp_path, fake_bin, path_bin,
                                               monkeypatch, no_spawn):
        """End-to-end at the subprocess boundary: the argv[0] is the sibling."""
        sibling = fake_bin / "spctr"
        sibling.write_text("#!/bin/sh\n")
        sibling.chmod(0o755)
        path_entry = path_bin / "spctr"
        monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
        monkeypatch.setenv("PATH", str(path_bin))

        spawned: list[tuple] = []

        class _Proc:
            returncode = 0

            async def communicate(self):
                return b'{"status": "done", "message": "ok"}', b""

            async def wait(self):
                return 0

            def kill(self):
                pass

        async def fake_exec(*args, **kwargs):
            spawned.append(args)
            out_path = Path(args[args.index("--out") + 1])
            out_path.write_text(
                '{"status": "done", "message": "ok", "exit_code": 0}',
                encoding="utf-8",
            )
            return _Proc()

        monkeypatch.setattr(agent_mod.asyncio, "create_subprocess_exec", fake_exec)

        result = await agent_mod.run_agent_dispatch(
            "miranda", "do the thing", clock=lambda: NOW
        )

        assert result.status == "done"
        assert len(spawned) == 1
        assert Path(spawned[0][0]) == sibling
        assert Path(spawned[0][0]) != path_entry
        assert spawned[0][1] == "dispatch"


# ---------------------------------------------------------------------------
# R2 (AC1): no sibling -> shutil.which fallback is used
# ---------------------------------------------------------------------------


class TestR2PathFallback:
    def test_resolution_uses_which_when_sibling_absent(self, tmp_path, fake_bin,
                                                       path_bin):
        path_entry = path_bin / "spctr"

        executable, attempted = _resolve(
            executable=str(fake_bin / "python"), path=str(path_bin)
        )

        assert Path(executable) == path_entry
        # Both candidates were tried, sibling first.
        assert Path(attempted[0]) == fake_bin / "spctr"

    def test_fallback_not_used_when_sibling_exists(self, tmp_path, fake_bin,
                                                   path_bin, monkeypatch):
        """When the sibling exists, PATH resolution is never consulted."""
        sibling = fake_bin / "spctr"
        sibling.write_text("#!/bin/sh\n")
        sibling.chmod(0o755)
        calls: list = []

        def which_spy(cmd, *, path=None):
            calls.append((cmd, path))
            return str(path_bin / "spctr")

        monkeypatch.setattr(shutil, "which", which_spy)

        executable, _attempted = _resolve(
            executable=str(fake_bin / "python"), path=str(path_bin)
        )

        assert Path(executable) == sibling
        assert calls == [], "shutil.which must not run when the sibling exists"


# ---------------------------------------------------------------------------
# R3 (AC2, AC3): neither resolves -> no spawn, loud error naming attempts
# ---------------------------------------------------------------------------


class TestR3LoudFailure:
    async def test_no_spawn_error_result_and_log(self, tmp_path, fake_bin, path_bin,
                                                 monkeypatch, no_spawn, caplog):
        """Neither sibling nor PATH entry: no create_subprocess_exec, an
        error AgentResult naming both attempted paths, and an error log
        naming the schedule and the resolution attempts (AC2)."""
        monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
        monkeypatch.setenv("PATH", str(path_bin))
        # Empty PATH dir: nothing named spctr anywhere.
        empty = tmp_path / "empty-bin"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))

        with caplog.at_level(logging.ERROR, logger="spctr.schedules.agent"):
            result = await agent_mod.run_agent_dispatch(
                "miranda", "do the thing", clock=lambda: NOW
            )

        # No subprocess was spawned.
        assert no_spawn == []
        # Error result, not a bare FileNotFoundError.
        assert result.status == "error"
        assert result.exit_code is None
        assert result.duration_s == 0.0
        assert result.log_path
        message = result.message
        # Names both resolution attempts: the sibling and the PATH lookup.
        assert str(fake_bin / "spctr") in message
        assert "spctr" in message
        assert "PATH" in message
        # The error is logged, naming the schedule/agent and the attempts.
        errors = [
            rec for rec in caplog.records
            if rec.levelno >= logging.ERROR
            and rec.name == "spctr.schedules.agent"
        ]
        assert errors, "an error must be logged when dispatch cannot resolve spctr"
        logged = "\n".join(rec.getMessage() for rec in errors)
        assert "miranda" in logged
        assert str(fake_bin / "spctr") in logged

    async def test_no_path_lookup_clause_when_path_unset(self, tmp_path, fake_bin,
                                                         monkeypatch, no_spawn,
                                                         caplog):
        """With PATH empty/unset, the failure still names the sibling attempt
        and reports that no PATH entry was found — never a bare
        FileNotFoundError."""
        monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
        monkeypatch.delenv("PATH", raising=False)

        with caplog.at_level(logging.ERROR, logger="spctr.schedules.agent"):
            result = await agent_mod.run_agent_dispatch(
                "miranda", "do the thing", clock=lambda: NOW
            )

        assert no_spawn == []
        assert result.status == "error"
        assert str(fake_bin / "spctr") in result.message
        errors = [
            rec for rec in caplog.records
            if rec.levelno >= logging.ERROR
            and rec.name == "spctr.schedules.agent"
        ]
        assert errors


# ---------------------------------------------------------------------------
# R4 (AC4): engine startup logs exactly one warning when dispatch path is
# missing, and still starts (no behavior change)
# ---------------------------------------------------------------------------


def _make_engine(store: ScheduleStore) -> ScheduleEngine:
    async def fake_send(row, content) -> None:
        pass

    return ScheduleEngine(
        store, send=fake_send,
        poll_seconds=999, tz=UTC, agent_name="test",
        platform="discord", clock=lambda: NOW,
    )


class TestR4StartupWarning:
    async def test_one_startup_warning_when_dispatch_path_missing(
        self, tmp_path, fake_bin, path_bin, monkeypatch, caplog
    ):
        """Engine.start() emits ONE warning log line when the resolved
        dispatch path is missing, and the engine still starts."""
        empty = tmp_path / "empty-bin"
        empty.mkdir()
        monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
        monkeypatch.setenv("PATH", str(empty))

        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        engine = _make_engine(store)

        with caplog.at_level(logging.WARNING, logger="spctr.schedules.engine"):
            await engine.start()
            await asyncio.sleep(0)  # let the poll task begin
            await engine.stop()

        warnings = [
            rec for rec in caplog.records
            if rec.levelno == logging.WARNING
            and rec.name == "spctr.schedules.engine"
        ]
        assert len(warnings) == 1, (
            f"expected exactly one startup warning, got {len(warnings)}: "
            f"{[r.getMessage() for r in warnings]}"
        )
        assert "spctr" in warnings[0].getMessage()

    async def test_no_warning_when_dispatch_path_resolves(
        self, tmp_path, fake_bin, path_bin, monkeypatch, caplog
    ):
        """No behavior change when the sibling dispatch binary exists.

        The engine must still start and poll normally; only the startup
        warning is suppressed.  This test also pins that the resolution
        helper exists and finds the sibling (so it fails before C adds
        the helper, not vacuously passes).
        """
        sibling = fake_bin / "spctr"
        sibling.write_text("#!/bin/sh\n")
        sibling.chmod(0o755)
        monkeypatch.setattr(sys, "executable", str(fake_bin / "python"))
        monkeypatch.setenv("PATH", str(path_bin))

        # The resolution helper must exist and find the sibling.
        executable, _attempted = _resolve(
            executable=str(fake_bin / "python"), path=str(path_bin)
        )
        assert Path(executable) == sibling

        store = ScheduleStore(tmp_path / "schedules", agent="miranda")
        engine = _make_engine(store)

        with caplog.at_level(logging.WARNING, logger="spctr.schedules.engine"):
            await engine.start()
            await asyncio.sleep(0)
            await engine.stop()

        warnings = [
            rec for rec in caplog.records
            if rec.levelno == logging.WARNING
            and rec.name == "spctr.schedules.engine"
        ]
        assert warnings == []
