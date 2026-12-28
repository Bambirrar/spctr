"""Release workflow guard (fleet-562).

Every machine starts the newest published spctr, so a commit may only be tagged or published after
the full CI passed on it, and the published spctr must require the sr2 built beside it.
"""

from __future__ import annotations

import importlib.metadata
import subprocess
from pathlib import Path

import spctr
import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name: str) -> dict:
    cfg = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads a bare `on:` key as the boolean True.
    cfg["on"] = cfg.pop(True, cfg.get("on"))
    return cfg


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else needs


def test_nothing_is_tagged_or_published_before_the_full_ci_passed() -> None:
    assert "workflow_call" in _load("ci.yml")["on"]
    jobs = _load("publish.yml")["jobs"]
    assert jobs["tests"]["uses"] == "./.github/workflows/ci.yml"
    # A plain `needs` skips the job when the tests fail; `always()` does not, so it must check.
    assert "tests" in _needs(jobs["tag"])
    assert "always()" not in jobs["tag"]["if"]
    assert "tests" in _needs(jobs["build"])
    assert "needs.tests.result == 'success'" in jobs["build"]["if"]
    assert _needs(jobs["publish"]) == ["build"]
    assert "needs.build.result == 'success'" in jobs["publish"]["if"]


def test_a_release_build_refuses_a_value_that_is_not_a_version(tmp_path: Path) -> None:
    run = subprocess.run(
        [ROOT / "scripts" / "build_release.sh", "main", tmp_path / "dist"],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1
    assert "not a release version" in run.stderr
    assert not (tmp_path / "dist").exists()


def test_spctr_reports_the_installed_version():
    # The tag sets the version at build time, so a number written in the code would be wrong after one release.
    assert spctr.__version__ == importlib.metadata.version("spctr")
    assert '__version__ = "' not in Path(spctr.__file__).read_text()
