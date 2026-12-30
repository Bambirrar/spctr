"""Regression: an explicit ``on_failure`` file key vs the engine policy.

Committed proof for the spc-1199 r24 'option a' repair (FR 54, amended
repair 2(iii)): only a file with **no** explicit ``on_failure`` key
inherits the engine-level policy.  An explicit ``on_failure: notify``
must post even when the engine was constructed with
``on_failure='silent'``; an explicit ``silent`` always suppresses.  The
store's public policy value for a key-less row stays the ``notify``
default, with key presence carried separately by
``Schedule.on_failure_explicit``.

The four cases mirror the four-combination policy probe used during the
r24 review, so the committed suite carries what the probe proved.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from spctr.schedules import ScheduleEngine, ScheduleStore

UTC = ZoneInfo("UTC")
NOW = datetime(2026, 10, 20, 12, 0, 0, tzinfo=UTC)
PAST = (NOW - timedelta(hours=3)).isoformat()


async def _run(tmp_path, file_key: str | None, engine_policy: str):
    """Poll one failing command schedule under the given key/engine pair.

    Returns the posted messages and the row after the poll.
    """
    store_dir = tmp_path / "schedules"
    store_dir.mkdir()
    explicit = "" if file_key is None else f"on_failure: {file_key}\n"
    (store_dir / "s1.md").write_text(
        "---\n"
        'cron: "0 7 * * *"\n'
        "type: command\n"
        'command: "echo boom >&2; exit 3"\n'
        "platform: discord\n"
        'channel: "100"\n'
        f'next_run_at: "{PAST}"\n'
        f"{explicit}"
        "---\n"
        "notes\n",
        encoding="utf-8",
    )
    store = ScheduleStore(store_dir, agent="test")
    sent: list[str] = []

    async def send(row, content: str) -> None:
        sent.append(content)

    engine = ScheduleEngine(
        store,
        send=send,
        poll_seconds=30,
        tz=UTC,
        agent_name="test",
        platform="discord",
        clock=lambda: NOW,
        on_failure=engine_policy,
    )
    await engine._poll_once()
    return sent, store.get("s1")


class TestExplicitOnFailureKey:
    """FR 54: engine policy is inherited only by a key-less file."""

    @pytest.mark.parametrize(
        "file_key,engine_policy,expected_posts,explicit",
        [
            (None, "silent", 0, False),
            ("notify", "silent", 1, True),
            ("silent", "notify", 0, True),
            (None, "notify", 1, False),
        ],
        ids=[
            "omitted-key-engine-silent-suppresses",
            "explicit-notify-engine-silent-posts",
            "explicit-silent-engine-notify-suppresses",
            "omitted-key-engine-notify-posts",
        ],
    )
    async def test_policy_matrix(
        self, tmp_path, file_key, engine_policy, expected_posts, explicit
    ):
        sent, row = await _run(tmp_path, file_key, engine_policy)
        assert len(sent) == expected_posts
        assert row.last_status == "failed"
        assert row.on_failure_explicit is explicit
        if file_key is None:
            # The store keeps the public no-key default 'notify'.
            assert row.on_failure == "notify"

    async def test_explicit_notify_posts_under_engine_silent(self, tmp_path):
        """The regression itself: an explicit ``on_failure: notify`` file
        posts one failure notice even when the engine was constructed
        with ``on_failure='silent'`` (posts=1, FR 54)."""
        sent, row = await _run(tmp_path, "notify", "silent")
        assert len(sent) == 1
        assert "s1" in sent[0]
        assert "boom" in sent[0]
        assert row.last_status == "failed"
        assert row.on_failure_explicit is True
