"""Wait for a running reminder DeliveryLoop in tests."""

from __future__ import annotations

import asyncio
from typing import Any

SETTLE_TIMEOUT = 10.0  # only reached when the loop is broken


async def _settle(loop: Any, polls: int = 3) -> None:
    """Return once *loop* has finished *polls* more polls (injected clock: no real waiting).

    Counts the polls themselves. A fixed sleep assumed they were done in time, and the retry tests
    failed whenever the machine was busy (spctr-64).
    """
    poll_once = loop._poll_once
    finished = 0
    settled = asyncio.Event()

    async def counted() -> None:
        nonlocal finished
        await poll_once()
        finished += 1
        if finished >= polls:
            settled.set()

    loop._poll_once = counted
    try:
        await asyncio.wait_for(settled.wait(), timeout=SETTLE_TIMEOUT)
    finally:
        loop._poll_once = poll_once
