"""Priority-ordered asyncio GPU serialization lock for local llama-server instances.

Running one Vulkan inference pass at a time across :18495 (d1-2B), :18496 (GroundGUI-8B),
and :18494 (Qwen4-35B) prevents overlapping iGPU compute jobs and keeps `MES failed` at zero.
Waiters wake strictly in `(priority, seq)` order so LOW warmup/reflection never starves
HIGH interactive grounding and triage.
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import weakref
from contextlib import asynccontextmanager
from typing import AsyncIterator

PRIORITY_HIGH = 0    # Tier 1/2 interactive fast grounding & triage
PRIORITY_NORMAL = 1  # System 1 streaming turns
PRIORITY_LOW = 2     # Warmup & System 2 slow reflection


class PriorityGPULock:
    """Async mutex that wakes queued waiters in `(priority, fifo_seq)` order."""

    def __init__(self) -> None:
        self._held = False
        self._seq = itertools.count()
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []

    def locked(self) -> bool:
        return self._held

    async def acquire(self, priority: int = PRIORITY_NORMAL) -> None:
        if not self._held and not self._waiters:
            self._held = True
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        heapq.heappush(self._waiters, (int(priority), next(self._seq), fut))
        try:
            await fut
        except BaseException:
            if not fut.done():
                fut.cancel()
            elif not fut.cancelled():
                # We were handed ownership right as cancellation landed; pass it on.
                self.release()
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)
                return
        self._held = False

    async def __aenter__(self) -> "PriorityGPULock":
        await self.acquire(PRIORITY_NORMAL)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.release()


_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, PriorityGPULock] = (
    weakref.WeakKeyDictionary()
)


def get_gpu_lock() -> PriorityGPULock:
    """Return the PriorityGPULock scoped to the currently running event loop."""
    loop = asyncio.get_running_loop()
    lock = _LOCKS.get(loop)
    if lock is None:
        lock = PriorityGPULock()
        _LOCKS[loop] = lock
    return lock


@asynccontextmanager
async def gpu_slot(priority: int = PRIORITY_NORMAL) -> AsyncIterator[None]:
    """Serialize local GPU calls on the active event loop in priority order."""
    lock = get_gpu_lock()
    await lock.acquire(priority)
    try:
        yield
    finally:
        lock.release()
