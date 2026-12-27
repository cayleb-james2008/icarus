"""Shared asyncio GPU serialization lock for local Strix Halo Vulkan llama-server instances.

Running one Vulkan inference pass at a time across :18495 (d1-2B), :18496 (GroundGUI-8B),
and :18494 (Qwen4-35B) prevents overlapping iGPU compute jobs and keeps `MES failed` at zero.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

_LOCKS: dict[int, asyncio.Lock] = {}


def get_gpu_lock() -> asyncio.Lock:
    """Return the asyncio.Lock scoped to the currently running event loop."""
    loop = asyncio.get_running_loop()
    key = id(loop)
    lock = _LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[key] = lock
    return lock


@asynccontextmanager
async def gpu_slot() -> AsyncIterator[None]:
    """Serialize local GPU calls on the active event loop."""
    lock = get_gpu_lock()
    async with lock:
        yield
