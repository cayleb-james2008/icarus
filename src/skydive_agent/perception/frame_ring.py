"""Thread-safe monotonic ring buffer for recent frames, thumbs, and motion energy."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

FrameT = TypeVar("FrameT")


@dataclass(frozen=True)
class RingFrame(Generic[FrameT]):
    """Single timestamped frame entry stored in `FrameRingBuffer`."""

    frame: FrameT
    t_mono: float
    thumb: np.ndarray | None
    motion: float


class FrameRingBuffer(Generic[FrameT]):
    """Bounded time-window ring buffer keyed by `time.monotonic()`."""

    def __init__(self, *, max_seconds: float = 12.0, max_frames: int = 360) -> None:
        self._max_seconds = max(0.5, float(max_seconds))
        self._max_frames = max(1, int(max_frames))
        self._buf: deque[RingFrame[FrameT]] = deque(maxlen=self._max_frames)
        self._lock = threading.RLock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self._max_seconds
        while self._buf and self._buf[0].t_mono < cutoff:
            self._buf.popleft()

    @staticmethod
    def _compute_motion(prev: np.ndarray | None, curr: np.ndarray | None) -> float:
        if curr is None:
            return 0.0
        if prev is None or prev.shape != curr.shape:
            return 0.0
        return float(np.mean(np.abs(curr.astype(np.float32) - prev.astype(np.float32))))

    def push(
        self,
        frame: FrameT,
        *,
        t_mono: float | None = None,
        thumb: np.ndarray | None = None,
    ) -> RingFrame[FrameT]:
        """Append a frame with monotonic timestamp and compute inter-frame motion energy."""
        ts = time.monotonic() if t_mono is None else float(t_mono)
        thumb_arr = np.asarray(thumb, dtype=np.float32) if thumb is not None else None
        with self._lock:
            prev_thumb = self._buf[-1].thumb if self._buf else None
            motion = self._compute_motion(prev_thumb, thumb_arr)
            entry = RingFrame(frame=frame, t_mono=ts, thumb=thumb_arr, motion=motion)
            self._buf.append(entry)
            self._evict_expired(ts)
            return entry

    def latest(self) -> RingFrame[FrameT] | None:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def at_time(self, t_mono: float) -> RingFrame[FrameT] | None:
        """Return the entry whose `t_mono` is closest to the requested timestamp."""
        target = float(t_mono)
        with self._lock:
            if not self._buf:
                return None
            return min(self._buf, key=lambda e: abs(e.t_mono - target))

    def window(self, t0: float, t1: float, *, max_frames: int = 8) -> list[RingFrame[FrameT]]:
        """Return up to `max_frames` evenly sampled entries within `[t0, t1]`."""
        lo, hi = (float(t0), float(t1)) if t0 <= t1 else (float(t1), float(t0))
        limit = max(1, int(max_frames))
        with self._lock:
            hits = [e for e in self._buf if lo <= e.t_mono <= hi]
        if len(hits) <= limit:
            return hits
        if limit == 1:
            return [hits[-1]]
        indices = np.linspace(0, len(hits) - 1, num=limit)
        picked: list[RingFrame[FrameT]] = []
        seen: set[int] = set()
        for raw_idx in indices:
            idx = int(round(float(raw_idx)))
            if idx not in seen:
                seen.add(idx)
                picked.append(hits[idx])
        return picked

    def motion_energy(self, since_t: float) -> float:
        """Return mean inter-frame MAD motion score for entries at or after `since_t`."""
        cutoff = float(since_t)
        with self._lock:
            vals = [e.motion for e in self._buf if e.t_mono >= cutoff]
        if not vals:
            return 0.0
        return float(sum(vals) / len(vals))

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
