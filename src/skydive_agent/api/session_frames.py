"""Fast `FrameRingBuffer` ingestion for `kind=1` frames and WS disconnect task cancellation."""
from __future__ import annotations

import asyncio
import time
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from ..perception.frame_ring import FrameRingBuffer
from ..types import ScreenFrame

try:
    import cv2  # type: ignore[import-not-found]
except Exception:
    cv2 = None  # type: ignore[assignment]


def fast_jpeg_dimensions(payload: bytes) -> tuple[int, int] | None:
    """Decode JPEG `(width, height)` via OpenCV when available, falling back to PIL."""
    if not payload:
        return None
    if cv2 is not None:
        try:
            arr = np.frombuffer(payload, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim >= 2:
                h, w = int(img.shape[0]), int(img.shape[1])
                if w > 0 and h > 0:
                    return w, h
        except Exception:
            pass
    try:
        with Image.open(BytesIO(payload)) as im:
            w, h = im.size
            if w > 0 and h > 0:
                return int(w), int(h)
    except Exception:
        return None
    return None


class FrameIngestionBuffer:
    """Monotonic ring buffer plus bounded seq lookup map for incoming `kind=1` frames."""

    def __init__(self, *, max_seconds: float = 12.0, max_frames: int = 360, max_seq_map: int = 64) -> None:
        self.ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(
            max_seconds=max_seconds,
            max_frames=max_frames,
        )
        self.by_seq: dict[int, ScreenFrame] = {}
        self._max_seq_map = max(8, int(max_seq_map))
        self.latest_frame: ScreenFrame | None = None
        self.latest_seq: int = 0
        self.last_frame_at: float = 0.0

    def __len__(self) -> int:
        return len(self.ring)

    def ingest_jpeg(
        self,
        payload: bytes,
        *,
        seq: int,
        t_mono: float | None = None,
    ) -> ScreenFrame | None:
        """Decode dimensions, push frame into `FrameRingBuffer`, and update latest pointers."""
        dims = fast_jpeg_dimensions(payload)
        if dims is None:
            return None
        w, h = dims
        ts = time.monotonic() if t_mono is None else float(t_mono)
        frame = ScreenFrame(jpeg_bytes=payload, width=w, height=h, seq=seq)
        self.ring.push(frame, t_mono=ts)
        self.by_seq[seq] = frame
        if len(self.by_seq) > self._max_seq_map:
            for old_seq in sorted(self.by_seq)[:-self._max_seq_map]:
                self.by_seq.pop(old_seq, None)
        if seq >= self.latest_seq:
            self.latest_seq = seq
            self.latest_frame = frame
            self.last_frame_at = ts
        return frame

    def recent_window(self, t0: float, t1: float, *, max_frames: int = 8) -> list[ScreenFrame]:
        """Return up to `max_frames` frames from `[t0, t1]`."""
        return [entry.frame for entry in self.ring.window(t0, t1, max_frames=max_frames)]

    def clear(self) -> None:
        self.ring.clear()
        self.by_seq.clear()
        self.latest_frame = None
        self.latest_seq = 0
        self.last_frame_at = 0.0


async def cancel_session_tasks(session: Any, *, reason: str = "client_disconnected") -> None:
    """Cancel all pending ASR/dispatch/desktop-audio tasks and stop active runtime work."""
    to_cancel: list[asyncio.Task[Any]] = []
    partial = getattr(session, "_partial_asr_task", None)
    if partial is not None and not partial.done():
        partial.cancel()
        to_cancel.append(partial)
    session._partial_asr_task = None

    for attr in ("_asr_tasks", "_early_dispatch_tasks", "_desktop_audio_tasks"):
        group = getattr(session, attr, None)
        if not group:
            continue
        for task in list(group):
            if task is not None and not task.done():
                task.cancel()
                to_cancel.append(task)
        group.clear()

    if to_cancel:
        await asyncio.gather(*to_cancel, return_exceptions=True)

    desktop_router = getattr(session, "_desktop_audio", None)
    if desktop_router is not None and hasattr(desktop_router, "reset"):
        desktop_router.reset()

    runtime = getattr(session, "runtime", None)
    if runtime is not None and hasattr(runtime, "stop_current"):
        await runtime.stop_current(reason=reason)
