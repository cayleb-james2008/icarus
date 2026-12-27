"""Fast `FrameRingBuffer` ingestion for `kind=1` frames, conditional reflex ticks, and WS cancel."""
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


def _decode_bgr(payload: bytes) -> np.ndarray | None:
    """Decode JPEG bytes to BGR ndarray for armed visual tracker / trigger evaluation."""
    if not payload:
        return None
    if cv2 is not None:
        try:
            arr = np.frombuffer(payload, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                return img
        except Exception:
            pass
    try:
        with Image.open(BytesIO(payload)) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()
    except Exception:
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
        self._last_track_note_t: float = 0.0
        self._last_blob_note_t: float = 0.0
        self._last_blob_settled: bool | None = None

    def __len__(self) -> int:
        return len(self.ring)

    def ingest_jpeg(
        self,
        payload: bytes,
        *,
        seq: int,
        t_mono: float | None = None,
        tracker: Any | None = None,
        triggers: Any | None = None,
        runtime: Any | None = None,
        reflex_bridge: Any | None = None,
    ) -> ScreenFrame | None:
        """Decode dimensions, push frame into `FrameRingBuffer`, and tick armed reflexes."""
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

        if runtime is not None and (tracker is not None or triggers is not None or reflex_bridge is not None):
            self._tick_armed_reflexes(
                payload, frame, ts, tracker=tracker, triggers=triggers, runtime=runtime, reflex_bridge=reflex_bridge,
            )
        return frame

    def _tick_armed_reflexes(
        self,
        payload: bytes,
        frame: ScreenFrame,
        ts: float,
        *,
        tracker: Any | None,
        triggers: Any | None,
        runtime: Any,
        reflex_bridge: Any | None = None,
    ) -> None:
        """Run VisualTracker/MultiBlobTracker/VisualTriggerEngine ONLY when armed."""
        has_tracks = bool(getattr(tracker, "_tracks", None)) if tracker is not None else False
        blob_tracker = getattr(reflex_bridge, "blob_tracker", None) if reflex_bridge is not None else None
        has_blobs = bool(getattr(blob_tracker, "active", False)) if blob_tracker is not None else False
        rules = getattr(triggers, "_rules", None) if triggers is not None else None
        done = getattr(triggers, "_done", set()) if triggers is not None else set()
        has_cues = bool(rules and any(rid not in done for rid in rules))
        if not has_tracks and not has_blobs and not has_cues:
            return

        bgr = _decode_bgr(payload)
        if bgr is None:
            return

        tracked = []
        if has_tracks and tracker is not None:
            try:
                tracked = tracker.update(bgr, t_mono=ts)
                if tracked and reflex_bridge is not None and hasattr(reflex_bridge, "on_tracked_update"):
                    reflex_bridge.on_tracked_update(tracked)
                if tracked and (ts - self._last_track_note_t) >= 0.35:
                    self._last_track_note_t = ts
                    coords = ", ".join(
                        f"{o.target_id}=({o.x:.0f},{o.y:.0f}{',occ' if o.occluded else ''})"
                        for o in tracked[:4]
                    )
                    runtime.push_live_stream_update(
                        speech=f"Live visual track [seq={frame.seq}]: {coords}",
                        frame=frame,
                    )
            except Exception as exc:
                print(f"[VISUAL_TRACK ERROR] {exc}", flush=True)

        if has_blobs and blob_tracker is not None:
            try:
                blobs = blob_tracker.update(bgr, t_mono=ts)
                marked = blob_tracker.get_marked() if hasattr(blob_tracker, "get_marked") else None
                focus = [marked] if marked is not None else blobs[:4]
                cur_settled = bool(marked.settled) if marked is not None else None
                if focus and ((ts - self._last_blob_note_t) >= 0.25 or cur_settled != self._last_blob_settled):
                    self._last_blob_note_t = ts
                    self._last_blob_settled = cur_settled
                    coords = ", ".join(
                        f"{b.blob_id}=({b.nx:.0f},{b.ny:.0f},settled={'true' if b.settled else 'false'})"
                        for b in focus
                    )
                    runtime.push_live_stream_update(
                        speech=f"Live blob track [seq={frame.seq}]: {coords}",
                        frame=frame,
                    )
                    wm = getattr(reflex_bridge, "working_memory", None)
                    if wm is not None and marked is not None:
                        wm.set_entity(
                            f"blob:{marked.blob_id}",
                            {"nx": marked.nx, "ny": marked.ny, "settled": marked.settled, "marked": True},
                            source="reflex",
                        )
            except Exception as exc:
                print(f"[BLOB_TRACK ERROR] {exc}", flush=True)

        if has_cues and triggers is not None:
            try:
                events = triggers.evaluate(bgr, t_mono=ts, tracked=tracked or None)
                for ev in events:
                    runtime.push_live_stream_update(
                        speech=f"Live visual cue fired ({ev.rule_id}:{ev.kind}, score={ev.score:.2f})",
                        frame=frame,
                    )
            except Exception as exc:
                print(f"[VISUAL_TRIGGER ERROR] {exc}", flush=True)

    def recent_window(self, t0: float, t1: float, *, max_frames: int = 8) -> list[ScreenFrame]:
        """Return up to `max_frames` frames from `[t0, t1]`."""
        return [entry.frame for entry in self.ring.window(t0, t1, max_frames=max_frames)]

    def clear(self) -> None:
        self.ring.clear()
        self.by_seq.clear()
        self.latest_frame = None
        self.latest_seq = 0
        self.last_frame_at = 0.0
        self._last_track_note_t = 0.0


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
