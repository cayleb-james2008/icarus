"""60 Hz physical mouse takeover guard with optional before/after snapshot diffing."""
from __future__ import annotations

import io, math, threading, time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from PIL import Image

from .hypr_capture import query_cursor_pos


@dataclass(frozen=True)
class TakeoverSnapshot:
    """Visual diff summary captured when physical user takeover occurs."""
    expected_xy: tuple[int, int]
    actual_xy: tuple[int, int]
    timestamp: float
    before_frame: Any | None
    after_frame: Any | None
    diff_bbox: tuple[int, int, int, int] | None
    diff_fraction: float
    diff_mad: float


def _to_gray_array(frame: Any) -> np.ndarray | None:
    if frame is None: return None
    if isinstance(frame, np.ndarray):
        arr = frame.astype(np.float32)
        return arr[:, :, :3].mean(axis=2) if arr.ndim == 3 else (arr if arr.ndim == 2 else None)
    if isinstance(frame, Image.Image):
        return np.asarray(frame.convert("L"), dtype=np.float32)
    raw = getattr(frame, "jpeg_bytes", None)
    if raw is None and isinstance(frame, (bytes, bytearray)): raw = bytes(frame)
    if raw:
        try:
            with Image.open(io.BytesIO(raw)) as img: return np.asarray(img.convert("L"), dtype=np.float32)
        except Exception: return None
    return None


def compute_frame_diff_bbox(before: Any, after: Any, *, pixel_threshold: float = 12.0) -> tuple[tuple[int, int, int, int] | None, float, float]:
    """Return `(diff_bbox, diff_fraction, diff_mad)` between two frames."""
    a, b = _to_gray_array(before), _to_gray_array(after)
    if a is None or b is None: return (None, 0.0, 0.0)
    if a.shape != b.shape:
        h, w = b.shape
        a = np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), dtype=np.float32)
    diff = np.abs(b - a)
    mad, mask = float(np.mean(diff)), diff >= float(pixel_threshold)
    changed = int(np.count_nonzero(mask))
    if changed == 0 or mask.size == 0: return (None, 0.0, mad)
    ys, xs = np.nonzero(mask)
    return ((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), changed / float(mask.size), mad)


class TakeoverGuard:
    """Pauses automation immediately if the user physically moves the mouse."""

    def __init__(
        self, *, on_takeover: Callable[[tuple[int, int], tuple[int, int]], None],
        cursor_fn: Callable[[], tuple[int, int] | None] = query_cursor_pos,
        capture_fn: Callable[[], Any] | None = None,
        on_takeover_snapshot: Callable[[TakeoverSnapshot], None] | None = None,
        threshold_px: float = 28.0, poll_hz: float = 60.0, grace_ms: float = 90.0, diff_threshold: float = 12.0,
    ) -> None:
        self._on_takeover, self._cursor_fn = on_takeover, cursor_fn
        self._capture_fn, self._on_takeover_snapshot = capture_fn, on_takeover_snapshot
        self._threshold, self._interval = float(threshold_px), 1.0 / max(10.0, float(poll_hz))
        self._grace_s, self._diff_threshold = grace_ms / 1000.0, float(diff_threshold)
        self._lock = threading.Lock()
        self._expected_xy: tuple[int, int] | None = None
        self._last_synthetic_ts = 0.0
        self._before_frame: Any | None = None
        self._last_snapshot: TakeoverSnapshot | None = None
        self._active = self._triggered = False
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def triggered(self) -> bool: return self._triggered
    @property
    def last_snapshot(self) -> TakeoverSnapshot | None:
        with self._lock: return self._last_snapshot
    def update_before_frame(self, frame: Any) -> None:
        with self._lock: self._before_frame = frame
    def note_synthetic_move(self, x: int, y: int) -> None:
        with self._lock: self._expected_xy, self._last_synthetic_ts = (int(x), int(y)), time.monotonic()

    def _safe_capture(self) -> Any | None:
        if self._capture_fn is None: return None
        try: return self._capture_fn()
        except Exception: return None

    def start(self) -> None:
        with self._lock:
            if self._active: return
            self._active, self._triggered = True, False
            self._expected_xy = self._cursor_fn()
            need_before = self._before_frame is None and self._capture_fn is not None
            self._stop_evt.clear()
        if need_before:
            snap = self._safe_capture()
            if snap is not None:
                with self._lock:
                    if self._before_frame is None: self._before_frame = snap
        with self._lock:
            if not self._active: return
            self._thread = threading.Thread(target=self._run, name="skydive-takeover-guard", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._stop_evt.set()
            t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread(): t.join(timeout=0.3)

    def _emit_snapshot(self, exp: tuple[int, int], pos: tuple[int, int], before: Any | None) -> None:
        if self._capture_fn is None and self._on_takeover_snapshot is None: return
        after = self._safe_capture()
        bbox, frac, mad = compute_frame_diff_bbox(before, after, pixel_threshold=self._diff_threshold)
        snap = TakeoverSnapshot(expected_xy=exp, actual_xy=pos, timestamp=time.time(), before_frame=before, after_frame=after, diff_bbox=bbox, diff_fraction=frac, diff_mad=mad)
        with self._lock: self._last_snapshot = snap
        if self._on_takeover_snapshot is not None: self._on_takeover_snapshot(snap)

    def _check_once(self) -> bool:
        pos = self._cursor_fn()
        if pos is None: return False
        now = time.monotonic()
        with self._lock:
            if not self._active or self._triggered: return False
            exp = self._expected_xy
            if exp is None: self._expected_xy = pos; return False
            if (now - self._last_synthetic_ts) < self._grace_s: return False
            if math.hypot(pos[0] - exp[0], pos[1] - exp[1]) <= self._threshold: return False
            self._triggered, self._active, before = True, False, self._before_frame
            self._stop_evt.set()
        self._on_takeover(exp, pos)
        self._emit_snapshot(exp, pos, before)
        return True

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            if self._check_once(): return
            self._stop_evt.wait(self._interval)
