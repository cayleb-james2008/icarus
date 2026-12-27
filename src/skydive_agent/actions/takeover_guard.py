"""60 Hz physical mouse takeover guard for Wayland/Hyprland."""
from __future__ import annotations

import math
import threading
import time
from typing import Callable

from .hypr_capture import query_cursor_pos


class TakeoverGuard:
    """Pauses automation immediately if the user physically moves the mouse."""

    def __init__(
        self,
        *,
        on_takeover: Callable[[tuple[int, int], tuple[int, int]], None],
        cursor_fn: Callable[[], tuple[int, int] | None] = query_cursor_pos,
        threshold_px: float = 28.0,
        poll_hz: float = 60.0,
        grace_ms: float = 90.0,
    ) -> None:
        self._on_takeover = on_takeover
        self._cursor_fn = cursor_fn
        self._threshold = float(threshold_px)
        self._interval = 1.0 / max(10.0, float(poll_hz))
        self._grace_s = grace_ms / 1000.0
        self._lock = threading.Lock()
        self._expected_xy: tuple[int, int] | None = None
        self._last_synthetic_ts = 0.0
        self._active = False
        self._triggered = False
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def triggered(self) -> bool:
        return self._triggered

    def note_synthetic_move(self, x: int, y: int) -> None:
        with self._lock:
            self._expected_xy = (int(x), int(y))
            self._last_synthetic_ts = time.monotonic()

    def start(self) -> None:
        with self._lock:
            if self._active:
                return
            self._active = True
            self._triggered = False
            self._expected_xy = self._cursor_fn()
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._run, name="skydive-takeover-guard", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._stop_evt.set()
            t = self._thread
            self._thread = None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=0.3)

    def _check_once(self) -> bool:
        pos = self._cursor_fn()
        if pos is None:
            return False
        now = time.monotonic()
        with self._lock:
            if not self._active or self._triggered:
                return False
            exp = self._expected_xy
            if exp is None:
                self._expected_xy = pos
                return False
            if (now - self._last_synthetic_ts) < self._grace_s:
                return False
            dist = math.hypot(pos[0] - exp[0], pos[1] - exp[1])
            if dist > self._threshold:
                self._triggered = True
                self._active = False
                self._stop_evt.set()
            else:
                return False
        self._on_takeover(exp, pos)
        return True

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            if self._check_once():
                return
            self._stop_evt.wait(self._interval)
