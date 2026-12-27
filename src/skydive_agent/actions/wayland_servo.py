"""Smooth Catmull-Rom stroke generator and 60 Hz continuous pointer servo."""
from __future__ import annotations

import math, threading, time
from typing import Any, Sequence


def _cr_interp(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], t: float) -> tuple[float, float]:
    t2, t3 = t * t, t * t * t
    return (
        0.5 * ((2.0 * p1[0]) + (-p0[0] + p2[0]) * t + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2 + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3),
        0.5 * ((2.0 * p1[1]) + (-p0[1] + p2[1]) * t + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2 + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3),
    )


def _path_length(points: Sequence[tuple[float, float]]) -> float:
    return sum(math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]) for i in range(1, len(points)))


def _press(inp: Any, x: int, y: int, button: str) -> None:
    if hasattr(inp, "mouse_down"):
        inp.mouse_down(x, y, button=button)
    else:
        if hasattr(inp, "move_abs"): inp.move_abs(x, y, smooth=False)
        inp.button(button, True)


def _release(inp: Any, x: int, y: int, button: str) -> None:
    if hasattr(inp, "mouse_up"):
        inp.mouse_up(x, y, button=button)
    else:
        if hasattr(inp, "move_abs"): inp.move_abs(x, y, smooth=False)
        inp.button(button, False)


def _stream(inp: Any, points: Sequence[tuple[float, float]], duration_s: float) -> None:
    if not points: return
    if hasattr(inp, "move_stream"):
        inp.move_stream(points, duration_s=duration_s)
        return
    n, t0 = len(points), time.monotonic()
    for i, (px, py) in enumerate(points):
        inp.move_abs(int(round(px)), int(round(py)), smooth=False)
        if duration_s > 0.0 and n > 1 and i + 1 < n:
            wait = (t0 + duration_s * ((i + 1) / float(n))) - time.monotonic()
            if wait > 0.0: time.sleep(wait)


class CatmullRomStroke:
    """Smooth Catmull-Rom spline sampler and continuous pointer stroke runner."""

    @staticmethod
    def sample(points: Sequence[tuple[float, float]], *, samples_per_seg: int = 12, spacing_px: float | None = None) -> list[tuple[int, int]]:
        pts = [(float(x), float(y)) for x, y in points]
        n = len(pts)
        if n == 0: return []
        if n == 1: return [(int(round(pts[0][0])), int(round(pts[0][1])))]
        out: list[tuple[int, int]] = []
        if n == 2:
            dist = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            steps = max(2, int(math.ceil(dist / spacing_px))) if spacing_px and spacing_px > 0 else max(2, samples_per_seg)
            for i in range(steps + 1):
                t = i / float(steps)
                xy = (int(round(pts[0][0] + (pts[1][0] - pts[0][0]) * t)), int(round(pts[0][1] + (pts[1][1] - pts[0][1]) * t)))
                if not out or out[-1] != xy: out.append(xy)
            return out
        ext = [(2.0 * pts[0][0] - pts[1][0], 2.0 * pts[0][1] - pts[1][1]), *pts, (2.0 * pts[-1][0] - pts[-2][0], 2.0 * pts[-1][1] - pts[-2][1])]
        for i in range(1, n):
            seg_len = math.hypot(ext[i + 1][0] - ext[i][0], ext[i + 1][1] - ext[i][1])
            steps = max(2, int(math.ceil(seg_len / spacing_px))) if spacing_px and spacing_px > 0 else max(2, int(samples_per_seg))
            for j in range(0 if i == 1 else 1, steps + 1):
                fx, fy = _cr_interp(ext[i - 1], ext[i], ext[i + 1], ext[i + 2], j / float(steps))
                xy = (int(round(fx)), int(round(fy)))
                if not out or out[-1] != xy: out.append(xy)
        end_xy = (int(round(pts[-1][0])), int(round(pts[-1][1])))
        if out[-1] != end_xy: out.append(end_xy)
        return out

    @classmethod
    def stroke(
        cls, inp: Any, points: Sequence[tuple[float, float]], *, hold: bool = True, button: str = "left",
        speed_px_s: float = 900.0, samples_per_seg: int = 12, spacing_px: float | None = 8.0, settle_s: float = 0.008,
    ) -> list[tuple[int, int]]:
        path = cls.sample(points, samples_per_seg=samples_per_seg, spacing_px=spacing_px)
        if not path: return []
        duration = _path_length(path) / max(1.0, float(speed_px_s)) if speed_px_s > 0 else 0.0
        x0, y0 = path[0]
        if hold: _press(inp, x0, y0, button)
        elif hasattr(inp, "move_abs"): inp.move_abs(x0, y0, smooth=False)
        else: _stream(inp, [(x0, y0)], 0.0)
        if len(path) > 1: _stream(inp, path[1:], duration)
        if hold:
            if settle_s > 0.0: time.sleep(settle_s)
            _release(inp, path[-1][0], path[-1][1], button)
        return path


class PointerServo:
    """Thread-safe 60 Hz continuous target-follow pointer servo for dragging/tracking."""

    def __init__(self, inp: Any, *, rate_hz: float = 60.0, smoothing: float = 0.35, snap_px: float = 1.0, max_step_px: float | None = None) -> None:
        self._inp = inp
        self._interval = 1.0 / max(5.0, float(rate_hz))
        self._smoothing = max(0.05, min(1.0, float(smoothing)))
        self._snap_px = max(0.1, float(snap_px))
        self._max_step_px = float(max_step_px) if max_step_px is not None else None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._button: str | None = None
        self._cur_x = self._cur_y = self._tgt_x = self._tgt_y = 0.0
        self._last_sent: tuple[int, int] | None = None

    @property
    def running(self) -> bool: return self._running
    @property
    def target(self) -> tuple[float, float]:
        with self._lock: return (self._tgt_x, self._tgt_y)
    @property
    def current_xy(self) -> tuple[int, int]:
        with self._lock: return (int(round(self._cur_x)), int(round(self._cur_y)))

    def start_follow(self, button: str | None = "left", *, initial_xy: tuple[float, float] | None = None) -> None:
        with self._lock:
            if self._running: return
            x0, y0 = (float(initial_xy[0]), float(initial_xy[1])) if initial_xy is not None else tuple(map(float, getattr(self._inp, "last_xy", (0, 0))))
            self._cur_x = self._tgt_x = x0; self._cur_y = self._tgt_y = y0
            self._last_sent = (int(round(x0)), int(round(y0)))
            self._button, self._running = button, True
            self._stop_evt.clear()
        if button is not None: _press(self._inp, int(round(x0)), int(round(y0)), button)
        with self._lock:
            if not self._running: return
            self._thread = threading.Thread(target=self._run, name="skydive-pointer-servo", daemon=True)
            self._thread.start()

    def update_target(self, x: float, y: float) -> None:
        with self._lock: self._tgt_x, self._tgt_y = float(x), float(y)

    def _emit_step(self, x: int, y: int) -> None:
        if hasattr(self._inp, "move_stream"): self._inp.move_stream([(x, y)], duration_s=0.0)
        else: self._inp.move_abs(x, y, smooth=False)

    def _step_once(self) -> None:
        with self._lock:
            if not self._running: return
            dx, dy = self._tgt_x - self._cur_x, self._tgt_y - self._cur_y
            dist = math.hypot(dx, dy)
            if dist <= self._snap_px:
                nx, ny = self._tgt_x, self._tgt_y
            else:
                scale = self._smoothing
                if self._max_step_px is not None and dist * scale > self._max_step_px:
                    scale = self._max_step_px / dist
                nx, ny = self._cur_x + dx * scale, self._cur_y + dy * scale
            self._cur_x, self._cur_y = nx, ny
            ix, iy = int(round(nx)), int(round(ny))
            if self._last_sent == (ix, iy): return
            self._last_sent = (ix, iy)
        self._emit_step(ix, iy)

    def _run(self) -> None:
        next_t = time.monotonic()
        while not self._stop_evt.is_set():
            self._step_once()
            next_t += self._interval
            delay = next_t - time.monotonic()
            if delay > 0.0: self._stop_evt.wait(delay)
            else: next_t = time.monotonic()

    def stop_follow(self) -> tuple[int, int]:
        with self._lock:
            was_running, self._running = self._running, False
            self._stop_evt.set()
            t, self._thread = self._thread, None
            btn, self._button = self._button, None
            tx, ty, last = int(round(self._tgt_x)), int(round(self._tgt_y)), self._last_sent
        if t is not None and t is not threading.current_thread(): t.join(timeout=0.3)
        if was_running:
            if last != (tx, ty): self._emit_step(tx, ty)
            if btn is not None: _release(self._inp, tx, ty, btn)
            with self._lock: self._cur_x, self._cur_y, self._last_sent = float(tx), float(ty), (tx, ty)
        return (tx, ty)
