"""Multi-object spatio-temporal tracker: LK optical flow + template/hist + Kalman."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TrackedObject:
    """Snapshot of a single tracked target at the most recent frame."""

    target_id: str
    label: str
    x: float
    y: float
    w: float
    h: float
    vx: float
    vy: float
    confidence: float
    occluded: bool
    last_seen_t: float


def _to_gray_bgr(frame: np.ndarray, color_order: str) -> tuple[np.ndarray, np.ndarray]:
    if frame.ndim == 2:
        gray = frame if frame.dtype == np.uint8 else np.clip(frame, 0, 255).astype(np.uint8)
        return gray, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    arr = frame if frame.dtype == np.uint8 else np.clip(frame, 0, 255).astype(np.uint8)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if color_order.upper() == "RGB" else arr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr


def _clamp_roi(cx: float, cy: float, w: float, h: float, fw: int, fh: int) -> tuple[int, int, int, int]:
    rw = max(8, min(int(round(w)), fw))
    rh = max(8, min(int(round(h)), fh))
    return max(0, min(int(round(cx - rw * 0.5)), fw - rw)), max(0, min(int(round(cy - rh * 0.5)), fh - rh)), rw, rh


def _compute_hist(bgr_patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
    return hist.flatten()


def _hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom <= 1e-8 else float(max(0.0, min(1.0, np.dot(a, b) / denom)))


def _seed_points(gray: np.ndarray, x0: int, y0: int, rw: int, rh: int) -> np.ndarray:
    pts = cv2.goodFeaturesToTrack(gray[y0 : y0 + rh, x0 : x0 + rw], maxCorners=18, qualityLevel=0.05, minDistance=4)
    if pts is not None and len(pts) >= 4:
        pts[:, 0, 0] += x0
        pts[:, 0, 1] += y0
        return pts.astype(np.float32)
    gx = np.linspace(x0 + rw * 0.25, x0 + rw * 0.75, 3)
    gy = np.linspace(y0 + rh * 0.25, y0 + rh * 0.75, 3)
    return np.array([[[x, y]] for y in gy for x in gx], dtype=np.float32)


class _TrackState:
    __slots__ = (
        "target_id", "label", "w", "h", "state", "cov", "template", "hist",
        "points", "confidence", "occluded", "last_seen_t", "initialized",
        "missed_frames", "pending_xy",
    )

    def __init__(self, tid: str, label: str, x: float, y: float, w: float, h: float, t: float) -> None:
        self.target_id, self.label = tid, label
        self.w, self.h = float(max(8.0, w)), float(max(8.0, h))
        self.state = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([25.0, 25.0, 2500.0, 2500.0])
        self.template: np.ndarray | None = None
        self.hist: np.ndarray | None = None
        self.points: np.ndarray | None = None
        self.confidence, self.occluded, self.last_seen_t = 1.0, False, float(t)
        self.initialized, self.missed_frames = False, 0
        self.pending_xy = (float(x), float(y))

    def predict(self, dt: float) -> tuple[float, float]:
        f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        q_v = 4000.0 * max(dt, 0.005)
        q = np.diag([1.0, 1.0, q_v, q_v])
        self.state = f @ self.state
        self.cov = f @ self.cov @ f.T + q
        return float(self.state[0]), float(self.state[1])

    def correct(self, mx: float, my: float, meas_var: float = 2.0) -> None:
        h_mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        y_res = np.array([mx, my], dtype=np.float64) - h_mat @ self.state
        s = h_mat @ self.cov @ h_mat.T + np.diag([meas_var, meas_var])
        k = self.cov @ h_mat.T @ np.linalg.inv(s)
        self.state = self.state + k @ y_res
        self.cov = (np.eye(4) - k @ h_mat) @ self.cov

    def snapshot(self) -> TrackedObject:
        return TrackedObject(
            target_id=self.target_id, label=self.label,
            x=float(self.state[0]), y=float(self.state[1]), w=self.w, h=self.h,
            vx=float(self.state[2]), vy=float(self.state[3]),
            confidence=float(max(0.0, min(1.0, self.confidence))),
            occluded=bool(self.occluded), last_seen_t=float(self.last_seen_t),
        )


class VisualTracker:
    """CPU-friendly multi-region visual tracker supporting up to 16 simultaneous targets."""

    def __init__(
        self,
        *,
        max_targets: int = 16,
        color_order: str = "BGR",
        match_threshold: float = 0.48,
        hist_weight: float = 0.45,
        lk_win_size: int = 15,
    ) -> None:
        self.max_targets = max(1, min(16, int(max_targets)))
        self.color_order = color_order.upper()
        self.match_threshold = float(match_threshold)
        self.hist_weight = float(max(0.0, min(1.0, hist_weight)))
        self._lk_params = dict(
            winSize=(lk_win_size, lk_win_size),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        self._tracks: dict[str, _TrackState] = {}
        self._next_idx = 1
        self._prev_gray: np.ndarray | None = None
        self._prev_bgr: np.ndarray | None = None
        self._last_t: float | None = None
        self._frame_size: tuple[int, int] | None = None

    def _init_appearance(self, tr: _TrackState, gray: np.ndarray, bgr: np.ndarray) -> None:
        fh, fw = gray.shape
        x0, y0, rw, rh = _clamp_roi(tr.pending_xy[0], tr.pending_xy[1], tr.w, tr.h, fw, fh)
        tr.template = bgr[y0 : y0 + rh, x0 : x0 + rw].copy()
        tr.hist = _compute_hist(tr.template)
        tr.points = _seed_points(gray, x0, y0, rw, rh)
        tr.state[:] = [x0 + rw * 0.5, y0 + rh * 0.5, 0.0, 0.0]
        tr.initialized = True

    def add_target(
        self, x: float, y: float, w: float = 40.0, h: float = 40.0,
        target_id: str | None = None, label: str = "",
    ) -> str:
        """Register a new target centered at `(x, y)` with size `(w, h)`."""
        tid = target_id if target_id is not None else f"t{self._next_idx}"
        if tid not in self._tracks and len(self._tracks) >= self.max_targets:
            raise ValueError(f"VisualTracker capacity reached ({self.max_targets} targets)")
        self._next_idx += 1
        tr = _TrackState(tid, label, x, y, w, h, self._last_t if self._last_t is not None else time.monotonic())
        if self._prev_gray is not None and self._prev_bgr is not None:
            self._init_appearance(tr, self._prev_gray, self._prev_bgr)
        self._tracks[tid] = tr
        return tid

    def remove(self, target_id: str) -> bool:
        return self._tracks.pop(target_id, None) is not None

    def clear(self) -> None:
        self._tracks.clear()
        self._prev_gray = self._prev_bgr = self._last_t = None

    def get(self, target_id: str) -> TrackedObject | None:
        tr = self._tracks.get(target_id)
        return tr.snapshot() if tr is not None else None

    def follow_target(self, target_id: str, *, normalized: bool = False) -> tuple[float, float] | None:
        """Return `(x, y)` center coords (pixel or `[0, 1]` normalized) for servo following."""
        tr = self._tracks.get(target_id)
        if tr is None:
            return None
        cx, cy = float(tr.state[0]), float(tr.state[1])
        if normalized and self._frame_size is not None:
            fw, fh = self._frame_size
            return (max(0.0, min(1.0, cx / fw)), max(0.0, min(1.0, cy / fh)))
        return (cx, cy)

    def _template_match(self, tr: _TrackState, bgr: np.ndarray, px: float, py: float, radius: float) -> tuple[float, float, float]:
        assert tr.template is not None and tr.hist is not None
        fh, fw = bgr.shape[:2]
        th, tw = tr.template.shape[:2]
        if th >= fh or tw >= fw:
            return px, py, 0.0
        sx0, sy0 = max(0, int(round(px - tw * 0.5 - radius))), max(0, int(round(py - th * 0.5 - radius)))
        sx1, sy1 = min(fw, int(round(px + tw * 0.5 + radius))), min(fh, int(round(py + th * 0.5 + radius)))
        search = bgr[sy0:sy1, sx0:sx1]
        if search.shape[0] < th or search.shape[1] < tw:
            return px, py, 0.0
        _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(search, tr.template, cv2.TM_CCOEFF_NORMED))
        patch = bgr[sy0 + max_loc[1] : sy0 + max_loc[1] + th, sx0 + max_loc[0] : sx0 + max_loc[0] + tw]
        score = (1.0 - self.hist_weight) * max(0.0, float(max_val)) + self.hist_weight * _hist_similarity(tr.hist, _compute_hist(patch))
        return float(sx0 + max_loc[0] + tw * 0.5), float(sy0 + max_loc[1] + th * 0.5), float(score)

    def _lk_estimate(self, tr: _TrackState, gray: np.ndarray) -> tuple[float, float] | None:
        if self._prev_gray is None or tr.points is None or len(tr.points) < 3:
            return None
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, tr.points, None, **self._lk_params)
        if nxt is None or status is None or int(np.sum(status.ravel() == 1)) < 3:
            return None
        delta = nxt[status.ravel() == 1] - tr.points[status.ravel() == 1]
        return float(tr.state[0] + np.median(delta[:, 0, 0])), float(tr.state[1] + np.median(delta[:, 0, 1]))

    def _score_point(self, tr: _TrackState, bgr: np.ndarray, cx: float, cy: float) -> float:
        assert tr.template is not None and tr.hist is not None
        fh, fw = bgr.shape[:2]
        x0, y0, rw, rh = _clamp_roi(cx, cy, tr.template.shape[1], tr.template.shape[0], fw, fh)
        patch = bgr[y0 : y0 + rh, x0 : x0 + rw]
        if patch.shape != tr.template.shape:
            return 0.0
        corr = float(cv2.matchTemplate(patch, tr.template, cv2.TM_CCOEFF_NORMED)[0, 0])
        return (1.0 - self.hist_weight) * max(0.0, corr) + self.hist_weight * _hist_similarity(tr.hist, _compute_hist(patch))

    def update(self, frame: np.ndarray, t_mono: float | None = None) -> list[TrackedObject]:
        """Advance all active tracks with a new BGR/RGB frame and return snapshots."""
        ts = time.monotonic() if t_mono is None else float(t_mono)
        gray, bgr = _to_gray_bgr(frame, self.color_order)
        fh, fw = gray.shape
        self._frame_size = (fw, fh)
        dt = 1.0 / 60.0 if self._last_t is None else max(1e-3, min(0.5, ts - self._last_t))

        results: list[TrackedObject] = []
        for tr in self._tracks.values():
            if not tr.initialized:
                self._init_appearance(tr, gray, bgr)
                tr.last_seen_t = ts
                results.append(tr.snapshot())
                continue

            px, py = tr.predict(dt)
            speed = float(np.hypot(tr.state[2], tr.state[3]))
            radius = min(max(fw, fh) * 0.4, max(tr.w, tr.h) * 0.9 + speed * dt + 18.0 + tr.missed_frames * 6.0)
            tx, ty, t_score = self._template_match(tr, bgr, px, py, radius)
            lk_xy = None if tr.occluded else self._lk_estimate(tr, gray)
            lk_score = self._score_point(tr, bgr, lk_xy[0], lk_xy[1]) if lk_xy is not None else 0.0
            if lk_xy is not None and lk_score >= max(self.match_threshold, t_score - 0.08):
                mx, my, score = lk_xy[0], lk_xy[1], lk_score
            else:
                mx, my, score = tx, ty, t_score

            if score >= self.match_threshold:
                if tr.occluded:
                    tr.state[0], tr.state[1] = mx, my
                else:
                    tr.correct(mx, my, meas_var=2.0 if score > 0.78 else 6.0)
                tr.occluded, tr.missed_frames, tr.last_seen_t = False, 0, ts
                tr.confidence = min(1.0, 0.45 * tr.confidence + 0.55 * score)
                x0, y0, rw, rh = _clamp_roi(tr.state[0], tr.state[1], tr.w, tr.h, fw, fh)
                tr.points = _seed_points(gray, x0, y0, rw, rh)
            else:
                tr.occluded, tr.missed_frames, tr.points = True, tr.missed_frames + 1, None
                tr.confidence = max(0.05, tr.confidence * 0.92)
                tr.state[0], tr.state[1] = max(0.0, min(float(fw - 1), px)), max(0.0, min(float(fh - 1), py))
            results.append(tr.snapshot())

        self._prev_gray, self._prev_bgr, self._last_t = gray, bgr, ts
        return results
