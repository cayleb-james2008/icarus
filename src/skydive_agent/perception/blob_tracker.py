"""General-purpose multi-object mutual-exclusion tracker with Kalman + Hungarian assignment."""
from __future__ import annotations

import math, time
from dataclasses import dataclass

import cv2, numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackedBlob:
    """Snapshot of a tracked foreground blob with normalized `0..1000` coords and settle flag."""

    blob_id: str; x: float; y: float; nx: float; ny: float
    vx: float; vy: float; w: float; h: float; area: float
    marked: bool; settled: bool; confidence: float; last_seen_t: float


@dataclass(frozen=True)
class _Detection:
    x: float; y: float; w: float; h: float; area: float


class _BlobState:
    __slots__ = ("blob_id", "state", "cov", "w", "h", "area", "missed_frames", "still_frames", "last_seen_t", "confidence", "prev_pos")

    def __init__(self, blob_id: str, det: _Detection, t_mono: float) -> None:
        self.blob_id = blob_id
        self.state = np.array([det.x, det.y, 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([16.0, 16.0, 2500.0, 2500.0])
        self.w, self.h, self.area = det.w, det.h, det.area
        self.missed_frames, self.still_frames, self.last_seen_t, self.confidence = 0, 0, float(t_mono), 1.0
        self.prev_pos = (float(det.x), float(det.y))

    def predict(self, dt: float) -> tuple[float, float]:
        f = np.array([[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        q_v = 2400.0 * max(dt, 0.005)
        self.state, self.cov = f @ self.state, f @ self.cov @ f.T + np.diag([1.0, 1.0, q_v, q_v])
        return float(self.state[0]), float(self.state[1])

    def correct(self, det: _Detection, t_mono: float, *, settle_px: float) -> None:
        px, py = self.prev_pos
        h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        s = h_mat @ self.cov @ h_mat.T + np.diag([2.5, 2.5])
        k = self.cov @ h_mat.T @ np.linalg.inv(s)
        self.state = self.state + k @ (np.array([det.x, det.y], dtype=np.float64) - h_mat @ self.state)
        self.cov = (np.eye(4) - k @ h_mat) @ self.cov
        self.w, self.h, self.area = 0.7 * self.w + 0.3 * det.w, 0.7 * self.h + 0.3 * det.h, 0.7 * self.area + 0.3 * det.area
        self.missed_frames, self.last_seen_t, self.confidence = 0, float(t_mono), min(1.0, self.confidence + 0.1)
        self.still_frames = self.still_frames + 1 if math.hypot(det.x - px, det.y - py) <= settle_px else 0
        self.prev_pos = (float(det.x), float(det.y))

    def snapshot(self, fw: int, fh: int, *, marked: bool, settle_count: int) -> TrackedBlob:
        x, y = float(self.state[0]), float(self.state[1])
        nx = max(0.0, min(1000.0, x / max(1, fw - 1) * 1000.0))
        ny = max(0.0, min(1000.0, y / max(1, fh - 1) * 1000.0))
        return TrackedBlob(
            self.blob_id, x, y, round(nx, 1), round(ny, 1),
            float(self.state[2]), float(self.state[3]), self.w, self.h, self.area,
            marked, self.still_frames >= settle_count, round(max(0.0, min(1.0, self.confidence)), 3), self.last_seen_t,
        )


def _detect_blobs(
    bgr: np.ndarray, *, roi: tuple[int, int, int, int] | None,
    min_area: float, max_area: float | None, color_thresh: float,
) -> list[_Detection]:
    """Detect foreground blobs via LAB distance from the region's median background color."""
    fh, fw = bgr.shape[:2]
    if roi is not None:
        rx, ry, rw, rh = roi
        x0, y0 = max(0, min(fw - 1, int(rx))), max(0, min(fh - 1, int(ry)))
        x1, y1 = max(x0 + 1, min(fw, x0 + max(1, int(rw)))), max(y0 + 1, min(fh, y0 + max(1, int(rh))))
        crop = bgr[y0:y1, x0:x1]
    else:
        x0, y0, crop = 0, 0, bgr

    if crop.ndim == 2:
        gray = crop if crop.dtype == np.uint8 else np.clip(crop, 0, 255).astype(np.uint8)
        mask = (np.abs(gray.astype(np.float32) - float(np.median(gray))) > color_thresh).astype(np.uint8) * 255
    else:
        img = crop[:, :, :3] if crop.shape[2] == 4 else crop
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        bg = np.median(lab.reshape(-1, 3), axis=0)
        mask = (np.linalg.norm(lab - bg[None, None, :], axis=2) > color_thresh).astype(np.uint8) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cap_area = max_area if max_area is not None else float(crop.shape[0] * crop.shape[1]) * 0.45
    dets: list[_Detection] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > cap_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        m = cv2.moments(cnt)
        cx, cy = (float(m["m10"] / m["m00"]) + x0, float(m["m01"] / m["m00"]) + y0) if m["m00"] > 1e-5 else (bx + bw * 0.5 + x0, by + bh * 0.5 + y0)
        dets.append(_Detection(cx, cy, float(bw), float(bh), area))
    return dets


class MultiBlobTracker:
    """Identical-object tracker using Kalman velocity prediction and Hungarian matching."""

    def __init__(
        self, *, min_area: float = 64.0, max_area: float | None = None, color_thresh: float = 24.0,
        max_match_dist_px: float = 95.0, max_missed_frames: int = 18, settle_px: float = 2.5, settle_frames: int = 4,
    ) -> None:
        self.min_area, self.max_area = float(min_area), (float(max_area) if max_area is not None else None)
        self.color_thresh, self.max_match_dist_px = float(color_thresh), float(max_match_dist_px)
        self.max_missed_frames, self.settle_px, self.settle_frames = max(1, int(max_missed_frames)), float(settle_px), max(1, int(settle_frames))
        self._tracks: dict[str, _BlobState] = {}
        self._marked_id: str | None = None
        self._roi: tuple[int, int, int, int] | None = None
        self._next_id, self._last_t, self._frame_size = 1, None, (1, 1)

    @property
    def active(self) -> bool:
        return bool(self._tracks)

    def clear(self) -> None:
        self._tracks.clear(); self._marked_id = self._roi = self._last_t = None

    def remove(self, blob_id: str) -> bool:
        if self._marked_id == blob_id:
            self._marked_id = None
        return self._tracks.pop(blob_id, None) is not None

    def mark(self, x: float, y: float, *, max_dist_px: float = 120.0) -> str | None:
        """Mark the tracked blob closest to pixel `(x, y)`."""
        best_id, best_d = None, float(max_dist_px)
        for bid, tr in self._tracks.items():
            if (d := math.hypot(tr.state[0] - float(x), tr.state[1] - float(y))) <= best_d:
                best_d, best_id = d, bid
        if best_id is not None:
            self._marked_id = best_id
        return best_id

    def seed_and_mark(
        self, bgr: np.ndarray, mark_xy: tuple[float, float], *,
        roi: tuple[int, int, int, int] | None = None, t_mono: float | None = None,
    ) -> str | None:
        """Detect all blobs in `bgr` (optionally inside `roi`), initialize tracks, and mark one."""
        self.clear()
        ts = time.monotonic() if t_mono is None else float(t_mono)
        self._frame_size, self._roi, self._last_t = (int(bgr.shape[1]), int(bgr.shape[0])), roi, ts
        for det in _detect_blobs(bgr, roi=roi, min_area=self.min_area, max_area=self.max_area, color_thresh=self.color_thresh):
            bid = f"b{self._next_id}"; self._next_id += 1
            self._tracks[bid] = _BlobState(bid, det, ts)
        return self.mark(mark_xy[0], mark_xy[1])

    def update(self, bgr: np.ndarray, *, t_mono: float | None = None) -> list[TrackedBlob]:
        """Predict Kalman positions, solve mutual-exclusion Hungarian assignment, and return snapshots."""
        if not self._tracks:
            return []
        ts = time.monotonic() if t_mono is None else float(t_mono)
        dt = 1.0 / 30.0 if self._last_t is None else max(0.002, min(0.5, ts - self._last_t))
        self._last_t = ts
        fh, fw = int(bgr.shape[0]), int(bgr.shape[1])
        self._frame_size = (fw, fh)
        track_ids = list(self._tracks.keys())
        preds = [self._tracks[tid].predict(dt) for tid in track_ids]
        dets = _detect_blobs(bgr, roi=self._roi, min_area=self.min_area, max_area=self.max_area, color_thresh=self.color_thresh)

        matched: set[int] = set()
        if dets:
            big = 1e6
            cost = np.full((len(track_ids), len(dets)), big, dtype=np.float64)
            for ti, (px, py) in enumerate(preds):
                tr = self._tracks[track_ids[ti]]
                for di, det in enumerate(dets):
                    if (dist := math.hypot(det.x - px, det.y - py)) <= self.max_match_dist_px:
                        cost[ti, di] = dist + 10.0 * min(abs(det.area - tr.area) / max(tr.area, 1.0), 2.0)
            for ti, di in zip(*linear_sum_assignment(cost)):
                if cost[ti, di] < big * 0.5:
                    self._tracks[track_ids[ti]].correct(dets[di], ts, settle_px=self.settle_px)
                    matched.add(int(ti))

        for ti, tid in enumerate(track_ids):
            if ti not in matched:
                tr = self._tracks[tid]
                tr.missed_frames += 1; tr.confidence = max(0.0, tr.confidence - 0.12)
                if tr.missed_frames > self.max_missed_frames:
                    self.remove(tid)

        return [tr.snapshot(fw, fh, marked=(bid == self._marked_id), settle_count=self.settle_frames) for bid, tr in self._tracks.items()]

    def get_marked(self) -> TrackedBlob | None:
        tr = self._tracks.get(self._marked_id) if self._marked_id else None
        return None if tr is None else tr.snapshot(self._frame_size[0], self._frame_size[1], marked=True, settle_count=self.settle_frames)
