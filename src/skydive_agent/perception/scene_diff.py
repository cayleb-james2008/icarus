"""Fast frame-pair diff returning changed boxes, coverage ratio, centroid, and summary."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SceneDiffResult:
    """Structured diff between two frames."""

    changed_boxes: list[tuple[int, int, int, int]]  # (x, y, w, h), largest first
    changed_ratio: float
    dominant_centroid: tuple[float, float] | None
    summary: str


def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.size == 0 or arr.ndim not in (2, 3):
        raise ValueError("Frame must be a non-empty 2D or 3D numpy array")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def _quadrant(cx: float, cy: float, w: int, h: int) -> str:
    horiz = "left" if cx < w / 3 else ("right" if cx > (2 * w) / 3 else "center")
    vert = "top" if cy < h / 3 else ("bottom" if cy > (2 * h) / 3 else "center")
    if horiz == "center" and vert == "center":
        return "center"
    if vert == "center":
        return horiz
    if horiz == "center":
        return vert
    return f"{vert}-{horiz}"


class SceneDiff:
    """Compares `before` and `after` frames to locate and summarize visual changes."""

    def compare(
        self,
        before: np.ndarray,
        after: np.ndarray,
        *,
        threshold: int = 18,
        min_area: int = 64,
        merge_kernel: int = 9,
        max_boxes: int = 12,
    ) -> SceneDiffResult:
        """Return changed bounding boxes, changed pixel ratio, centroid, and summary."""
        a = _normalize_frame(before)
        b = _normalize_frame(after)
        if a.shape[:2] != b.shape[:2]:
            a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        if a.ndim != b.ndim:
            if a.ndim == 2:
                a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
            else:
                b = cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)

        diff = cv2.absdiff(a, b)
        mag = np.max(diff, axis=2) if diff.ndim == 3 else diff
        _, mask = cv2.threshold(mag, int(threshold), 255, cv2.THRESH_BINARY)

        ksize = max(1, int(merge_kernel) | 1)
        if ksize >= 3:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
            clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        else:
            clean = mask

        h, w = b.shape[:2]
        changed_ratio = float(np.count_nonzero(mask)) / float(h * w)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, tuple[int, int, int, int]]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area >= int(min_area):
                boxes.append((area, (int(x), int(y), int(bw), int(bh))))
        boxes.sort(key=lambda item: item[0], reverse=True)
        top_boxes = [box for _, box in boxes[: max(1, int(max_boxes))]]

        if not top_boxes:
            if changed_ratio > 0.001:
                summary = f"Minor change ({changed_ratio * 100:.2f}% pixels, no box >= {min_area}px^2)"
            else:
                summary = "No significant visual change"
            return SceneDiffResult(
                changed_boxes=[],
                changed_ratio=changed_ratio,
                dominant_centroid=None,
                summary=summary,
            )

        dx, dy, dw, dh = top_boxes[0]
        centroid = (dx + dw * 0.5, dy + dh * 0.5)
        loc = _quadrant(centroid[0], centroid[1], w, h)
        pct = changed_ratio * 100.0
        n = len(top_boxes)
        region_word = "region" if n == 1 else "regions"
        summary = f"{n} changed {region_word} ({pct:.1f}% of frame); dominant at {loc} ({dw}x{dh}px)"
        return SceneDiffResult(
            changed_boxes=top_boxes,
            changed_ratio=changed_ratio,
            dominant_centroid=centroid,
            summary=summary,
        )
