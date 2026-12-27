"""General-purpose obstacle mask extraction for visual path planning."""
from __future__ import annotations

import cv2
import numpy as np


def _sample_region_colors(lab: np.ndarray, cx: float, cy: float, inner_r: int, outer_r: int) -> np.ndarray:
    """Return LAB pixels inside an annulus around `(cx, cy)`."""
    h, w = lab.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - outer_r), min(w, ix + outer_r + 1)
    y0, y1 = max(0, iy - outer_r), min(h, iy + outer_r + 1)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 3), dtype=np.float32)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - ix) ** 2 + (yy - iy) ** 2
    ring = (dist2 >= inner_r * inner_r) & (dist2 <= outer_r * outer_r)
    pts = lab[y0:y1, x0:x1][ring]
    return pts.astype(np.float32) if pts.size else np.empty((0, 3), dtype=np.float32)


def _estimate_background_lab(
    lab: np.ndarray,
    start_px: tuple[float, float],
    goal_px: tuple[float, float],
    *,
    color_dist_thresh: float,
) -> np.ndarray:
    """Estimate traversable background LAB color from endpoint neighborhoods or image border."""
    h, w = lab.shape[:2]
    s_pts = _sample_region_colors(lab, start_px[0], start_px[1], inner_r=4, outer_r=18)
    g_pts = _sample_region_colors(lab, goal_px[0], goal_px[1], inner_r=4, outer_r=18)
    if s_pts.size and g_pts.size:
        s_med = np.median(s_pts, axis=0)
        g_med = np.median(g_pts, axis=0)
        if float(np.linalg.norm(s_med - g_med)) <= color_dist_thresh * 1.25:
            return ((s_med + g_med) * 0.5).astype(np.float32)
    bw = max(1, min(6, w // 20))
    bh = max(1, min(6, h // 20))
    border = np.concatenate(
        [
            lab[:bh, :].reshape(-1, 3),
            lab[h - bh :, :].reshape(-1, 3),
            lab[:, :bw].reshape(-1, 3),
            lab[:, w - bw :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    return np.median(border, axis=0).astype(np.float32)


def extract_obstacle_mask(
    bgr: np.ndarray,
    start_px: tuple[float, float],
    goal_px: tuple[float, float],
    *,
    dilate_px: int = 2,
    clear_radius_px: int = 10,
    color_dist_thresh: float = 28.0,
) -> np.ndarray:
    """Segment obstacle/barrier pixels between `start_px` and `goal_px` into a binary uint8 mask.

    Uses LAB foreground/background contrast combined with Canny edges, then clears small
    circular neighborhoods around `start_px` and `goal_px` so `VisualPathPlanner` can route cleanly.
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("extract_obstacle_mask requires a non-empty image")
    if bgr.ndim == 2:
        gray = bgr if bgr.dtype == np.uint8 else np.clip(bgr, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        img = bgr[:, :, :3] if bgr.shape[2] == 4 else bgr
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = _estimate_background_lab(lab, start_px, goal_px, color_dist_thresh=color_dist_thresh)

    dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
    fg_mask = (dist > float(color_dist_thresh)).astype(np.uint8) * 255

    # Catch thin high-contrast outlines or walls whose interior matches the background.
    edges = cv2.Canny(gray, 50, 140)
    mask = cv2.bitwise_or(fg_mask, edges)

    # Remove isolated single-pixel JPEG speckle while preserving thin continuous barriers.
    if dilate_px > 0:
        k = max(3, int(dilate_px) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)

    # Clear small neighborhoods around start and goal so endpoints remain routable.
    r = max(2, int(clear_radius_px))
    sx, sy = max(0, min(w - 1, int(round(start_px[0])))), max(0, min(h - 1, int(round(start_px[1]))))
    gx, gy = max(0, min(w - 1, int(round(goal_px[0])))), max(0, min(h - 1, int(round(goal_px[1]))))
    cv2.circle(mask, (sx, sy), r, 0, -1)
    cv2.circle(mask, (gx, gy), r, 0, -1)
    return mask
