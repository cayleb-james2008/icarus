"""Collision-free smooth path planning over 2D binary obstacle/hazard masks."""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

Point = tuple[float, float]


@dataclass(frozen=True)
class PlannedPath:
    """Result returned by `VisualPathPlanner.plan`."""

    waypoints: list[Point]
    length_px: float
    collision_free: bool
    truncated: bool
    latency_ms: float


def _path_length(pts: list[Point]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _segment_free(mask: np.ndarray, p0: Point, p1: Point) -> bool:
    h, w = mask.shape
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    steps = max(2, int(math.ceil(dist)))
    xs = np.clip(np.rint(np.linspace(p0[0], p1[0], steps)).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(np.linspace(p0[1], p1[1], steps)).astype(np.int32), 0, h - 1)
    return not bool(np.any(mask[ys, xs]))


def _is_path_free(mask: np.ndarray, pts: list[Point]) -> bool:
    if len(pts) < 2:
        h, w = mask.shape
        if not pts:
            return False
        x = max(0, min(w - 1, int(round(pts[0][0]))))
        y = max(0, min(h - 1, int(round(pts[0][1]))))
        return not bool(mask[y, x])
    return all(_segment_free(mask, pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _chaikin_smooth(pts: list[Point], iterations: int = 2) -> list[Point]:
    out = pts
    for _ in range(iterations):
        if len(out) < 3:
            break
        nxt: list[Point] = [out[0]]
        for i in range(len(out) - 1):
            ax, ay = out[i]
            bx, by = out[i + 1]
            nxt.append((0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by))
            nxt.append((0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by))
        nxt.append(out[-1])
        out = nxt
    return out


def _resample(pts: list[Point], step_px: float, max_length: float | None) -> tuple[list[Point], bool]:
    if len(pts) < 2:
        return list(pts), False
    step = max(1.0, float(step_px))
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    total = cum[-1]
    if total <= 1e-6:
        return [pts[0], pts[-1]], False

    truncated = False
    limit = total
    if max_length is not None and total > float(max_length):
        limit = max(0.0, float(max_length))
        truncated = True

    samples = list(np.arange(0.0, limit, step, dtype=np.float64))
    if not samples or abs(samples[-1] - limit) > 1e-3:
        samples.append(limit)

    out: list[Point] = []
    seg = 0
    for s in samples:
        while seg < len(cum) - 2 and cum[seg + 1] < s:
            seg += 1
        d0, d1 = cum[seg], cum[seg + 1]
        t = 0.0 if d1 <= d0 else (s - d0) / (d1 - d0)
        ax, ay = pts[seg]
        bx, by = pts[seg + 1]
        out.append((ax + t * (bx - ax), ay + t * (by - ay)))
    return out, truncated


def _astar(
    blocked: np.ndarray,
    dist_map: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    clearance_weight: float,
) -> list[tuple[int, int]] | None:
    h, w = blocked.shape
    sx, sy = start
    gx, gy = goal
    if blocked[sy, sx] or blocked[gy, gx]:
        return None

    moves = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, math.sqrt2 if hasattr(math, "sqrt2") else 1.41421356237),
        (1, -1, 1.41421356237), (-1, 1, 1.41421356237), (-1, -1, 1.41421356237),
    ]
    g_score = np.full((h, w), np.inf, dtype=np.float64)
    g_score[sy, sx] = 0.0
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, float, int, int]] = [(math.hypot(gx - sx, gy - sy), 0.0, sx, sy)]

    while heap:
        _, cur_g, x, y = heapq.heappop(heap)
        if x == gx and y == gy:
            path = [(gx, gy)]
            cur = (gx, gy)
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path
        if cur_g > g_score[y, x] + 1e-9:
            continue
        for dx, dy, cost in moves:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and not blocked[ny, nx]:
                if dx != 0 and dy != 0 and (blocked[y, nx] or blocked[ny, x]):
                    continue
                penalty = clearance_weight / (float(dist_map[ny, nx]) + 1.0)
                ng = cur_g + cost + penalty
                if ng < g_score[ny, nx]:
                    g_score[ny, nx] = ng
                    parent[(nx, ny)] = (x, y)
                    h_val = math.hypot(gx - nx, gy - ny)
                    heapq.heappush(heap, (ng + h_val, ng, nx, ny))
    return None


def _shortcut_path(mask: np.ndarray, pts: list[Point]) -> list[Point]:
    if len(pts) < 3:
        return pts
    out: list[Point] = [pts[0]]
    idx = 0
    while idx < len(pts) - 1:
        nxt = len(pts) - 1
        while nxt > idx + 1 and not _segment_free(mask, pts[idx], pts[nxt]):
            nxt -= 1
        out.append(pts[nxt])
        idx = nxt
    return out


class VisualPathPlanner:
    """Distance-transform A* + Chaikin smoothing + arc-length resampling."""

    def __init__(self, *, clearance_weight: float = 2.0, smooth_iterations: int = 2) -> None:
        self.clearance_weight = float(max(0.0, clearance_weight))
        self.smooth_iterations = max(0, int(smooth_iterations))

    def plan(
        self,
        obstacle_mask: np.ndarray,
        start: Point,
        goal: Point,
        *,
        max_length: float | None = None,
        clearance_px: float = 4.0,
        step_px: float = 6.0,
        grid_step: int | None = None,
    ) -> PlannedPath:
        """Compute a smooth collision-free path from `start` to `goal` avoiding nonzero mask pixels."""
        t0 = time.perf_counter()
        full_mask = np.asarray(obstacle_mask) > 0
        if full_mask.ndim != 2:
            raise ValueError("obstacle_mask must be a 2D array")
        h, w = full_mask.shape

        sx_f = float(max(0.0, min(w - 1, start[0])))
        sy_f = float(max(0.0, min(h - 1, start[1])))
        gx_f = float(max(0.0, min(w - 1, goal[0])))
        gy_f = float(max(0.0, min(h - 1, goal[1])))

        if grid_step is None:
            scale = max(1, int(math.ceil(max(h, w) / 140.0)))
        else:
            scale = max(1, int(grid_step))

        if scale > 1:
            gw = max(2, int(math.ceil(w / scale)))
            gh = max(2, int(math.ceil(h / scale)))
            coarse = cv2.resize(full_mask.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_AREA) > 0
        else:
            gw, gh = w, h
            coarse = full_mask

        dist_map = distance_transform_edt(~coarse)
        clear_cells = max(0.0, float(clearance_px) / scale)
        blocked = coarse | (dist_map < clear_cells)

        gs = (max(0, min(gw - 1, int(round(sx_f / scale)))), max(0, min(gh - 1, int(round(sy_f / scale)))))
        gg = (max(0, min(gw - 1, int(round(gx_f / scale)))), max(0, min(gh - 1, int(round(gy_f / scale)))))

        raw_path: list[tuple[int, int]] | None = None
        if not blocked[gs[1], gs[0]] and not blocked[gg[1], gg[0]]:
            raw_path = _astar(blocked, dist_map, gs, gg, self.clearance_weight)
        if raw_path is None:
            # Retry on raw obstacle mask if clearance margin pinched the corridor or endpoints.
            raw_path = _astar(coarse, dist_map, gs, gg, self.clearance_weight * 0.5)

        if raw_path is None:
            latency = (time.perf_counter() - t0) * 1000.0
            return PlannedPath(waypoints=[], length_px=0.0, collision_free=False, truncated=False, latency_ms=latency)

        pts: list[Point] = [(float(x * scale), float(y * scale)) for x, y in raw_path]
        pts[0] = (sx_f, sy_f)
        pts[-1] = (gx_f, gy_f)

        short = _shortcut_path(full_mask, pts)
        chosen = short if _is_path_free(full_mask, short) else pts

        smoothed = _chaikin_smooth(chosen, self.smooth_iterations)
        if _is_path_free(full_mask, smoothed):
            chosen = smoothed
        else:
            for iters in range(self.smooth_iterations - 1, 0, -1):
                cand = _chaikin_smooth(chosen, iters)
                if _is_path_free(full_mask, cand):
                    chosen = cand
                    break

        resampled, truncated = _resample(chosen, step_px, max_length)
        free = _is_path_free(full_mask, resampled)
        if not free and _is_path_free(full_mask, chosen):
            resampled, truncated = _resample(chosen, max(1.0, step_px * 0.5), max_length)
            free = _is_path_free(full_mask, resampled)

        length = _path_length(resampled)
        latency = (time.perf_counter() - t0) * 1000.0
        return PlannedPath(
            waypoints=resampled,
            length_px=float(length),
            collision_free=bool(free),
            truncated=bool(truncated),
            latency_ms=float(latency),
        )
