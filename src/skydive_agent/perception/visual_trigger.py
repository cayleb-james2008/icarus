"""Low-latency general-purpose visual event trigger engine."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from .object_tracker import TrackedObject


@dataclass
class TriggerRule:
    """Parameterized visual-event trigger rule."""

    rule_id: str
    kind: str  # motion_spike | color_flash | region_appear | boundary_cross
    roi: tuple[int, int, int, int] | None = None
    threshold: float = 0.0
    cooldown_s: float = 0.5
    one_shot: bool = False
    target_id: str | None = None
    axis: str = "x"
    direction: str = "any"  # pos | neg | any
    target_color: tuple[float, float, float] | None = None
    color_space: str = "rgb"  # rgb | bgr | hsv
    template: np.ndarray | None = None
    callback: Callable[["TriggerRule", "TriggerEvent"], Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TriggerEvent:
    """Event payload emitted when a `TriggerRule` fires."""

    rule_id: str
    kind: str
    t_mono: float
    score: float
    detail: dict[str, Any]


def _crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return frame
    fh, fw = frame.shape[:2]
    x, y, w, h = roi
    x0, y0 = max(0, min(int(x), fw - 1)), max(0, min(int(y), fh - 1))
    return frame[y0 : max(y0 + 1, min(int(y + h), fh)), x0 : max(x0 + 1, min(int(x + w), fw))]


def _convert_color(patch: np.ndarray, input_order: str, target_space: str) -> np.ndarray:
    if patch.ndim == 2:
        return patch.astype(np.float32)
    arr, ts, src = patch[:, :, :3], target_space.lower(), input_order.upper()
    if ts == "hsv":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2HSV if src == "RGB" else cv2.COLOR_BGR2HSV).astype(np.float32)
    if ts == "rgb" and src == "BGR":
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32)
    if ts == "bgr" and src == "RGB":
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR).astype(np.float32)
    return arr.astype(np.float32)


def _to_gray(patch: np.ndarray) -> np.ndarray:
    return patch if patch.ndim == 2 else cv2.cvtColor(patch[:, :, :3], cv2.COLOR_BGR2GRAY)


class VisualTriggerEngine:
    """Evaluates general visual cues synchronously with `<15 ms` per-frame overhead."""

    VALID_KINDS = frozenset({"motion_spike", "color_flash", "region_appear", "boundary_cross"})

    def __init__(
        self,
        *,
        color_order: str = "BGR",
        on_trigger: Callable[[TriggerRule, TriggerEvent], Any] | None = None,
    ) -> None:
        self.color_order = color_order.upper()
        self._on_trigger = on_trigger
        self._rules: dict[str, TriggerRule] = {}
        self._last_fired: dict[str, float] = {}
        self._done: set[str] = set()
        self._prev_frame: np.ndarray | None = None
        self._prev_luma: dict[str, float] = {}
        self._prev_coord: dict[str, float] = {}
        self._next_id = 1

    def add_rule(self, rule: TriggerRule) -> str:
        if rule.kind not in self.VALID_KINDS:
            raise ValueError(f"Unknown trigger kind: {rule.kind!r}")
        self._rules[rule.rule_id] = rule
        self._done.discard(rule.rule_id)
        return rule.rule_id

    def watch_cue(
        self, kind: str, *, roi: tuple[int, int, int, int] | None = None,
        threshold: float = 0.0, cooldown_s: float = 0.5, one_shot: bool = False,
        target_id: str | None = None, axis: str = "x", direction: str = "any",
        target_color: tuple[float, float, float] | None = None, color_space: str = "rgb",
        template: np.ndarray | None = None,
        callback: Callable[[TriggerRule, TriggerEvent], Any] | None = None,
        rule_id: str | None = None, metadata: dict[str, Any] | None = None,
    ) -> str:
        """Register a parameterized cue rule and return its `rule_id`."""
        rid = rule_id if rule_id is not None else f"cue_{self._next_id}"
        self._next_id += 1
        return self.add_rule(TriggerRule(
            rule_id=rid, kind=kind, roi=roi, threshold=float(threshold),
            cooldown_s=max(0.0, float(cooldown_s)), one_shot=bool(one_shot),
            target_id=target_id, axis=axis.lower(), direction=direction.lower(),
            target_color=target_color, color_space=color_space.lower(),
            template=template, callback=callback, metadata=dict(metadata or {}),
        ))

    def remove_rule(self, rule_id: str) -> bool:
        self._last_fired.pop(rule_id, None)
        self._prev_luma.pop(rule_id, None)
        self._prev_coord.pop(rule_id, None)
        self._done.discard(rule_id)
        return self._rules.pop(rule_id, None) is not None

    def clear(self) -> None:
        self._rules.clear()
        self._last_fired.clear()
        self._prev_luma.clear()
        self._prev_coord.clear()
        self._done.clear()
        self._prev_frame = None

    def _eval_rule(
        self, rule: TriggerRule, frame: np.ndarray, tracked_map: dict[str, TrackedObject],
    ) -> tuple[bool, float, dict[str, Any]]:
        patch = _crop_roi(frame, rule.roi)

        if rule.kind == "motion_spike":
            if self._prev_frame is None or self._prev_frame.shape != frame.shape:
                return False, 0.0, {}
            mad = float(np.mean(np.abs(patch.astype(np.float32) - _crop_roi(self._prev_frame, rule.roi).astype(np.float32))))
            return mad > rule.threshold, mad, {"mad": mad}

        if rule.kind == "color_flash":
            if rule.target_color is not None:
                conv = _convert_color(patch, self.color_order, rule.color_space)
                mean_c = np.mean(conv.reshape(-1, conv.shape[-1] if conv.ndim == 3 else 1), axis=0)
                dist = float(np.linalg.norm(mean_c - np.asarray(rule.target_color, dtype=np.float32)))
                return dist <= (rule.threshold if rule.threshold > 0.0 else 35.0), max(0.0, 255.0 - dist), {"distance": dist}
            luma = float(np.mean(_to_gray(patch)))
            prev = self._prev_luma.get(rule.rule_id)
            self._prev_luma[rule.rule_id] = luma
            if prev is None:
                return False, 0.0, {"luma": luma}
            jump = abs(luma - prev)
            return jump > rule.threshold, jump, {"jump": jump, "luma": luma}

        if rule.kind == "region_appear":
            if rule.template is not None:
                tpl = rule.template
                if patch.shape[0] < tpl.shape[0] or patch.shape[1] < tpl.shape[1]:
                    return False, 0.0, {}
                p_cmp = patch[:, :, :3] if (patch.ndim == 3 and tpl.ndim == 3) else _to_gray(patch)
                t_cmp = tpl[:, :, :3] if (patch.ndim == 3 and tpl.ndim == 3) else _to_gray(tpl)
                _, max_val, _, max_loc = cv2.minMaxLoc(cv2.matchTemplate(p_cmp, t_cmp, cv2.TM_CCOEFF_NORMED))
                return float(max_val) >= (rule.threshold if rule.threshold > 0.0 else 0.75), float(max_val), {"max_val": float(max_val), "loc": max_loc}
            density = float(np.mean(cv2.Canny(_to_gray(patch), 60, 150) > 0))
            return density >= (rule.threshold if rule.threshold > 0.0 else 0.05), density, {"edge_density": density}

        if rule.kind == "boundary_cross":
            coord: float | None = None
            if rule.target_id is not None:
                obj = tracked_map.get(rule.target_id)
                if obj is not None:
                    coord = float(obj.x if rule.axis == "x" else obj.y)
            else:
                ys, xs = np.nonzero(_to_gray(patch) > 20)
                if len(xs):
                    ox, oy = (rule.roi[0], rule.roi[1]) if rule.roi is not None else (0, 0)
                    coord = float(np.mean(xs) + ox) if rule.axis == "x" else float(np.mean(ys) + oy)
            if coord is None:
                return False, 0.0, {}
            prev_c = self._prev_coord.get(rule.rule_id)
            self._prev_coord[rule.rule_id] = coord
            if prev_c is None:
                return False, 0.0, {"coord": coord}
            cp, cn = prev_c < rule.threshold <= coord, prev_c > rule.threshold >= coord
            hit = cp if rule.direction == "pos" else (cn if rule.direction == "neg" else (cp or cn))
            return hit, coord, {"prev": prev_c, "coord": coord, "axis": rule.axis}

        return False, 0.0, {}

    def evaluate(
        self, frame: np.ndarray, t_mono: float | None = None,
        tracked: Iterable[TrackedObject] | dict[str, TrackedObject] | None = None,
    ) -> list[TriggerEvent]:
        """Evaluate all active rules against `frame` and synchronously fire callbacks."""
        ts = time.monotonic() if t_mono is None else float(t_mono)
        tracked_map = {} if tracked is None else (tracked if isinstance(tracked, dict) else {o.target_id: o for o in tracked})
        events: list[TriggerEvent] = []
        for rid, rule in list(self._rules.items()):
            if rid in self._done:
                continue
            fired, score, detail = self._eval_rule(rule, frame, tracked_map)
            if not fired:
                continue
            last_t = self._last_fired.get(rid)
            if last_t is not None and (ts - last_t) < rule.cooldown_s:
                continue
            self._last_fired[rid] = ts
            if rule.one_shot:
                self._done.add(rid)
            event = TriggerEvent(rule_id=rid, kind=rule.kind, t_mono=ts, score=float(score), detail=detail)
            events.append(event)
            if rule.callback is not None:
                rule.callback(rule, event)
            if self._on_trigger is not None:
                self._on_trigger(rule, event)
        self._prev_frame = frame.copy()
        return events
