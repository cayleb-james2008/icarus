"""Tier 0.5 Reflex Bridge connecting parsed commands to Wave 2 perception engines."""
from __future__ import annotations

import math
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from ..context.working_memory import WorkingMemory

SUPPORTED_REFLEX_COMMANDS = frozenset({
    "track_start", "track_follow", "hold_track", "track_stop",
    "watch_cue", "draw_path", "audio_match", "rhythm_follow", "pin_memory",
})


@dataclass
class ReflexBridgeResult:
    """Structured result returned by `ReflexBridge.dispatch`."""
    handled: bool
    ok: bool
    summary: str
    emitted_actions: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        yield self.handled
        yield self.ok
        yield self.summary
        yield self.emitted_actions


def _parse_scalar(val: str) -> Any:
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    for cast in (int, float):
        try:
            return cast(val)
        except ValueError:
            pass
    return val


def _parse_point(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (tuple, list)) and len(val) >= 2:
        return (float(val[0]), float(val[1]))
    if isinstance(val, str) and "," in val:
        try:
            x, y = val.split(",", 1)
            return (float(x.strip()), float(y.strip()))
        except ValueError:
            return None
    return None


def _parse_roi(val: Any) -> tuple[int, int, int, int] | None:
    if isinstance(val, (tuple, list)) and len(val) == 4:
        return (int(val[0]), int(val[1]), int(val[2]), int(val[3]))
    if isinstance(val, str) and val.count(",") == 3:
        try:
            x, y, w, h = (int(p.strip()) for p in val.split(","))
            return (x, y, w, h)
        except ValueError:
            return None
    return None


class ReflexBridge:
    """Routes structured Tier 0.5 commands to Visual/Audio reflex engines & fast WS dispatch."""

    def __init__(
        self, *, tracker: Any | None = None, triggers: Any | None = None,
        planner: Any | None = None, audio_reflex: Any | None = None,
        working_memory: WorkingMemory | None = None,
        fast_action_cb: Callable[[str], Any] | None = None,
    ) -> None:
        self.tracker, self.triggers, self.planner, self.audio_reflex = tracker, triggers, planner, audio_reflex
        self.working_memory = working_memory if working_memory is not None else WorkingMemory()
        self._fast_action_cb = fast_action_cb
        self._held_tracks: dict[str, tuple[float, float]] = {}
        self._melody_actions: dict[str, str] = {}
        self._prev_on_match: Callable[[Any], Any] | None = None
        self._prev_on_key: Callable[..., Any] | None = None

    def set_fast_action_cb(self, cb: Callable[[str], Any] | None) -> None:
        self._fast_action_cb = cb

    def _emit_fast(self, line: str) -> None:
        if (cb := self._fast_action_cb) is not None and line:
            try:
                cb(line)
            except Exception as exc:
                print(f"[REFLEX DISPATCH ERROR] {line!r}: {exc}", flush=True)

    def _ensure_audio_callbacks(self) -> None:
        if self.audio_reflex is None:
            return
        if (cur_m := getattr(self.audio_reflex, "on_match", None)) is not self._handle_audio_match:
            self._prev_on_match, self.audio_reflex.on_match = cur_m, self._handle_audio_match
        if (cur_k := getattr(self.audio_reflex, "on_key_trigger", None)) is not self._handle_rhythm_key:
            self._prev_on_key, self.audio_reflex.on_key_trigger = cur_k, self._handle_rhythm_key

    def _handle_audio_match(self, ev: Any) -> None:
        if (action := self._melody_actions.get(str(getattr(ev, "name", "")))):
            self._emit_fast(action)
        if self._prev_on_match is not None:
            self._prev_on_match(ev)

    def _handle_rhythm_key(self, key: str, beat_idx: int, fire_t: float) -> None:
        if key:
            self._emit_fast(f"press {key}")
        if self._prev_on_key is not None:
            self._prev_on_key(key, beat_idx, fire_t)

    def on_tracked_update(self, tracked: list[Any], *, min_move_px: float = 6.0) -> list[str]:
        """Emit throttled `move X Y` commands for held drag targets moving `>= min_move_px`."""
        if not self._held_tracks:
            return []
        emitted: list[str] = []
        for obj in tracked:
            tid = str(getattr(obj, "target_id", ""))
            if tid not in self._held_tracks or getattr(obj, "occluded", False):
                continue
            ox, oy = float(obj.x), float(obj.y)
            lx, ly = self._held_tracks[tid]
            if math.hypot(ox - lx, oy - ly) >= min_move_px:
                self._held_tracks[tid] = (ox, oy)
                line = f"move {int(round(ox))} {int(round(oy))}"
                self._emit_fast(line)
                emitted.append(line)
        return emitted

    def active_reflex_count(self) -> int:
        count = len(tracks) if isinstance(tracks := getattr(self.tracker, "_tracks", None), dict) else 0
        if isinstance(rules := getattr(self.triggers, "_rules", None), dict):
            done = getattr(self.triggers, "_done", set())
            count += sum(1 for rid in rules if rid not in done)
        if self.audio_reflex is not None and hasattr(self.audio_reflex, "rhythm_active"):
            try:
                active = self.audio_reflex.rhythm_active
                count += 1 if bool(active() if callable(active) else active) else 0
            except Exception:
                pass
        return count

    def dispatch_line(self, line: str) -> ReflexBridgeResult:
        raw = (line or "").strip()
        if not raw:
            return ReflexBridgeResult(False, False, "empty_command")
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            return ReflexBridgeResult(False, False, f"parse_error: {exc}")
        cmd = tokens[0].lower()
        if cmd not in SUPPORTED_REFLEX_COMMANDS:
            return ReflexBridgeResult(False, False, f"unsupported_command: {cmd}")
        kwargs: dict[str, Any] = {}
        pos: list[Any] = []
        for tok in tokens[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kwargs[k.strip()] = _parse_scalar(v.strip())
            else:
                pos.append(_parse_scalar(tok))
        if pos:
            kwargs.setdefault("_args", pos)
        return self.dispatch(cmd, kwargs)

    def dispatch(self, command: str, args: dict[str, Any] | None = None) -> ReflexBridgeResult:
        cmd = (command or "").strip().lower()
        handler = getattr(self, f"_cmd_{cmd}", None)
        if handler is None or cmd not in SUPPORTED_REFLEX_COMMANDS:
            return ReflexBridgeResult(False, False, f"unsupported_command: {cmd}")
        try:
            return handler(dict(args or {}))
        except Exception as exc:
            return ReflexBridgeResult(True, False, f"{cmd}_error: {exc}")

    def _cmd_track_start(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.tracker is None:
            return ReflexBridgeResult(True, False, "tracker_unavailable")
        pos = a.get("_args") or []
        x, y = float(a["x"] if "x" in a else pos[0]), float(a["y"] if "y" in a else pos[1])
        tid, label = a.get("target_id") or a.get("id"), str(a.get("label", ""))
        assigned_id = self.tracker.add_target(x, y, w=float(a.get("w", 40.0)), h=float(a.get("h", 40.0)), target_id=tid, label=label)
        self.working_memory.set_entity(f"track:{assigned_id}", {"x": x, "y": y, "label": label}, source="reflex")
        return ReflexBridgeResult(True, True, f"tracking {assigned_id} at ({x:.0f}, {y:.0f})", data={"target_id": assigned_id})

    def _cmd_hold_track(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos = a.get("_args") or []
        x, y = float(a["x"] if "x" in a else pos[0]), float(a["y"] if "y" in a else pos[1])
        tid, label = a.get("target_id") or a.get("id"), str(a.get("label", ""))
        assigned_id = self.tracker.add_target(x, y, w=float(a.get("w", 40.0)), h=float(a.get("h", 40.0)), target_id=tid, label=label) if self.tracker is not None else str(tid or "t1")
        self._held_tracks[str(assigned_id)] = (x, y)
        self.working_memory.set_entity(f"track:{assigned_id}", {"x": x, "y": y, "label": label, "held": True}, source="reflex")
        action = f"mouse_down {int(round(x))} {int(round(y))}"
        self._emit_fast(action)
        return ReflexBridgeResult(True, True, f"holding {assigned_id} at ({x:.0f}, {y:.0f})", emitted_actions=[action], data={"target_id": assigned_id})

    def _cmd_track_stop(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos = a.get("_args") or []
        tid = a.get("target_id") or a.get("id") or (pos[0] if pos else None)
        targets = [str(tid)] if tid else list(self._held_tracks)
        emitted: list[str] = []
        for t in targets:
            if (xy := self._held_tracks.pop(t, None)) is not None:
                action = f"mouse_up {int(round(xy[0]))} {int(round(xy[1]))}"
                self._emit_fast(action)
                emitted.append(action)
            if self.tracker is not None:
                if hasattr(self.tracker, "remove_target"):
                    self.tracker.remove_target(t)
                elif isinstance(tracks := getattr(self.tracker, "_tracks", None), dict):
                    tracks.pop(t, None)
        return ReflexBridgeResult(True, True, f"stopped tracking {', '.join(targets) or 'all'}", emitted_actions=emitted)

    def _cmd_track_follow(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.tracker is None:
            return ReflexBridgeResult(True, False, "tracker_unavailable")
        pos = a.get("_args") or []
        tid = str(a.get("target_id") or a.get("id") or (pos[0] if pos else ""))
        if not tid:
            return ReflexBridgeResult(True, False, "missing_target_id")
        if (xy := self.tracker.follow_target(tid, normalized=bool(a.get("normalized", False)))) is None:
            return ReflexBridgeResult(True, False, f"target_not_found: {tid}")
        tx, ty = int(round(xy[0])), int(round(xy[1]))
        action = f"{a.get('action', 'move')} {tx} {ty}"
        return ReflexBridgeResult(True, True, f"following {tid} -> ({tx}, {ty})", emitted_actions=[action], data={"target_id": tid, "xy": xy})

    def _cmd_watch_cue(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.triggers is None:
            return ReflexBridgeResult(True, False, "trigger_engine_unavailable")
        pos = a.get("_args") or []
        kind = str(a.get("kind") or (pos[0] if pos else ""))
        if not kind:
            return ReflexBridgeResult(True, False, "missing_cue_kind")
        cb, action_str = a.get("callback"), str(a.get("action") or "").strip()
        if cb is None and action_str:
            cb = lambda _rule, _ev, _act=action_str: self._emit_fast(_act)
        rid = self.triggers.watch_cue(
            kind, roi=_parse_roi(a.get("roi")), threshold=float(a.get("threshold", 0.0)),
            cooldown_s=float(a.get("cooldown_s", 0.5)), one_shot=bool(a.get("one_shot", False)),
            target_id=a.get("target_id"), axis=str(a.get("axis", "x")), direction=str(a.get("direction", "any")),
            rule_id=a.get("rule_id"), callback=cb, metadata=a.get("metadata") if isinstance(a.get("metadata"), dict) else None,
        )
        return ReflexBridgeResult(True, True, f"armed watch_cue {rid} ({kind})", data={"rule_id": rid, "action": action_str or None})

    def _cmd_draw_path(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.planner is None:
            return ReflexBridgeResult(True, False, "path_planner_unavailable")
        mask, start, goal = a.get("obstacle_mask"), _parse_point(a.get("start")), _parse_point(a.get("goal"))
        if mask is None or start is None or goal is None:
            return ReflexBridgeResult(True, False, "draw_path requires obstacle_mask, start, goal")
        max_len = float(a["max_length"]) if a.get("max_length") is not None else None
        plan = self.planner.plan(mask, start, goal, max_length=max_len, clearance_px=float(a.get("clearance_px", 2.0)), step_px=float(a.get("step_px", 6.0)))
        actions = [f"move {int(round(x))} {int(round(y))}" for x, y in plan.waypoints]
        return ReflexBridgeResult(True, bool(plan.collision_free and plan.waypoints), f"planned {len(plan.waypoints)} pts ({plan.length_px:.1f} px, free={plan.collision_free})", emitted_actions=actions, data={"waypoints": plan.waypoints, "length_px": plan.length_px, "collision_free": plan.collision_free})

    def _cmd_audio_match(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None:
            return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        name, payload = str(a.get("name") or ""), a.get("contour_or_pcm")
        if not name or payload is None:
            return ReflexBridgeResult(True, False, "audio_match requires name and contour_or_pcm")
        self.audio_reflex.register_melody(name, payload, sample_rate=int(a.get("sample_rate", 24000)), threshold=a.get("threshold"), cooldown_s=a.get("cooldown_s"), is_pcm=bool(a.get("is_pcm", False)))
        if (action_str := str(a.get("action") or "").strip()):
            self._melody_actions[name] = action_str
            self._ensure_audio_callbacks()
        return ReflexBridgeResult(True, True, f"registered melody {name}", data={"name": name, "action": action_str or None})

    def _cmd_rhythm_follow(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None:
            return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        if a.get("stop"):
            self.audio_reflex.stop_rhythm()
            return ReflexBridgeResult(True, True, "stopped rhythm_follow")
        pos, action_str = a.get("_args") or [], str(a.get("action") or "").strip()
        key_or_cb = a.get("key_or_cb") or a.get("key") or (pos[0] if pos else None)
        if action_str and not callable(key_or_cb):
            key_or_cb = lambda _idx, _t, _act=action_str: self._emit_fast(_act)
        elif key_or_cb is not None and not callable(key_or_cb):
            self._ensure_audio_callbacks()
        if key_or_cb is None:
            return ReflexBridgeResult(True, False, "rhythm_follow requires key_or_cb or action")
        bpm = float(a["bpm"]) if a.get("bpm") is not None else None
        self.audio_reflex.start_rhythm(key_or_cb, bpm=bpm, phase_offset_ms=float(a.get("phase_offset_ms", 0.0)))
        return ReflexBridgeResult(True, True, f"started rhythm_follow (bpm={bpm or 'auto'})", data={"action": action_str or None})

    def _cmd_pin_memory(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos = a.get("_args") or []
        name = str(a.get("name") or (pos[0] if pos else "")).strip()
        if not name:
            return ReflexBridgeResult(True, False, "pin_memory requires name")
        pf = self.working_memory.pin_frame(name, summary=str(a.get("summary") or (pos[1] if len(pos) > 1 else "")), timestamp=float(a["timestamp"]) if a.get("timestamp") is not None else None, meta=a.get("meta") if isinstance(a.get("meta"), dict) else None)
        return ReflexBridgeResult(True, True, f"pinned memory {pf.name}", data={"name": pf.name, "timestamp": pf.timestamp})
