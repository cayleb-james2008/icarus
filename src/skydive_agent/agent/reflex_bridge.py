"""Tier 0.5 Reflex Bridge connecting parsed commands to Wave 2 perception engines.

General-purpose dispatcher for:
  `track_start`, `track_follow`, `watch_cue`, `draw_path`,
  `audio_match`, `rhythm_follow`, `pin_memory`.

Returns a `ReflexBridgeResult(handled, ok, summary, emitted_actions)` which also
supports 4-tuple unpacking.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..context.working_memory import WorkingMemory

SUPPORTED_REFLEX_COMMANDS = frozenset(
    {
        "track_start",
        "track_follow",
        "watch_cue",
        "draw_path",
        "audio_match",
        "rhythm_follow",
        "pin_memory",
    }
)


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
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _parse_point(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (tuple, list)) and len(val) >= 2:
        return (float(val[0]), float(val[1]))
    if isinstance(val, str) and "," in val:
        parts = val.split(",", 1)
        try:
            return (float(parts[0].strip()), float(parts[1].strip()))
        except ValueError:
            return None
    return None


def _parse_roi(val: Any) -> tuple[int, int, int, int] | None:
    if val is None:
        return None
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
    """Routes structured Tier 0.5 commands to Visual/Audio reflex engines & WorkingMemory."""

    def __init__(
        self,
        *,
        tracker: Any | None = None,
        triggers: Any | None = None,
        planner: Any | None = None,
        audio_reflex: Any | None = None,
        working_memory: WorkingMemory | None = None,
    ) -> None:
        self.tracker = tracker
        self.triggers = triggers
        self.planner = planner
        self.audio_reflex = audio_reflex
        self.working_memory = working_memory if working_memory is not None else WorkingMemory()

    def active_reflex_count(self) -> int:
        """Estimate active continuous reflexes across tracker, triggers, and rhythm loop."""
        count = 0
        if self.tracker is not None:
            tracks = getattr(self.tracker, "_tracks", None)
            if isinstance(tracks, dict):
                count += len(tracks)
        if self.triggers is not None:
            rules = getattr(self.triggers, "_rules", None)
            done = getattr(self.triggers, "_done", set())
            if isinstance(rules, dict):
                count += sum(1 for rid in rules if rid not in done)
        if self.audio_reflex is not None and hasattr(self.audio_reflex, "rhythm_active"):
            try:
                active = self.audio_reflex.rhythm_active
                if bool(active() if callable(active) else active):
                    count += 1
            except Exception:
                pass
        return count

    def dispatch_line(self, line: str) -> ReflexBridgeResult:
        """Parse a whitespace/key=value command line and dispatch it."""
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
        positionals: list[Any] = []
        for tok in tokens[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kwargs[k.strip()] = _parse_scalar(v.strip())
            else:
                positionals.append(_parse_scalar(tok))
        if positionals:
            kwargs.setdefault("_args", positionals)
        return self.dispatch(cmd, kwargs)

    def dispatch(self, command: str, args: dict[str, Any] | None = None) -> ReflexBridgeResult:
        """Dispatch a parsed Tier 0.5 reflex command."""
        cmd = (command or "").strip().lower()
        a = dict(args or {})
        handler = getattr(self, f"_cmd_{cmd}", None)
        if handler is None or cmd not in SUPPORTED_REFLEX_COMMANDS:
            return ReflexBridgeResult(False, False, f"unsupported_command: {cmd}")
        try:
            return handler(a)
        except Exception as exc:
            return ReflexBridgeResult(True, False, f"{cmd}_error: {exc}")

    def _cmd_track_start(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.tracker is None:
            return ReflexBridgeResult(True, False, "tracker_unavailable")
        pos = a.get("_args") or []
        x = float(a["x"]) if "x" in a else float(pos[0])
        y = float(a["y"]) if "y" in a else float(pos[1])
        w = float(a.get("w", 40.0))
        h = float(a.get("h", 40.0))
        tid = a.get("target_id") or a.get("id")
        label = str(a.get("label", ""))
        assigned_id = self.tracker.add_target(x, y, w=w, h=h, target_id=tid, label=label)
        self.working_memory.set_entity(f"track:{assigned_id}", {"x": x, "y": y, "label": label}, source="reflex")
        return ReflexBridgeResult(True, True, f"tracking {assigned_id} at ({x:.0f}, {y:.0f})", data={"target_id": assigned_id})

    def _cmd_track_follow(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.tracker is None:
            return ReflexBridgeResult(True, False, "tracker_unavailable")
        pos = a.get("_args") or []
        tid = str(a.get("target_id") or a.get("id") or (pos[0] if pos else ""))
        if not tid:
            return ReflexBridgeResult(True, False, "missing_target_id")
        normalized = bool(a.get("normalized", False))
        xy = self.tracker.follow_target(tid, normalized=normalized)
        if xy is None:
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
        rid = self.triggers.watch_cue(
            kind,
            roi=_parse_roi(a.get("roi")),
            threshold=float(a.get("threshold", 0.0)),
            cooldown_s=float(a.get("cooldown_s", 0.5)),
            one_shot=bool(a.get("one_shot", False)),
            target_id=a.get("target_id"),
            axis=str(a.get("axis", "x")),
            direction=str(a.get("direction", "any")),
            rule_id=a.get("rule_id"),
            callback=a.get("callback"),
            metadata=a.get("metadata") if isinstance(a.get("metadata"), dict) else None,
        )
        return ReflexBridgeResult(True, True, f"armed watch_cue {rid} ({kind})", data={"rule_id": rid})

    def _cmd_draw_path(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.planner is None:
            return ReflexBridgeResult(True, False, "path_planner_unavailable")
        mask = a.get("obstacle_mask")
        start = _parse_point(a.get("start"))
        goal = _parse_point(a.get("goal"))
        if mask is None or start is None or goal is None:
            return ReflexBridgeResult(True, False, "draw_path requires obstacle_mask, start, goal")
        max_len = float(a["max_length"]) if a.get("max_length") is not None else None
        plan = self.planner.plan(
            mask,
            start,
            goal,
            max_length=max_len,
            clearance_px=float(a.get("clearance_px", 2.0)),
            step_px=float(a.get("step_px", 6.0)),
        )
        actions = [f"move {int(round(x))} {int(round(y))}" for x, y in plan.waypoints]
        return ReflexBridgeResult(
            True,
            bool(plan.collision_free and plan.waypoints),
            f"planned {len(plan.waypoints)} pts ({plan.length_px:.1f} px, free={plan.collision_free})",
            emitted_actions=actions,
            data={"waypoints": plan.waypoints, "length_px": plan.length_px, "collision_free": plan.collision_free},
        )

    def _cmd_audio_match(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None:
            return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        name = str(a.get("name") or "")
        payload = a.get("contour_or_pcm")
        if not name or payload is None:
            return ReflexBridgeResult(True, False, "audio_match requires name and contour_or_pcm")
        self.audio_reflex.register_melody(
            name,
            payload,
            sample_rate=int(a.get("sample_rate", 24000)),
            threshold=a.get("threshold"),
            cooldown_s=a.get("cooldown_s"),
            is_pcm=bool(a.get("is_pcm", False)),
        )
        return ReflexBridgeResult(True, True, f"registered melody {name}", data={"name": name})

    def _cmd_rhythm_follow(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None:
            return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        if a.get("stop"):
            self.audio_reflex.stop_rhythm()
            return ReflexBridgeResult(True, True, "stopped rhythm_follow")
        pos = a.get("_args") or []
        key_or_cb = a.get("key_or_cb") or a.get("key") or (pos[0] if pos else None)
        if key_or_cb is None:
            return ReflexBridgeResult(True, False, "rhythm_follow requires key_or_cb")
        bpm = float(a["bpm"]) if a.get("bpm") is not None else None
        phase_ms = float(a.get("phase_offset_ms", 0.0))
        self.audio_reflex.start_rhythm(key_or_cb, bpm=bpm, phase_offset_ms=phase_ms)
        return ReflexBridgeResult(True, True, f"started rhythm_follow (bpm={bpm or 'auto'})")

    def _cmd_pin_memory(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos = a.get("_args") or []
        name = str(a.get("name") or (pos[0] if pos else "")).strip()
        if not name:
            return ReflexBridgeResult(True, False, "pin_memory requires name")
        summary = str(a.get("summary") or (pos[1] if len(pos) > 1 else ""))
        pf = self.working_memory.pin_frame(
            name,
            summary=summary,
            timestamp=float(a["timestamp"]) if a.get("timestamp") is not None else None,
            meta=a.get("meta") if isinstance(a.get("meta"), dict) else None,
        )
        return ReflexBridgeResult(True, True, f"pinned memory {pf.name}", data={"name": pf.name, "timestamp": pf.timestamp})
