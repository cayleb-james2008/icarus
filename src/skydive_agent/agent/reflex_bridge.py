"""Tier 0.5 Reflex Bridge connecting parsed commands to perception engines."""
from __future__ import annotations

import math, shlex, threading, time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from ..context.working_memory import WorkingMemory
from ..perception.blob_tracker import MultiBlobTracker
from ..perception.scene_mask import extract_obstacle_mask

SUPPORTED_REFLEX_COMMANDS = frozenset({"track_start", "track_follow", "hold_track", "track_stop", "watch_cue", "draw_path", "audio_match", "rhythm_follow", "pin_memory", "watch_audio", "auto_repeat", "audio_capture", "multi_track_auto", "reflex_clear"})


@dataclass
class ReflexBridgeResult:
    """Structured result returned by `ReflexBridge.dispatch`."""
    handled: bool; ok: bool; summary: str
    emitted_actions: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        yield self.handled; yield self.ok; yield self.summary; yield self.emitted_actions


def _parse_scalar(val: str) -> Any:
    if val.lower() in ("true", "false"): return val.lower() == "true"
    for cast in (int, float):
        try: return cast(val)
        except ValueError: pass
    return val


def _parse_point(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (tuple, list)) and len(val) >= 2: return (float(val[0]), float(val[1]))
    if isinstance(val, str) and "," in val:
        try: x, y = val.split(",", 1); return (float(x.strip()), float(y.strip()))
        except ValueError: return None
    return None


def _parse_roi(val: Any) -> tuple[int, int, int, int] | None:
    if isinstance(val, (tuple, list)) and len(val) == 4: return tuple(int(v) for v in val)  # type: ignore[return-value]
    if isinstance(val, str) and val.count(",") == 3:
        try: return tuple(int(float(p.strip())) for p in val.split(","))  # type: ignore[return-value]
        except ValueError: return None
    return None


def _decode_frame_bgr(frame: Any) -> np.ndarray | None:
    jpeg = getattr(frame, "jpeg_bytes", None) if frame is not None else None
    if not jpeg: return None
    from ..api.session_frames import _decode_bgr
    return _decode_bgr(jpeg)


class ReflexBridge:
    """Routes structured Tier 0.5 commands to Visual/Audio reflex engines & fast WS dispatch."""

    def __init__(self, *, tracker: Any | None = None, triggers: Any | None = None, planner: Any | None = None, audio_reflex: Any | None = None, blob_tracker: MultiBlobTracker | None = None, working_memory: WorkingMemory | None = None, fast_action_cb: Callable[[str], Any] | None = None) -> None:
        self.tracker, self.triggers, self.planner, self.audio_reflex = tracker, triggers, planner, audio_reflex
        self.blob_tracker = blob_tracker if blob_tracker is not None else MultiBlobTracker()
        self.working_memory = working_memory if working_memory is not None else WorkingMemory()
        self._fast_action_cb, self._frame_provider, self._coord_space = fast_action_cb, None, "normalized"
        self._held_tracks: dict[str, tuple[float, float]] = {}
        self._melody_actions: dict[str, str] = {}
        self.audio_watches: list[dict[str, Any]] = []
        self._prev_on_match = self._prev_on_key = None
        self._repeat_stop, self._repeat_thread = threading.Event(), None
        self._emit_local = threading.local()

    def set_fast_action_cb(self, cb: Callable[[str], Any] | None) -> None: self._fast_action_cb = cb
    def set_frame_context(self, frame_provider: Callable[[], Any | None] | None, coord_space: str = "normalized") -> None:
        self._frame_provider, self._coord_space = frame_provider, (coord_space or "normalized").strip().lower()
    def _latest_frame(self) -> Any | None: return self._frame_provider() if self._frame_provider is not None else None
    def _frame_dims(self, frame: Any | None = None) -> tuple[int, int] | None:
        fr = frame if frame is not None else self._latest_frame()
        return (int(fr.width), int(fr.height)) if fr is not None and getattr(fr, "width", 0) > 0 and getattr(fr, "height", 0) > 0 else None
    def _to_px(self, x: float, y: float, dims: tuple[int, int] | None = None) -> tuple[float, float]:
        if self._coord_space == "pixel" or not (d := dims or self._frame_dims()): return (float(x), float(y))
        fw, fh = d
        return (max(0.0, min(fw - 1.0, float(x) / 1000.0 * (fw - 1.0))), max(0.0, min(fh - 1.0, float(y) / 1000.0 * (fh - 1.0))))
    def _to_px_size(self, w: float, h: float, dims: tuple[int, int] | None = None) -> tuple[float, float]:
        if self._coord_space == "pixel" or not (d := dims or self._frame_dims()): return (float(w), float(h))
        return (max(1.0, float(w) / 1000.0 * d[0]), max(1.0, float(h) / 1000.0 * d[1]))
    def _to_px_roi(self, roi: tuple[int, int, int, int] | None, dims: tuple[int, int] | None = None) -> tuple[int, int, int, int] | None:
        if roi is None or self._coord_space == "pixel" or not (d := dims or self._frame_dims()): return roi
        x0, y0 = self._to_px(roi[0], roi[1], d); rw, rh = self._to_px_size(roi[2], roi[3], d)
        return (int(round(x0)), int(round(y0)), max(1, int(round(rw))), max(1, int(round(rh))))
    def _emit_fast(self, line: str) -> None:
        if (cb := self._fast_action_cb) is None or not line or getattr(self._emit_local, "active", False): return
        self._emit_local.active = True
        try: cb(line)
        except Exception as exc: print(f"[REFLEX DISPATCH ERROR] {line!r}: {exc}", flush=True)
        finally: self._emit_local.active = False
    def _ensure_audio_callbacks(self) -> None:
        if self.audio_reflex is None: return
        if (cur_m := getattr(self.audio_reflex, "on_match", None)) != self._handle_audio_match:
            self._prev_on_match, self.audio_reflex.on_match = cur_m, self._handle_audio_match
        if (cur_k := getattr(self.audio_reflex, "on_key_trigger", None)) != self._handle_rhythm_key:
            self._prev_on_key, self.audio_reflex.on_key_trigger = cur_k, self._handle_rhythm_key
    def _handle_audio_match(self, ev: Any) -> None:
        if (action := self._melody_actions.get(str(getattr(ev, "name", "")))): self._emit_fast(action)
        if self._prev_on_match is not None and self._prev_on_match != self._handle_audio_match: self._prev_on_match(ev)
    def _handle_rhythm_key(self, key: str, beat_idx: int, fire_t: float) -> None:
        if key: self._emit_fast(f"press {key}")
        if self._prev_on_key is not None and self._prev_on_key != self._handle_rhythm_key: self._prev_on_key(key, beat_idx, fire_t)
    def evaluate_audio_watch(self, intent: str, *, addressee: str | None = None, now_t: float | None = None) -> list[str]:
        ts, fired = (time.monotonic() if now_t is None else float(now_t)), []
        low_i, low_a = (intent or "").strip().lower(), (addressee or "").strip().lower()
        for w in self.audio_watches:
            if w["intent"] == low_i and (not w["addressee"] or w["addressee"] == low_a) and (ts - w["last_fire"]) >= w["cooldown_s"]:
                w["last_fire"] = ts; self._emit_fast(w["action"]); fired.append(w["action"])
        return fired
    def on_tracked_update(self, tracked: list[Any], *, min_move_px: float = 6.0) -> list[str]:
        if not self._held_tracks: return []
        emitted: list[str] = []
        for obj in tracked:
            tid = str(getattr(obj, "target_id", ""))
            if tid not in self._held_tracks or getattr(obj, "occluded", False): continue
            ox, oy = float(obj.x), float(obj.y); lx, ly = self._held_tracks[tid]
            if math.hypot(ox - lx, oy - ly) >= min_move_px:
                self._held_tracks[tid] = (ox, oy); line = f"move {int(round(ox))} {int(round(oy))}"
                self._emit_fast(line); emitted.append(line)
        return emitted
    def _stop_auto_repeat(self) -> None:
        if self.audio_reflex is not None and hasattr(self.audio_reflex, "stop_auto_repeat"): self.audio_reflex.stop_auto_repeat()
        self._repeat_stop.set()
        if (t := self._repeat_thread) is not None and t.is_alive() and t is not threading.current_thread(): t.join(timeout=0.5)
        self._repeat_thread = None
    def clear_all(self) -> list[str]:
        emitted = [f"mouse_up {int(round(x))} {int(round(y))}" for x, y in self._held_tracks.values()]
        for act in emitted: self._emit_fast(act)
        self._held_tracks.clear(); self._stop_auto_repeat()
        if self.audio_reflex is not None:
            if hasattr(self.audio_reflex, "clear_all"): self.audio_reflex.clear_all()
            elif hasattr(self.audio_reflex, "stop_rhythm"): self.audio_reflex.stop_rhythm()
        if self.tracker is not None and hasattr(self.tracker, "clear"): self.tracker.clear()
        if self.triggers is not None and hasattr(self.triggers, "clear"): self.triggers.clear()
        elif self.triggers is not None and isinstance(r := getattr(self.triggers, "_rules", None), dict): r.clear()
        self.blob_tracker.clear(); self.audio_watches.clear(); self._melody_actions.clear(); self._prev_on_match = self._prev_on_key = None
        return emitted
    def active_reflex_count(self) -> int:
        c = len(t) if isinstance(t := getattr(self.tracker, "_tracks", None), dict) else 0
        if isinstance(rules := getattr(self.triggers, "_rules", None), dict):
            done = getattr(self.triggers, "_done", set()); c += sum(1 for rid in rules if rid not in done)
        if self.audio_reflex is not None and hasattr(self.audio_reflex, "rhythm_active"):
            try: a = self.audio_reflex.rhythm_active; c += int(bool(a() if callable(a) else a))
            except Exception: pass
        ar_on = bool(getattr(self.audio_reflex, "auto_repeat_active", False)) or (self._repeat_thread is not None and self._repeat_thread.is_alive())
        return c + len(self.audio_watches) + int(self.blob_tracker.active) + int(ar_on)

    def dispatch_line(self, line: str) -> ReflexBridgeResult:
        if not (raw := (line or "").strip()): return ReflexBridgeResult(False, False, "empty_command")
        try: tokens = shlex.split(raw)
        except ValueError as exc: return ReflexBridgeResult(False, False, f"parse_error: {exc}")
        if (cmd := tokens[0].lower()) not in SUPPORTED_REFLEX_COMMANDS: return ReflexBridgeResult(False, False, f"unsupported_command: {cmd}")
        kwargs: dict[str, Any] = {}; pos: list[Any] = []
        for tok in tokens[1:]:
            if not (clean := tok.strip("[]")): continue
            if "=" in clean: k, v = clean.split("=", 1); kwargs[k.strip()] = _parse_scalar(v.strip())
            else: pos.append(_parse_scalar(clean))
        if pos: kwargs.setdefault("_args", pos)
        return self.dispatch(cmd, kwargs)
    def dispatch(self, command: str, args: dict[str, Any] | None = None) -> ReflexBridgeResult:
        cmd = (command or "").strip().lower(); handler = getattr(self, f"_cmd_{cmd}", None)
        if handler is None or cmd not in SUPPORTED_REFLEX_COMMANDS: return ReflexBridgeResult(False, False, f"unsupported_command: {cmd}")
        try: return handler(dict(args or {}))
        except Exception as exc: return ReflexBridgeResult(True, False, f"{cmd}_error: {exc}")
    def _cmd_track_start(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.tracker is None: return ReflexBridgeResult(True, False, "tracker_unavailable")
        pos, dims = a.get("_args") or [], self._frame_dims()
        x, y = self._to_px(float(a["x"] if "x" in a else pos[0]), float(a["y"] if "y" in a else pos[1]), dims)
        w, h = self._to_px_size(float(a.get("w", 40.0)), float(a.get("h", 40.0)), dims)
        tid, label = a.get("target_id") or a.get("id"), str(a.get("label", ""))
        aid = self.tracker.add_target(x, y, w=w, h=h, target_id=tid, label=label)
        self.working_memory.set_entity(f"track:{aid}", {"x": x, "y": y, "label": label}, source="reflex")
        return ReflexBridgeResult(True, True, f"tracking {aid} at ({x:.0f}, {y:.0f})", data={"target_id": aid})
    def _cmd_hold_track(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos, dims = a.get("_args") or [], self._frame_dims()
        x, y = self._to_px(float(a["x"] if "x" in a else pos[0]), float(a["y"] if "y" in a else pos[1]), dims)
        w, h = self._to_px_size(float(a.get("w", 40.0)), float(a.get("h", 40.0)), dims)
        tid, label = a.get("target_id") or a.get("id"), str(a.get("label", ""))
        aid = self.tracker.add_target(x, y, w=w, h=h, target_id=tid, label=label) if self.tracker is not None else str(tid or "t1")
        self._held_tracks[str(aid)] = (x, y)
        self.working_memory.set_entity(f"track:{aid}", {"x": x, "y": y, "label": label, "held": True}, source="reflex")
        act = f"mouse_down {int(round(x))} {int(round(y))}"; self._emit_fast(act)
        return ReflexBridgeResult(True, True, f"holding {aid} at ({x:.0f}, {y:.0f})", emitted_actions=[act], data={"target_id": aid})
    def _cmd_track_stop(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos = a.get("_args") or []; tid = a.get("target_id") or a.get("id") or (pos[0] if pos else None)
        targets, emitted = ([str(tid)] if tid else list(self._held_tracks)), []
        for t in targets:
            if (xy := self._held_tracks.pop(t, None)) is not None:
                act = f"mouse_up {int(round(xy[0]))} {int(round(xy[1]))}"; self._emit_fast(act); emitted.append(act)
            if self.tracker is not None:
                if hasattr(self.tracker, "remove_target"): self.tracker.remove_target(t)
                elif isinstance(tr := getattr(self.tracker, "_tracks", None), dict): tr.pop(t, None)
        return ReflexBridgeResult(True, True, f"stopped tracking {', '.join(targets) or 'all'}", emitted_actions=emitted)
    def _cmd_track_follow(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.tracker is None: return ReflexBridgeResult(True, False, "tracker_unavailable")
        pos = a.get("_args") or []; tid = str(a.get("target_id") or a.get("id") or (pos[0] if pos else ""))
        if not tid: return ReflexBridgeResult(True, False, "missing_target_id")
        if (xy := self.tracker.follow_target(tid, normalized=bool(a.get("normalized", False)))) is None: return ReflexBridgeResult(True, False, f"target_not_found: {tid}")
        tx, ty = int(round(xy[0])), int(round(xy[1]))
        return ReflexBridgeResult(True, True, f"following {tid} -> ({tx}, {ty})", emitted_actions=[f"{a.get('action', 'move')} {tx} {ty}"], data={"target_id": tid, "xy": xy})
    def _cmd_watch_cue(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.triggers is None: return ReflexBridgeResult(True, False, "trigger_engine_unavailable")
        pos = a.get("_args") or []; kind = str(a.get("kind") or (pos[0] if pos else ""))
        if not kind: return ReflexBridgeResult(True, False, "missing_cue_kind")
        cb, act = a.get("callback"), str(a.get("action") or "").strip()
        if cb is None and act: cb = lambda _r, _e, _act=act: self._emit_fast(_act)
        roi = self._to_px_roi(_parse_roi(a.get("roi")), self._frame_dims())
        rid = self.triggers.watch_cue(kind, roi=roi, threshold=float(a.get("threshold", 0.0)), cooldown_s=float(a.get("cooldown_s", 0.5)), one_shot=bool(a.get("one_shot", False)), target_id=a.get("target_id"), axis=str(a.get("axis", "x")), direction=str(a.get("direction", "any")), rule_id=a.get("rule_id"), callback=cb, metadata=a.get("metadata") if isinstance(a.get("metadata"), dict) else None)
        return ReflexBridgeResult(True, True, f"armed watch_cue {rid} ({kind})", data={"rule_id": rid, "action": act or None, "roi": roi})
    def _cmd_draw_path(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.planner is None: return ReflexBridgeResult(True, False, "path_planner_unavailable")
        mask, start, goal = a.get("obstacle_mask"), _parse_point(a.get("start")), _parse_point(a.get("goal"))
        if start is None or goal is None: return ReflexBridgeResult(True, False, "draw_path requires start, goal")
        if mask is None:
            if (bgr := _decode_frame_bgr(self._latest_frame())) is None: return ReflexBridgeResult(True, False, "draw_path requires obstacle_mask or latest_frame")
            dims = (int(bgr.shape[1]), int(bgr.shape[0]))
            start, goal = self._to_px(start[0], start[1], dims), self._to_px(goal[0], goal[1], dims)
            mask = extract_obstacle_mask(bgr, start, goal)
        max_len = float(a["max_length"]) if a.get("max_length") is not None else None
        plan = self.planner.plan(mask, start, goal, max_length=max_len, clearance_px=float(a.get("clearance", a.get("clearance_px", 4.0))), step_px=float(a.get("step_px", 6.0)))
        ok = bool(plan.collision_free and plan.waypoints)
        stroke = ("stroke " + " ".join(f"{int(round(x))} {int(round(y))}" for x, y in plan.waypoints)) if len(plan.waypoints) >= 2 else ""
        if ok and stroke: self._emit_fast(stroke)
        return ReflexBridgeResult(True, ok, f"planned {len(plan.waypoints)} pts ({plan.length_px:.1f} px, free={plan.collision_free})", emitted_actions=[stroke] if stroke else [], data={"waypoints": plan.waypoints, "length_px": plan.length_px, "collision_free": plan.collision_free})
    def _cmd_audio_match(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None: return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        name, payload = str(a.get("name") or ""), a.get("contour_or_pcm")
        if not name or payload is None: return ReflexBridgeResult(True, False, "audio_match requires name and contour_or_pcm")
        self.audio_reflex.register_melody(name, payload, sample_rate=int(a.get("sample_rate", 24000)), threshold=a.get("threshold"), cooldown_s=a.get("cooldown_s"), is_pcm=bool(a.get("is_pcm", False)))
        if (act := str(a.get("action") or "").strip()): self._melody_actions[name] = act; self._ensure_audio_callbacks()
        return ReflexBridgeResult(True, True, f"registered melody {name}", data={"name": name, "action": act or None})
    def _cmd_audio_capture(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None: return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        name, secs, act, thr = str(a.get("name") or "REF").strip(), max(0.2, float(a.get("seconds", 4.0))), str(a.get("action") or "").strip(), float(a.get("threshold", 0.78))
        cap: dict[str, Any] = {}
        if hasattr(self.audio_reflex, "capture_melody"):
            try: cap = self.audio_reflex.capture_melody(name, seconds=secs, threshold=thr)
            except ValueError as exc: return ReflexBridgeResult(True, False, f"audio_capture_error: {exc}")
        if act: self._melody_actions[name] = act; self._ensure_audio_callbacks()
        print(f"[REFLEX] audio_capture {name} ({secs:.1f}s thr={thr:.2f})", flush=True)
        return ReflexBridgeResult(True, True, f"armed audio_capture {name} ({secs:.1f}s)", data={"name": name, "seconds": secs, "threshold": thr, "action": act or None, "capture": cap})
    def _cmd_watch_audio(self, a: dict[str, Any]) -> ReflexBridgeResult:
        intent, act = str(a.get("intent") or "direct_stop").strip().lower(), str(a.get("action") or "").strip()
        if not act: return ReflexBridgeResult(True, False, "watch_audio requires action")
        addr, cd = str(a.get("addressee") or "").strip().lower(), float(a.get("cooldown_s", 1.5))
        rid = f"watch_{len(self.audio_watches)}"
        entry = {"rule_id": rid, "intent": intent, "action": act, "addressee": addr, "cooldown_s": cd, "last_fire": -1e9}
        self.audio_watches.append(entry)
        if self.audio_reflex is not None:
            if addr and hasattr(sf := getattr(self.audio_reflex, "_speech_filter", None), "add_agent_name"): sf.add_agent_name(addr)
            if hasattr(self.audio_reflex, "register_audio_watch"): self.audio_reflex.register_audio_watch(rid, intent=intent, action=act, addressee=addr or None, cooldown_s=cd)
        return ReflexBridgeResult(True, True, f"armed watch_audio {intent} -> {act}", data=entry)
    def _cmd_auto_repeat(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if a.get("stop"): self._stop_auto_repeat(); return ReflexBridgeResult(True, True, "stopped auto_repeat")
        act, ms = str(a.get("action") or "").strip(), max(30, int(float(a.get("interval_ms", 350))))
        if not act: return ReflexBridgeResult(True, False, "auto_repeat requires action")
        self._stop_auto_repeat()
        if self.audio_reflex is not None and hasattr(self.audio_reflex, "start_auto_repeat"):
            self.audio_reflex.start_auto_repeat(lambda _i, _t, _act=act: self._emit_fast(_act), interval_ms=ms, pause_s_on_stop=3.5)
        else:
            self._repeat_stop.clear()
            def _loop() -> None:
                while not self._repeat_stop.is_set():
                    self._emit_fast(act)
                    if self._repeat_stop.wait(ms / 1000.0): break
            self._repeat_thread = threading.Thread(target=_loop, name="reflex-auto-repeat", daemon=True); self._repeat_thread.start()
        return ReflexBridgeResult(True, True, f"started auto_repeat {act} ({ms}ms)", data={"action": act, "interval_ms": ms})
    def _cmd_multi_track_auto(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if (mark := _parse_point(a.get("mark"))) is None: return ReflexBridgeResult(True, False, "multi_track_auto requires mark=x,y")
        if (bgr := _decode_frame_bgr(self._latest_frame())) is None: return ReflexBridgeResult(True, False, "multi_track_auto requires latest_frame")
        dims = (int(bgr.shape[1]), int(bgr.shape[0]))
        m_px, roi = self._to_px(mark[0], mark[1], dims), self._to_px_roi(_parse_roi(a.get("roi")), dims)
        if (bid := self.blob_tracker.seed_and_mark(bgr, m_px, roi=roi)) is None: return ReflexBridgeResult(True, False, "no_blob_near_mark")
        self.working_memory.set_entity(f"blob:{bid}", {"x": m_px[0], "y": m_px[1], "marked": True}, source="reflex")
        return ReflexBridgeResult(True, True, f"marked blob {bid} at ({m_px[0]:.0f},{m_px[1]:.0f})", data={"blob_id": bid, "roi": roi})
    def _cmd_reflex_clear(self, _a: dict[str, Any]) -> ReflexBridgeResult:
        return ReflexBridgeResult(True, True, "cleared all reflexes", emitted_actions=self.clear_all())
    def _cmd_rhythm_follow(self, a: dict[str, Any]) -> ReflexBridgeResult:
        if self.audio_reflex is None: return ReflexBridgeResult(True, False, "audio_reflex_unavailable")
        if a.get("stop"): self.audio_reflex.stop_rhythm(); return ReflexBridgeResult(True, True, "stopped rhythm_follow")
        pos, act = a.get("_args") or [], str(a.get("action") or "").strip()
        key_or_cb = a.get("key_or_cb") or a.get("key") or (pos[0] if pos else None)
        if act and not callable(key_or_cb): key_or_cb = lambda _i, _t, _act=act: self._emit_fast(_act)
        elif key_or_cb is not None and not callable(key_or_cb): self._ensure_audio_callbacks()
        if key_or_cb is None: return ReflexBridgeResult(True, False, "rhythm_follow requires key_or_cb or action")
        bpm = float(a["bpm"]) if a.get("bpm") is not None else None
        self.audio_reflex.start_rhythm(key_or_cb, bpm=bpm, phase_offset_ms=float(a.get("phase_offset_ms", 0.0)))
        return ReflexBridgeResult(True, True, f"started rhythm_follow (bpm={bpm or 'auto'})", data={"action": act or None})
    def _cmd_pin_memory(self, a: dict[str, Any]) -> ReflexBridgeResult:
        pos = a.get("_args") or []; name = str(a.get("name") or (pos[0] if pos else "")).strip()
        if not name: return ReflexBridgeResult(True, False, "pin_memory requires name")
        pf = self.working_memory.pin_frame(name, summary=str(a.get("summary") or (pos[1] if len(pos) > 1 else "")), timestamp=float(a["timestamp"]) if a.get("timestamp") is not None else None, meta=a.get("meta") if isinstance(a.get("meta"), dict) else None)
        return ReflexBridgeResult(True, True, f"pinned memory {pf.name}", data={"name": pf.name, "timestamp": pf.timestamp})
