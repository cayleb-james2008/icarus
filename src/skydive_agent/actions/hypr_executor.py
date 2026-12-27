"""Hyprland/Wayland native executor using virtual pointer/keyboard, grim, and guardrails."""
from __future__ import annotations

import asyncio
import math
import shutil
import subprocess
import time
import webbrowser
from typing import Any, Callable

from ..safety.guardrails import GuardDecision, SafetyGuardrails
from ..types import ActionCommand, ActionResult, ScreenFrame
from .atspi_grounder import find_exact_control, list_focused_controls
from .hypr_capture import HyprCapture, query_active_window, query_hypr_monitors
from .takeover_guard import TakeoverGuard
from .wayland_input import WaylandVirtualInput


class HyprlandExecutor:
    """Native Wayland desktop executor for Omarchy / Hyprland."""

    def __init__(
        self,
        *,
        coord_space: str = "normalized",
        display_target: str = "auto",
        safety_mode: str = "smart",
        on_approval_needed: Callable[[ActionCommand, GuardDecision], None] | None = None,
        on_takeover: Callable[[tuple[int, int], tuple[int, int]], None] | None = None,
        input_backend: Any | None = None,
    ) -> None:
        self.coord_space = coord_space
        self.display_target = display_target
        self.guardrails = SafetyGuardrails(mode=safety_mode)  # type: ignore[arg-type]
        self._capture = HyprCapture(max_edge=960, jpeg_quality=82, monitor=display_target)
        self._input = input_backend or WaylandVirtualInput()
        self._on_approval_needed = on_approval_needed
        self._external_takeover = on_takeover
        self._paused = False
        self._pending_approval: tuple[ActionCommand, GuardDecision] | None = None
        self._guard = TakeoverGuard(on_takeover=self._handle_takeover)
        if hasattr(self._input, "set_move_callback"):
            self._input.set_move_callback(self._guard.note_synthetic_move)

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def pending_approval(self) -> tuple[ActionCommand, GuardDecision] | None:
        return self._pending_approval

    def _handle_takeover(self, expected: tuple[int, int], actual: tuple[int, int]) -> None:
        self._paused = True
        self._input.release_all()
        if self._external_takeover is not None:
            self._external_takeover(expected, actual)

    def pause(self) -> None:
        self._paused = True
        self._guard.stop()
        self._input.release_all()

    def resume(self) -> None:
        self._paused = False
        self._pending_approval = None

    def capture_frame(self, *, force: bool = True) -> ScreenFrame | None:
        return self._capture.capture(force=force)

    def _bounds(self, frame: ScreenFrame | None) -> tuple[int, int, int, int]:
        if frame is not None and frame.display_bounds is not None:
            return frame.display_bounds
        mons = query_hypr_monitors()
        if mons:
            m = next((x for x in mons if x.focused), mons[0])
            return (m.x, m.y, m.width, m.height)
        return (0, 0, 3440, 1440)

    def _map_xy(self, x: float, y: float, frame: ScreenFrame | None) -> tuple[int, int]:
        ox, oy, w, h = self._bounds(frame)
        if self.coord_space == "pixel":
            fw = float(frame.width if frame and frame.width > 0 else w)
            fh = float(frame.height if frame and frame.height > 0 else h)
            px = ox + float(x) * (w / fw)
            py = oy + float(y) * (h / fh)
        else:
            px = ox + max(0.0, min(1000.0, float(x))) / 1000.0 * (w - 1)
            py = oy + max(0.0, min(1000.0, float(y))) / 1000.0 * (h - 1)
        return (max(ox, min(ox + w - 1, int(round(px)))), max(oy, min(oy + h - 1, int(round(py)))))

    def find_control(self, query: str) -> tuple[int, int] | None:
        win = query_active_window()
        pid = int(win.get("pid") or 0)
        _, _, w, h = self._bounds(None)
        ctrls = list_focused_controls(target_pid=pid, screen_w=w, screen_h=h)
        hit = find_exact_control(query, ctrls)
        return (hit.x, hit.y) if hit else None

    def _open_app_sync(self, raw_name: str) -> None:
        name = raw_name.strip().strip('"').strip("'")
        if not name:
            return
        aliases = {
            "browser": ("google-chrome-stable", "chromium", "firefox"),
            "chrome": ("google-chrome-stable", "chromium"),
            "terminal": ("foot", "kitty", "alacritty", "ghostty"),
            "files": ("nautilus", "folio", "dolphin", "thunar"),
            "editor": ("plain", "code", "gnome-text-editor"),
        }
        cands = aliases.get(name.lower(), (name, name.lower()))
        for exe in cands:
            if shutil.which(exe):
                if shutil.which("uwsm-app"):
                    subprocess.Popen(["uwsm-app", "--", exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                else:
                    subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                return
        raise RuntimeError(f"Application not found: {name}")

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        t0 = time.perf_counter()
        v = cmd.verb.lower()
        a = cmd.args
        if v in ("noop", "done", "say", "escalate", "pen", "marker", "label", "caption", "clear"):
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if v == "wait":
            await asyncio.sleep(max(0, min(10_000, int(a.get("ms", 200)))) / 1000.0)
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        if self._paused:
            return ActionResult(command=cmd, ok=False, error="paused: user takeover or stop", elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        win = await asyncio.to_thread(query_active_window)
        guard = self.guardrails.evaluate(v, a, raw=cmd.raw, active_window=win)
        if guard.decision == "block":
            return ActionResult(command=cmd, ok=False, error=f"blocked: {guard.reason}", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if guard.decision == "confirm":
            self._pending_approval = (cmd, guard)
            if self._on_approval_needed is not None:
                self._on_approval_needed(cmd, guard)
            return ActionResult(command=cmd, ok=False, error=f"approval_required: {guard.reason}", elapsed_ms=(time.perf_counter() - t0) * 1000.0)

        try:
            await asyncio.to_thread(self._exec_sync, v, a, frame)
            return ActionResult(command=cmd, ok=True, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            return ActionResult(command=cmd, ok=False, error=str(exc), elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    def _exec_sync(self, v: str, a: dict[str, Any], frame: ScreenFrame | None) -> None:
        if v == "move":
            self._input.move_abs(*self._map_xy(a["x"], a["y"], frame))
        elif v == "click":
            px, py = self._map_xy(a["x"], a["y"], frame)
            self._input.click(px, py, button=str(a.get("button", "left")), count=max(1, int(a.get("count", 1))))
        elif v == "double_click":
            self._input.click(*self._map_xy(a["x"], a["y"], frame), button="left", count=2)
        elif v == "right_click":
            self._input.click(*self._map_xy(a["x"], a["y"], frame), button="right", count=1)
        elif v == "drag":
            x1, y1 = self._map_xy(a["x1"], a["y1"], frame)
            x2, y2 = self._map_xy(a["x2"], a["y2"], frame)
            self._input.drag(x1, y1, x2, y2)
        elif v == "scroll":
            self._input.move_abs(*self._map_xy(a["x"], a["y"], frame), smooth=False)
            self._input.scroll(dx=float(a.get("dx", 0)), dy=float(a.get("dy", 0)))
        elif v == "type":
            self._input.type_text(str(a.get("text", "")))
        elif v in ("press", "hotkey"):
            self._input.key_combo(list(a.get("keys") or []))
        elif v == "open_app":
            self._open_app_sync(str(a.get("text", "")))
        elif v == "open_url":
            url = str(a.get("text", "")).strip()
            if url and "://" not in url:
                url = "https://" + url
            if shutil.which("xdg-open"):
                subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            else:
                webbrowser.open(url)
        else:
            raise ValueError(f"Unsupported Hyprland action verb: {v}")

    def close(self) -> None:
        self._guard.stop()
        if hasattr(self._input, "close"):
            self._input.close()
