"""Client-side Hyprland action bridge for `/v1/session` `computer.commands`.

CRITICAL: `/v1/session` `translate_command_to_skydive()` converts normalized
0..1000 model coordinates into `frame.width x frame.height` pixel coordinates,
so this bridge instantiates `HyprlandExecutor(coord_space="pixel")`.
"""
from __future__ import annotations

import asyncio, re, sys, threading, time
from pathlib import Path
from typing import Any, Callable

_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from skydive_agent.actions.atspi_grounder import list_focused_controls  # noqa: E402
from skydive_agent.actions.hypr_capture import query_active_window, query_hypr_monitors  # noqa: E402
from skydive_agent.actions.hypr_executor import HyprlandExecutor  # noqa: E402
from skydive_agent.actions.parser import parse_action_line  # noqa: E402
from skydive_agent.actions.takeover_guard import TakeoverGuard  # noqa: E402
from skydive_agent.decision.hybrid_reflex import execute_hypr_reflex, find_fuzzy_atspi_control, match_hybrid_reflex  # noqa: E402
from skydive_agent.safety.guardrails import SafetyGuardrails  # noqa: E402
from skydive_agent.types import ScreenFrame  # noqa: E402


class HyprActionBridge:
    """Executes `/v1/session` command batches with Wayland input, guardrails, and takeover."""

    def __init__(
        self,
        *,
        on_state: Callable[[str, str], None],
        on_overlay: Callable[[dict[str, Any]], None],
        on_approval: Callable[[str], None],
        on_takeover: Callable[[], None] | None = None,
        safety_mode: str = "smart",
        executor: Any | None = None,
    ) -> None:
        self._on_state = on_state
        self._on_overlay = on_overlay
        self._on_approval = on_approval
        self._on_takeover_cb = on_takeover
        self.guardrails = SafetyGuardrails(mode=safety_mode)  # type: ignore[arg-type]
        self._executor = executor or HyprlandExecutor(coord_space="pixel", safety_mode="auto")
        self._guard = TakeoverGuard(on_takeover=self._handle_takeover)
        if hasattr(self._executor, "_input") and hasattr(self._executor._input, "set_move_callback"):
            self._executor._input.set_move_callback(self._guard.note_synthetic_move)
        self._stop_evt = threading.Event()
        self._approval_evt = threading.Event()
        self._approval_result = False
        self._awaiting_approval = False
        self.last_latency_ms: float | None = None
        self.last_tier: str = ""

    @property
    def mode(self) -> str:
        return self.guardrails.mode

    def set_mode(self, mode: str) -> None:
        self.guardrails.set_mode(mode)

    def _handle_takeover(self, _exp: tuple[int, int], _act: tuple[int, int]) -> None:
        self._stop_evt.set()
        self._executor.pause()
        self._on_state("PAUSED", "Mouse moved — you have control.")
        if self._on_takeover_cb is not None:
            self._on_takeover_cb()

    def stop(self) -> None:
        self._stop_evt.set()
        self._approval_result = False
        self._approval_evt.set()
        self._guard.stop()
        self._executor.pause()

    def resolve_approval(self, approved: bool) -> None:
        self._approval_result = bool(approved)
        self._approval_evt.set()

    def try_atspi_fastpath(self, instruction: str) -> str | None:
        """Zero-GPU Tier 0 Hyprland reflex + AT-SPI2 exact/fuzzy shortcut."""
        t0 = time.perf_counter()
        reflex = match_hybrid_reflex(instruction)
        if reflex is not None and reflex.hypr_args is not None and self.mode != "guide":
            ok, note = execute_hypr_reflex(reflex)
            if ok:
                ms = (time.perf_counter() - t0) * 1000.0
                self.last_latency_ms, self.last_tier = round(ms, 1), "reflex"
                return f"Reflex: {note} ({ms:.0f} ms)"
        if reflex is not None and reflex.kind == "clear":
            self._on_overlay({"kind": "clear"})
            self.last_latency_ms, self.last_tier = 0.0, "reflex"
            return "Cleared overlay (0 ms)"
        low = instruction.strip().lower()
        if not low.startswith(("click ", "point to ", "show me ")):
            return None
        query = re.sub(r"^(?:click|point to|show me)(?: the)?\s+", "", low).rstrip(".?!")
        if not query or len(query.split()) > 5:
            return None
        win = query_active_window()
        mons = query_hypr_monitors()
        sw, sh = (mons[0].width, mons[0].height) if mons else (3440, 1440)
        hit = find_fuzzy_atspi_control(query, list_focused_controls(target_pid=int(win.get("pid") or 0), screen_w=sw, screen_h=sh))
        if hit is None:
            return None
        nx, ny = hit.x / 1000.0, hit.y / 1000.0
        ms = (time.perf_counter() - t0) * 1000.0
        if low.startswith("click ") and self.mode != "guide":
            g = self.guardrails.evaluate("click", {"x": hit.x, "y": hit.y}, active_window=win, target_label=hit.name)
            if g.decision != "allow":
                return None
            px, py = int(round(nx * (sw - 1))), int(round(ny * (sh - 1)))
            self._on_overlay({"kind": "cursor", "x": nx, "y": ny})
            self._on_overlay({"kind": "ripple", "x": nx, "y": ny})
            self._executor._input.click(px, py)
            self.last_latency_ms, self.last_tier = round(ms, 1), "atspi"
            return f"AT-SPI click '{hit.name}' ({ms:.0f} ms)"
        self._on_overlay({"kind": "circle", "x": nx, "y": ny, "w": 0.04, "color": "cyan"})
        self._on_overlay({"kind": "label", "x": nx, "y": ny, "text": hit.name, "color": "cyan"})
        self.last_latency_ms, self.last_tier = round(ms, 1), "atspi"
        return f"AT-SPI point '{hit.name}' ({ms:.0f} ms)"

    @staticmethod
    def _normalize_wire_line(line: str) -> str:
        s = (line or "").strip()
        if s.startswith("double "):
            return "double_click " + s[7:]
        if s.startswith("click ") and s.endswith(" right"):
            return "right_click " + s[6:-6].strip()
        return s

    async def execute_batch(self, cmds: list[dict[str, Any]], frame: ScreenFrame | None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        self._stop_evt.clear()
        self._executor.resume()
        if self.mode != "guide":
            self._guard.start()
        try:
            for item in cmds:
                cid = item.get("cmd_id", "")
                t0 = time.perf_counter()
                parsed = parse_action_line(self._normalize_wire_line(str(item.get("line", ""))))
                if parsed is None:
                    results.append({"cmd_id": cid, "ok": True, "error": None, "exec_ms": 0.0, "at": time.time()})
                    continue
                if self._stop_evt.is_set():
                    results.append({"cmd_id": cid, "ok": False, "error": "stopped", "exec_ms": 0.0, "at": time.time()})
                    continue
                win = await asyncio.to_thread(query_active_window)
                g = self.guardrails.evaluate(parsed.verb, parsed.args, raw=parsed.raw, active_window=win)
                if g.decision == "block":
                    self._on_state("GUIDE" if self.mode == "guide" else "PAUSED", g.reason)
                    results.append({"cmd_id": cid, "ok": False, "error": f"blocked: {g.reason}", "exec_ms": 0.0, "at": time.time()})
                    continue
                if g.decision == "confirm":
                    self._guard.stop()
                    self._awaiting_approval = True
                    self._approval_evt.clear()
                    self._approval_result = False
                    self._on_approval(g.reason)
                    approved = await asyncio.to_thread(self._approval_evt.wait, 60.0)
                    self._awaiting_approval = False
                    if not (approved and self._approval_result):
                        self._on_state("READY", "Action denied.")
                        results.append({"cmd_id": cid, "ok": False, "error": "denied_by_user", "exec_ms": 0.0, "at": time.time()})
                        continue
                    self._executor.resume()
                    self._guard.start()

                tgt = item.get("target")
                if tgt and frame and frame.width > 0 and frame.height > 0:
                    nx = float(tgt.get("x", 0)) / float(frame.width)
                    ny = float(tgt.get("y", 0)) / float(frame.height)
                    self._on_overlay({"kind": "cursor", "x": nx, "y": ny})
                    if parsed.verb in ("click", "double_click", "right_click"):
                        self._on_overlay({"kind": "ripple", "x": nx, "y": ny})
                self._on_state("ACTING", parsed.raw[:64])
                res = await self._executor.execute(parsed, frame)
                results.append({
                    "cmd_id": cid, "ok": res.ok, "error": res.error,
                    "exec_ms": round((time.perf_counter() - t0) * 1000.0, 1), "at": time.time(),
                })
        finally:
            self._guard.stop()
        return results

    def close(self) -> None:
        self.stop()
        if hasattr(self._executor, "close"):
            self._executor.close()
