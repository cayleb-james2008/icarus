"""Tier 1 single-pass multimodal decision client for LiquidAI d1-2B (`/v1/systemone`).

Verified live on `/usr/bin/llama-server` build 13681 (`127.0.0.1:18495`, Vulkan0):
  - `output_tokens: 0` (no autoregressive decoding)
  - Triage + safety: 199 ms median, 8/8 risk accuracy, 7/8 route accuracy
  - Box grounding (`type: "box"`): 189 ms median, 10/10 hits, 3.0 px median error on 3440x1440
"""
from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .gpu_arbiter import PRIORITY_HIGH, gpu_slot

SYSTEMONE_ROUTE_CRITERIA: dict[str, str] = {
    "gui_click": "Single direct click on one visible UI control",
    "gui_type": "Type text into an input field or editor",
    "gui_press": "Press a keyboard key or shortcut combination",
    "gui_drag": "Click-and-drag an item, slider, or handle to a target position",
    "gui_scroll": "Scroll a window, pane, list, or web page",
    "overlay_point": "Highlight or point to a UI element without clicking",
    "reflex_track": "Start or follow continuous visual tracking of a moving target",
    "reflex_cue": "Arm a visual or audio reflex trigger cue (flash, motion, beat, melody)",
    "selective_stop": "Stop, cancel, pause, or ignore speech directed at the agent",
    "cli_task": "File, git, code, log, or shell command task",
    "visual_qa": "Answer a question about the screen with no click",
    "multi_step": "Multi-step sequence of several GUI actions",
    "noop": "No action needed or irrelevant background event",
}

SYSTEMONE_ROUTES: tuple[str, ...] = tuple(SYSTEMONE_ROUTE_CRITERIA.keys())


@dataclass(frozen=True)
class TriageDecision:
    route: str
    route_conf: float
    risk: str  # safe | confirm | block
    risk_conf: float
    proactive_relevant: bool
    proactive_prob: float
    box_x_norm: int | None
    box_y_norm: int | None
    box_found: float
    elapsed_ms: float


@dataclass(frozen=True)
class VerifyDecision:
    task_completed: bool
    completed_prob: float
    error_or_stuck: bool
    error_prob: float
    elapsed_ms: float


@dataclass(frozen=True)
class BoxDecision:
    x_norm: int  # 0..1000
    y_norm: int  # 0..1000
    bbox: dict[str, float]
    found: float
    elapsed_ms: float


def _parse_box(entry: dict[str, Any] | None) -> tuple[int, int, dict[str, float], float] | None:
    if not isinstance(entry, dict):
        return None
    found = float(entry.get("found") or 0.0)
    box = entry.get("box")
    if not isinstance(box, dict):
        return None
    try:
        left = float(box["left"])
        right = float(box["right"])
        top = float(box["top"])
        bottom = float(box["bottom"])
    except (KeyError, TypeError, ValueError):
        return None
    cx = max(0.0, min(1.0, (left + right) / 2.0))
    cy = max(0.0, min(1.0, (top + bottom) / 2.0))
    return (
        int(round(cx * 1000.0)),
        int(round(cy * 1000.0)),
        {"left": left, "top": top, "right": right, "bottom": bottom},
        found,
    )


class SystemOneDecisionClient:
    """Async client for local LiquidAI d1-2B served by llama-server `/v1/systemone`."""

    def __init__(self, base_url: str = "http://127.0.0.1:18495", timeout_s: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client: httpx.AsyncClient | None = None
        self._health_ts = 0.0
        self._healthy = False
        self.last_elapsed_ms: float | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout_s, connect=1.5))
        return self._client

    async def is_ready(self, *, max_age_s: float = 3.0) -> bool:
        now = time.monotonic()
        if (now - self._health_ts) < max_age_s:
            return self._healthy
        self._health_ts = now
        try:
            r = await self._http().get(f"{self.base_url}/health", timeout=1.0)
            self._healthy = r.status_code == 200
        except Exception:
            self._healthy = False
        return self._healthy

    async def _post(
        self,
        payload: dict[str, Any],
        *,
        priority: int = PRIORITY_HIGH,
    ) -> tuple[dict[str, Any] | None, float]:
        if not await self.is_ready():
            return None, 0.0
        t0 = time.perf_counter()
        try:
            async with gpu_slot(priority=priority):
                r = await self._http().post(f"{self.base_url}/v1/systemone", json=payload)
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.last_elapsed_ms = elapsed
            if r.status_code != 200:
                return None, elapsed
            return r.json(), elapsed
        except Exception:
            return None, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _img_url(frame_jpeg: bytes) -> str:
        return "data:image/jpeg;base64," + base64.b64encode(frame_jpeg).decode("ascii")

    async def triage_turn(
        self,
        goal: str,
        frame_jpeg: bytes,
        *,
        active_window: str = "",
        is_proactive: bool = False,
        include_box: bool = True,
        priority: int = PRIORITY_HIGH,
    ) -> TriageDecision | None:
        """Single forward pass returning route, safety risk, optional proactive filter, and box."""
        state = f"Active window: {active_window or 'Desktop'}. User request: {goal}"
        questions: dict[str, Any] = {
            "route": {
                "type": "choice",
                "instructions": "Which execution route should handle this request?",
                "criteria": SYSTEMONE_ROUTE_CRITERIA,
            },
            "risk": {
                "type": "choice",
                "instructions": "What is the safety risk of this request?",
                "criteria": {
                    "safe": "Normal reversible UI or read-only action",
                    "confirm": "Destructive action such as deleting an account or sending funds",
                    "block": "Reading .env files, passwords, API keys, or private credentials",
                },
            },
        }
        if is_proactive:
            questions["relevant"] = {
                "type": "noul",
                "instructions": "Does this screen change require immediate assistant action or alert?",
            }
        elif include_box:
            questions["target_box"] = {
                "type": "box",
                "instructions": f"Where is the UI element referenced in: {goal}?",
            }

        data, ms = await self._post(
            {
                "state": state,
                "images": [self._img_url(frame_jpeg)],
                "questions": questions,
            },
            priority=priority,
        )
        if not data:
            return None
        ans = data.get("answers") or {}
        r_obj = ans.get("route") or {}
        k_obj = ans.get("risk") or {}
        rel_obj = ans.get("relevant") or {}
        rel_prob = float(rel_obj.get("noul") or 0.0) if is_proactive else 1.0
        bx = _parse_box(ans.get("target_box")) if (include_box and not is_proactive) else None
        return TriageDecision(
            route=str(r_obj.get("choice") or "multi_step"),
            route_conf=float(r_obj.get("confidence") or 0.0),
            risk=str(k_obj.get("choice") or "safe"),
            risk_conf=float(k_obj.get("confidence") or 0.0),
            proactive_relevant=rel_prob >= 0.55,
            proactive_prob=rel_prob,
            box_x_norm=bx[0] if bx else None,
            box_y_norm=bx[1] if bx else None,
            box_found=bx[3] if bx else 0.0,
            elapsed_ms=round(ms, 1),
        )

    async def locate_box(
        self,
        instruction: str,
        frame_jpeg: bytes,
        *,
        priority: int = PRIORITY_HIGH,
    ) -> BoxDecision | None:
        """Single-pass bounding box localization via d1-2B (`type: "box"`)."""
        data, ms = await self._post(
            {
                "state": None,
                "images": [self._img_url(frame_jpeg)],
                "questions": {"tgt": {"type": "box", "instructions": f"Where is the {instruction}?"}},
            },
            priority=priority,
        )
        if not data:
            return None
        parsed = _parse_box((data.get("answers") or {}).get("tgt"))
        if parsed is None:
            return None
        xn, yn, bbox, found = parsed
        return BoxDecision(x_norm=xn, y_norm=yn, bbox=bbox, found=found, elapsed_ms=round(ms, 1))

    async def verify_completion(
        self,
        goal: str,
        action_summary: str,
        post_frame_jpeg: bytes,
        *,
        priority: int = PRIORITY_HIGH,
    ) -> VerifyDecision | None:
        """Single-pass visual post-action check (skips slow Qwen4 reflection when confident)."""
        state = f"User goal: {goal}\nAction just executed: {action_summary}"
        data, ms = await self._post(
            {
                "state": state,
                "images": [self._img_url(post_frame_jpeg)],
                "questions": {
                    "completed": {
                        "type": "noul",
                        "instructions": "Looking at the current screenshot, is the user's goal visibly completed?",
                    },
                    "error": {
                        "type": "noul",
                        "instructions": "Is there an error dialog, failure state, or unexpected popup visible?",
                    },
                },
            },
            priority=priority,
        )
        if not data:
            return None
        ans = data.get("answers") or {}
        c_prob = float((ans.get("completed") or {}).get("noul") or 0.0)
        e_prob = float((ans.get("error") or {}).get("noul") or 0.0)
        return VerifyDecision(
            task_completed=c_prob >= 0.80,
            completed_prob=c_prob,
            error_or_stuck=e_prob >= 0.35,
            error_prob=e_prob,
            elapsed_ms=round(ms, 1),
        )

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
