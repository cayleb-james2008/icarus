"""Tier 2 specialist GUI grounding client for GroundGUI-8B (llama-server :18496).

Uses the verbatim `ScaleCUAToolCallPrompt._GROUNDING_SYSTEM["desktop"]` system prompt
from PrentisAI/GroundGUI (95.2% ScreenSpot-v2, 63.9% ScreenSpot-Pro, 65.4% OSWorld-G).
"""
from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .gpu_arbiter import gpu_slot

GROUNDGUI_DESKTOP_SYSTEM_PROMPT = r"""You are an autonomous GUI agent capable of operating on desktops, mobile devices, and web browsers. Your primary function is to analyze a screen capture, locate the target UI element, and issue the single appropriate action that fulfills the given instruction.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\n* The screen's resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.\n* `left_click_drag`: Press the left mouse button at the start point with coordinate (x, y), drag to the end point with coordinate2 (x2, y2), and release.\n* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.\n* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.\n* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.\n* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen.", "enum": ["mouse_move", "left_click", "left_click_drag", "right_click", "middle_click", "double_click", "triple_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move`, `action=left_click`, `action=left_click_drag`, `action=right_click`, `action=middle_click`, `action=double_click`, and `action=triple_click`.", "type": "array"}, "coordinate2": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to drag the cursor to. Required only by `action=left_click_drag`.", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

## Input Specification
- A screenshot of the current screen + an instruction describing the action to perform.

## Output Format
- Emit exactly one <tool_call></tool_call> block containing a single JSON object with the function name and its arguments.
- Coordinates are integers in a 1000x1000 space (x measured from the left edge, y from the top edge).

## Note
- Choose exactly one function whose name and arguments are defined in the tool schema above.
- Do not output anything other than the <tool_call></tool_call> block."""

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", re.S)
_COORD_RE = re.compile(r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
_ACTION_RE = re.compile(r'"action"\s*:\s*"([a-z_]+)"')


@dataclass(frozen=True)
class GroundResult:
    x_norm: int  # 0..1000
    y_norm: int  # 0..1000
    action: str
    raw: str
    elapsed_ms: float


def parse_groundgui_output(text: str, default_action: str = "left_click") -> tuple[str, int, int] | None:
    """Parse `<tool_call>` JSON or coordinate regex into `(action, x_0_1000, y_0_1000)`."""
    raw = (text or "").strip()
    if not raw:
        return None
    action = default_action
    if m := _TOOL_CALL_RE.search(raw):
        try:
            obj = json.loads(m.group(1))
            args = obj.get("arguments") or obj
            act = str(args.get("action") or default_action)
            coord = args.get("coordinate")
            if isinstance(coord, list) and len(coord) >= 2:
                x, y = float(coord[0]), float(coord[1])
                if 0 <= x <= 1000 and 0 <= y <= 1000:
                    return act, int(round(x)), int(round(y))
        except Exception:
            pass
    if am := _ACTION_RE.search(raw):
        action = am.group(1)
    if cm := _COORD_RE.search(raw):
        x, y = float(cm.group(1)), float(cm.group(2))
        if 0 <= x <= 1000 and 0 <= y <= 1000:
            return action, int(round(x)), int(round(y))
    return None


class GroundGUIClient:
    """Async client for local GroundGUI-8B served by llama-server."""

    def __init__(self, base_url: str = "http://127.0.0.1:18496", timeout_s: float = 15.0) -> None:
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

    async def warmup(self) -> float | None:
        """Prefill the immutable GroundGUI system prompt into slot 0 KV cache."""
        if not await self.is_ready(max_age_s=0.0):
            return None
        t0 = time.perf_counter()
        payload = {
            "model": "skydive-grounder",
            "messages": [
                {"role": "system", "content": GROUNDGUI_DESKTOP_SYSTEM_PROMPT},
                {"role": "user", "content": "Ready."},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "cache_prompt": True,
            "id_slot": 0,
        }
        try:
            async with gpu_slot():
                await self._http().post(f"{self.base_url}/v1/chat/completions", json=payload)
            return round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception:
            return None

    async def ground_action(
        self,
        instruction: str,
        frame_jpeg: bytes,
        *,
        action: str = "left_click",
        use_prefill: bool = False,
    ) -> GroundResult | None:
        if not await self.is_ready():
            return None
        b64 = base64.b64encode(frame_jpeg).decode("ascii")
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": GROUNDGUI_DESKTOP_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": instruction.strip()},
                ],
            },
        ]
        if use_prefill:
            messages.append({
                "role": "assistant",
                "content": f'<tool_call>\n{{"name": "computer_use", "arguments": {{"action": "{action}", "coordinate": [',
            })
        payload: dict[str, Any] = {
            "model": "skydive-grounder",
            "messages": messages,
            "max_tokens": 14 if use_prefill else 40,
            "temperature": 0.0,
            "top_k": 1,
            "stop": ["]" if use_prefill else "</tool_call>"],
            "cache_prompt": True,
            "id_slot": 0,
        }
        t0 = time.perf_counter()
        try:
            async with gpu_slot():
                resp = await self._http().post(f"{self.base_url}/v1/chat/completions", json=payload)
            if resp.status_code != 200:
                return None
            content = str(resp.json()["choices"][0]["message"].get("content") or "")
        except Exception:
            return None
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.last_elapsed_ms = elapsed
        full = (
            f'<tool_call>{{"name": "computer_use", "arguments": {{"action": "{action}", "coordinate": [{content}]}}}}</tool_call>'
            if use_prefill
            else content
        )
        parsed = parse_groundgui_output(full, default_action=action)
        if parsed is None:
            return None
        act, x, y = parsed
        return GroundResult(x_norm=x, y_norm=y, action=act, raw=full, elapsed_ms=round(elapsed, 1))

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
