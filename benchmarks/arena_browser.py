"""Isolated Playwright Chromium host for black-box Skydive-Arena evaluation.

Only interacts with the public UI: opens `#agentGuide` to read `#prompt`, clicks start,
captures rendered viewport JPEGs, injects real mouse/keyboard input, and reads the final
displayed 0-1000 numeric score from the result screen.
"""
from __future__ import annotations

import functools
import http.server
import os
import re
import shlex
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .virtual_audio import VIRTUAL_SINK_NAME

VIEWPORT = {"width": 1280, "height": 800}
DEFAULT_ARENA_DIR = Path(__file__).resolve().parents[1] / "skydive-arena"
_SCORE_SLASH_RE = re.compile(r"\b(\d{1,4})\s*/\s*1000\b")
_SCORE_PLAIN_RE = re.compile(r"^\s*(\d{1,4})\s*$")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def parse_score_text(text: str | None) -> int | None:
    """Parse a displayed end-of-task score in [0, 1000] from visible result text."""
    if not text:
        return None
    m = _SCORE_SLASH_RE.search(text)
    if m:
        val = int(m.group(1))
        return val if 0 <= val <= 1000 else None
    m = _SCORE_PLAIN_RE.match(text)
    if m:
        val = int(m.group(1))
        return val if 0 <= val <= 1000 else None
    return None


def _resolve_chromium_path() -> str | None:
    # Prefer /usr/bin/chromium directly to avoid user wrapper scripts that touch CDP 9222.
    for c in ("/usr/bin/chromium", "/usr/bin/google-chrome-stable", "/usr/bin/chromium-browser"):
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which("chromium")


_KEY_MAP = {
    "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape",
    "space": "Space", "tab": "Tab", "backspace": "Backspace", "delete": "Delete",
    "up": "ArrowUp", "arrowup": "ArrowUp", "down": "ArrowDown", "arrowdown": "ArrowDown",
    "left": "ArrowLeft", "arrowleft": "ArrowLeft", "right": "ArrowRight", "arrowright": "ArrowRight",
    "ctrl": "Control", "control": "Control", "alt": "Alt", "shift": "Shift", "meta": "Meta", "super": "Meta",
}


def _norm_key_combo(raw: str) -> str:
    parts = [p.strip() for p in raw.split("+") if p.strip()]
    return "+".join(_KEY_MAP.get(p.lower(), p) for p in parts)


def _parse_int_pair(tokens: list[str], start: int) -> tuple[int, int] | None:
    if start + 1 >= len(tokens):
        return None
    try:
        return int(round(float(tokens[start]))), int(round(float(tokens[start + 1])))
    except ValueError:
        return None


class ArenaBrowser:
    """Manages an ephemeral loopback server and an isolated SwiftShader Chromium instance."""

    def __init__(
        self,
        arena_dir: Path | None = None,
        *,
        sink_name: str = VIRTUAL_SINK_NAME,
        headless: bool = True,
        viewport: dict[str, int] | None = None,
    ) -> None:
        self.arena_dir = Path(arena_dir or DEFAULT_ARENA_DIR).resolve()
        self.sink_name = sink_name
        self.headless = headless
        self.viewport = dict(viewport or VIEWPORT)
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self.page: Any = None
        self.base_url: str = ""

    def start(self) -> "ArenaBrowser":
        if not self.arena_dir.is_dir():
            raise FileNotFoundError(f"skydive-arena directory not found: {self.arena_dir}")
        handler = functools.partial(_QuietHandler, directory=str(self.arena_dir))
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        env = dict(os.environ)
        env["PULSE_SINK"] = self.sink_name
        args = [
            "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
            "--autoplay-policy=no-user-gesture-required", "--disable-dev-shm-usage",
            "--no-first-run", "--no-default-browser-check",
        ]
        launch_kwargs: dict[str, Any] = {
            "headless": self.headless,
            "env": env,
            "args": args,
            "ignore_default_args": ["--mute-audio"],
        }
        exe = _resolve_chromium_path()
        if exe:
            launch_kwargs["executable_path"] = exe
        self._browser = self._pw.chromium.launch(**launch_kwargs)
        self._context = self._browser.new_context(viewport=self.viewport)
        self.page = self._context.new_page()
        self.page.set_default_timeout(12000)
        return self

    def _task_scope(self, task_id: str) -> tuple[Any, bool]:
        if task_id == "cups":
            if self.page.locator("#cupGame").count() > 0:
                return self.page.frame_locator("#cupGame"), True
            return self.page, True
        return self.page, False

    def open_task(self, task_id: str, lang: str = "en") -> str:
        """Navigate to task_id and return ONLY the official public #prompt text."""
        assert self.page is not None
        url = f"{self.base_url}/?lang={lang}"
        self.page.goto(url, wait_until="domcontentloaded")
        self.page.wait_for_selector(".tile")
        if task_id == "cups":
            self.page.click('[href="#cups"], [href^="cups.html"]')
        else:
            self.page.click(f'[href="#{task_id}"]')
        scope, is_cups = self._task_scope(task_id)
        scope.locator(".how-steps li").first.wait_for(state="visible", timeout=15000)
        scope.locator("#agentGuide").click()
        prompt_text = scope.locator("#prompt").input_value().strip()
        close_sel = "#guideClose" if is_cups else "#close"
        scope.locator(close_sel).click()
        return prompt_text

    def start_task(self, task_id: str) -> None:
        """Click the public Start button for task_id."""
        assert self.page is not None
        scope, is_cups = self._task_scope(task_id)
        if is_cups:
            scope.locator("#btnStart").click()
            scope.locator("#lobby").wait_for(state="hidden", timeout=10000)
        else:
            scope.locator("#start").click()
            self.page.wait_for_selector("#stage > :not(style)", state="attached", timeout=15000)

    def capture_jpeg(self, quality: int = 75) -> bytes:
        assert self.page is not None
        return self.page.screenshot(type="jpeg", quality=max(30, min(95, int(quality))))

    def execute_command(self, line: str, target: dict[str, Any] | None = None) -> tuple[bool, str | None]:
        """Inject a single Icarus computer.commands line via real Playwright input."""
        assert self.page is not None
        raw = line.strip()
        try:
            tokens = shlex.split(raw)
        except ValueError as exc:
            return False, f"parse_error:{exc}"
        if not tokens:
            return False, "empty_command"
        verb = tokens[0].lower()
        mouse = self.page.mouse
        kb = self.page.keyboard

        def _xy(idx: int = 1) -> tuple[int, int] | None:
            if target and "x" in target and "y" in target:
                return int(round(float(target["x"]))), int(round(float(target["y"])))
            return _parse_int_pair(tokens, idx)

        try:
            if verb == "move":
                pt = _xy()
                if pt is None: return False, "missing_coords"
                mouse.move(*pt)
            elif verb in ("click", "double", "double_click", "right_click"):
                pt = _xy()
                if pt is None: return False, "missing_coords"
                is_right = verb == "right_click" or (len(tokens) >= 4 and tokens[3].lower() == "right")
                if verb in ("double", "double_click"): mouse.dblclick(*pt)
                elif is_right: mouse.click(*pt, button="right")
                else: mouse.click(*pt)
            elif verb in ("mouse_down", "mouse_up"):
                pt = _xy()
                if pt is not None: mouse.move(*pt)
                mouse.down() if verb == "mouse_down" else mouse.up()
            elif verb in ("drag", "stroke"):
                pts = [p for i in range(1, len(tokens), 2) if (p := _parse_int_pair(tokens, i)) is not None]
                if len(pts) < 2: return False, "need_two_points"
                mouse.move(*pts[0])
                mouse.down()
                for px, py in pts[1:]:
                    mouse.move(px, py, steps=4)
                mouse.up()
            elif verb == "scroll":
                if len(tokens) >= 5 and (pt := _parse_int_pair(tokens, 1)) is not None:
                    mouse.move(*pt)
                    mouse.wheel(float(tokens[3]), float(tokens[4]))
                else:
                    mouse.wheel(float(tokens[1]) if len(tokens) > 1 else 0.0, float(tokens[2]) if len(tokens) > 2 else 0.0)
            elif verb == "type":
                kb.type(tokens[1] if len(tokens) == 2 else " ".join(tokens[1:]))
            elif verb in ("press", "hotkey"):
                if len(tokens) < 2: return False, "missing_key"
                kb.press(_norm_key_combo("+".join(tokens[1:])))
            elif verb == "hold_key":
                if len(tokens) < 2: return False, "missing_key"
                key_name = _norm_key_combo(tokens[1])
                ms = max(50.0, min(3000.0, float(tokens[2]) if len(tokens) > 2 else 300.0))
                kb.down(key_name)
                try:
                    time.sleep(ms / 1000.0)
                finally:
                    kb.up(key_name)
            elif verb == "wait":
                time.sleep(max(0.0, min(5.0, (float(tokens[1]) if len(tokens) > 1 else 100.0) / 1000.0)))
            return True, None
        except Exception as exc:
            return False, str(exc)

    def poll_result_score(self, task_id: str) -> int | None:
        """Read ONLY the visible final settlement score on the result screen (0-1000)."""
        assert self.page is not None
        scope, is_cups = self._task_scope(task_id)
        try:
            loc = scope.locator("#results.show #resultsCard .big") if is_cups else scope.locator(".result:has(#retry) .big")
            if loc.count() == 0 or not loc.first.is_visible():
                return None
            return parse_score_text(loc.first.inner_text())
        except Exception:
            return None

    def close(self) -> None:
        for obj, method in ((self._context, "close"), (self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    getattr(obj, method)()
                except Exception:
                    pass
        self._context = self._browser = self._pw = self.page = None
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        self._thread = None

    def __enter__(self) -> "ArenaBrowser":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
