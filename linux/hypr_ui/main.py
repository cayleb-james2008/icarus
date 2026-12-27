#!/usr/bin/env python3
"""Entry point for the native GTK3 Layer-Shell + WebKit2 Icarus UI on Hyprland."""
from __future__ import annotations

import argparse, os, shutil, signal, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk  # noqa: E402

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from action_bridge import HyprActionBridge  # noqa: E402
from dock_window import SkydiveDockWindow  # noqa: E402
from overlay import Annotation, SkydiveOverlayWindow  # noqa: E402
from ws_bridge import SkydiveSessionClient  # noqa: E402

VLM_HEALTH_URL = "http://127.0.0.1:18494/health"
LAUNCHER = shutil.which("icarus") or shutil.which("skydive") or str(Path.home() / ".local/bin/icarus")


def _map_phase(state: str) -> str:
    low = (state or "").lower()
    if "listen" in low:
        return "listening"
    if "think" in low:
        return "thinking"
    if "act" in low or "work" in low:
        return "acting"
    if "pause" in low:
        return "paused"
    if "confirm" in low:
        return "confirm"
    if "offline" in low:
        return "offline"
    return "idle"


def _http_ok(url: str, timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def start_ipc_server(sock_path: Path, on_cmd: Any, stop_evt: threading.Event) -> threading.Thread:
    """Listen on a mode-0600 Unix socket for toggle/stop/quit/ping commands (avoids SIGUSR1)."""
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    sock_path.unlink(missing_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(8)
    srv.settimeout(0.25)

    def _serve() -> None:
        try:
            while not stop_evt.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(0.5)
                    try:
                        cmd = conn.recv(128).decode("utf-8", "replace").strip().lower()
                    except OSError:
                        continue
                    if cmd == "ping":
                        conn.sendall(b"pong\n")
                    elif cmd in ("toggle", "stop", "quit"):
                        on_cmd(cmd)
                        conn.sendall(b"ok\n")
                    else:
                        conn.sendall(b"err\n")
        finally:
            try:
                srv.close()
            except OSError:
                pass
            sock_path.unlink(missing_ok=True)

    t = threading.Thread(target=_serve, name="skydive-ipc", daemon=True)
    t.start()
    return t


class SkydiveRunner:
    def __init__(self, *, mode: str, ws_url: str, ui_url: str, wait_vlm: bool = False) -> None:
        self._overlay = SkydiveOverlayWindow()
        self._dock: SkydiveDockWindow | None = None
        self._client: SkydiveSessionClient | None = None
        self._init_mode = mode
        self._ws_url = ws_url
        self._ui_url = ui_url
        self._wait_vlm = wait_vlm
        self._stop_evt = threading.Event()
        self._quitting = False

    def start(self) -> None:
        def on_state(s: str, n: str = "") -> None:
            def _push() -> bool:
                if self._dock is None:
                    return False
                phase = _map_phase(s)
                if n.startswith("Heard: "):
                    self._dock.send_event({"type": "transcript", "text": n[7:]})
                elif phase == "idle" and n and n not in ("Stopped.", "Connected (full-duplex)", "Mic muted."):
                    self._dock.send_event({"type": "reply", "text": n})
                self._dock.send_event({"type": "state", "phase": phase, "label": n if phase in ("thinking", "acting", "paused") else ""})
                return False
            GLib.idle_add(_push)

        def on_overlay(ev: dict[str, Any]) -> None:
            def _push() -> bool:
                if ev.get("kind") == "caption" and self._dock is not None:
                    self._dock.send_event({"type": "reply", "text": str(ev.get("text", ""))})
                    return False
                self._apply_overlay(ev)
                return False
            GLib.idle_add(_push)

        def on_approval(reason: str) -> None:
            GLib.idle_add(lambda: (self._dock.send_event({"type": "approval", "reason": reason}), False)[1] if self._dock else False)

        def on_telemetry(data: dict[str, Any]) -> None:
            def _push() -> bool:
                if self._dock is not None:
                    self._dock.send_event({"type": "telemetry", **data})
                return False
            GLib.idle_add(_push)

        bridge = HyprActionBridge(on_state=on_state, on_overlay=on_overlay, on_approval=on_approval, safety_mode=self._init_mode)
        self._client = SkydiveSessionClient(
            ws_url=self._ws_url, on_state=on_state, on_overlay=on_overlay,
            on_approval=on_approval, bridge=bridge, safety_mode=self._init_mode,
            on_telemetry=on_telemetry,
        )
        self._dock = SkydiveDockWindow(
            ui_url=self._ui_url,
            on_submit=self._client.submit_task,
            on_stop=self._handle_stop,
            on_clear=self._overlay.clear_all,
            on_toggle_mic=self._client.toggle_mic,
            on_set_mode=self._client.set_mode,
            on_approval=self._client.resolve_approval,
            on_toggle_tts=self._client.set_tts_enabled,
            on_set_voice=self._client.set_voice,
            on_quit=self._handle_ui_quit,
            on_toggle_desktop_audio=self._client.toggle_desktop_audio,
            on_set_speed_tier=self._client.set_speed_tier,
        )
        self._dock.send_event({"type": "mode", "mode": self._init_mode})
        self._dock.send_event({"type": "voice", "voice": self._client._tts.voice})
        # Overlay stays hidden/unmapped until an annotation or virtual cursor is active.
        self._dock.show_all()
        self._client.start()
        if self._wait_vlm:
            threading.Thread(target=self._poll_vlm_ready, name="skydive-vlm-wait", daemon=True).start()

    def _poll_vlm_ready(self) -> None:
        if _http_ok(VLM_HEALTH_URL):
            return
        GLib.idle_add(lambda: (self._dock and self._dock.send_event({"type": "state", "phase": "thinking", "label": "Starting Holo4…"}), False)[1])
        for _ in range(90):
            if self._stop_evt.is_set():
                return
            if _http_ok(VLM_HEALTH_URL):
                GLib.idle_add(lambda: (self._dock and self._dock.send_event({"type": "state", "phase": "idle", "label": ""}), False)[1])
                return
            time.sleep(1.0)
        GLib.idle_add(lambda: (self._dock and self._dock.send_event({"type": "state", "phase": "offline", "label": "Vision server unavailable"}), False)[1])

    def _apply_overlay(self, ev: dict[str, Any]) -> None:
        kind = ev.get("kind")
        if kind == "cursor":
            self._overlay.move_cursor(ev["x"], ev["y"])
        elif kind == "ripple":
            self._overlay.add_ripple(ev["x"], ev["y"], ev.get("color", "cyan"))
        elif kind == "clear":
            self._overlay.clear_all()
        elif kind in ("label", "box", "circle", "ellipse", "arrow", "spotlight", "badge", "pen", "marker", "caption"):
            kwargs: dict[str, Any] = {
                "kind": kind, "x": float(ev.get("x", 0.0)), "y": float(ev.get("y", 0.0)),
                "w": float(ev.get("w", 0.0)), "h": float(ev.get("h", 0.0)),
                "text": str(ev.get("text", "")), "color": str(ev.get("color", "cyan")),
                "points": ev.get("points") or [],
            }
            if ev.get("angle") is not None:
                kwargs["angle"] = float(ev["angle"])
            if ev.get("number") is not None:
                kwargs["number"] = ev["number"]
            if ev.get("width") is not None:
                kwargs["width"] = float(ev["width"])
            if ev.get("ttl_s") is not None:
                kwargs["ttl_s"] = float(ev["ttl_s"])
            self._overlay.add_annotation(Annotation(**kwargs))

    def _handle_stop(self) -> None:
        if self._client:
            self._client.stop()
        self._overlay.clear_all()

    def _handle_toggle_expand(self) -> None:
        if self._dock:
            self._dock.send_event({"type": "toggle_expand"})

    def _handle_ui_quit(self) -> None:
        """Triggered by the UI Quit button: also stops backend and VLM via launcher."""
        if not self._quitting:
            try:
                subprocess.Popen(
                    [LAUNCHER, "--quit"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                )
            except OSError:
                pass
        self._handle_quit()

    def _handle_quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self._stop_evt.set()
        if self._client:
            self._client.close()
        self._overlay.clear_all()
        Gtk.main_quit()

    def dispatch_ipc(self, cmd: str) -> None:
        if cmd == "toggle":
            GLib.idle_add(self._handle_toggle_expand)
        elif cmd == "stop":
            GLib.idle_add(self._handle_stop)
        elif cmd == "quit":
            GLib.idle_add(self._handle_quit)


def main() -> int:
    parser = argparse.ArgumentParser(description="Icarus native Hyprland UI")
    parser.add_argument("--mode", default="smart", choices=["smart", "guide", "ask", "auto"])
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8790/v1/session")
    parser.add_argument("--ui-url", default="http://127.0.0.1:8790/ui/index.html")
    parser.add_argument("--wait-vlm", action="store_true")
    args = parser.parse_args()

    state_dir = Path.home() / ".local/state/skydive"
    state_dir.mkdir(parents=True, exist_ok=True)
    pid_file = state_dir / "ui.pid"
    sock_path = state_dir / "ui.sock"
    pid_file.write_text(str(os.getpid()))

    runner = SkydiveRunner(mode=args.mode, ws_url=args.ws_url, ui_url=args.ui_url, wait_vlm=args.wait_vlm)
    start_ipc_server(sock_path, runner.dispatch_ipc, runner._stop_evt)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, lambda: (runner._handle_quit(), False)[1])
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, lambda: (runner._handle_quit(), False)[1])
    runner.start()
    try:
        Gtk.main()
        return 0
    finally:
        runner._stop_evt.set()
        sock_path.unlink(missing_ok=True)
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
