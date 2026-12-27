"""Transparent GTK3 Layer-Shell + WebKit2 floating dock hosting the React Skydive UI."""
from __future__ import annotations

import json
from typing import Any, Callable

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
gi.require_version("WebKit2", "4.1")
from gi.repository import Gdk, Gtk, GtkLayerShell, WebKit2  # noqa: E402


class SkydiveDockWindow(Gtk.Window):
    """Bottom-center floating orb/capsule rendered by WebKit2 on an RGBA layer surface."""

    def __init__(
        self,
        *,
        ui_url: str,
        on_submit: Callable[[str], None],
        on_stop: Callable[[], None],
        on_clear: Callable[[], None],
        on_toggle_mic: Callable[[bool], None],
        on_set_mode: Callable[[str], None],
        on_approval: Callable[[bool], None],
        on_toggle_tts: Callable[[bool], None],
        on_set_voice: Callable[[str], None],
        on_quit: Callable[[], None],
        on_toggle_desktop_audio: Callable[[bool], None] | None = None,
        on_set_speed_tier: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(type=Gtk.WindowType.TOPLEVEL, title="Skydive")
        self.set_decorated(False)
        self.set_app_paintable(True)
        self.set_resizable(True)
        self.set_default_size(76, 76)
        self.set_size_request(76, 76)

        screen = self.get_screen()
        visual = screen.get_rgba_visual() if screen else None
        if visual is not None:
            self.set_visual(visual)

        GtkLayerShell.init_for_window(self)
        GtkLayerShell.set_layer(self, GtkLayerShell.Layer.OVERLAY)
        GtkLayerShell.set_namespace(self, "skydive-pill")
        GtkLayerShell.set_anchor(self, GtkLayerShell.Edge.BOTTOM, True)
        GtkLayerShell.set_margin(self, GtkLayerShell.Edge.BOTTOM, 18)
        GtkLayerShell.set_exclusive_zone(self, 0)
        GtkLayerShell.set_keyboard_mode(self, GtkLayerShell.KeyboardMode.NONE)

        self._callbacks = {
            "submit": on_submit,
            "stop": on_stop,
            "clear": on_clear,
            "toggle_mic": on_toggle_mic,
            "set_mode": on_set_mode,
            "approval": on_approval,
            "toggle_tts": on_toggle_tts,
            "set_voice": on_set_voice,
            "quit": on_quit,
            "toggle_desktop_audio": on_toggle_desktop_audio,
            "set_speed_tier": on_set_speed_tier,
        }

        ucm = WebKit2.UserContentManager()
        ucm.register_script_message_handler("skydive")
        ucm.connect("script-message-received::skydive", self._on_js_message)

        self._webview = WebKit2.WebView.new_with_user_content_manager(ucm)
        self._webview.set_background_color(Gdk.RGBA(0.0, 0.0, 0.0, 0.0))
        settings = self._webview.get_settings()
        settings.set_enable_javascript(True)
        settings.set_enable_webgl(False)
        settings.set_enable_smooth_scrolling(True)
        settings.set_hardware_acceleration_policy(WebKit2.HardwareAccelerationPolicy.ALWAYS)
        self._webview.connect("context-menu", lambda *_: True)

        self.add(self._webview)
        self._webview.load_uri(ui_url)
        self._ready = False
        self._queue: list[dict[str, Any]] = []
        self._webview.connect("load-changed", self._on_load_changed)

    def _on_load_changed(self, _wv: WebKit2.WebView, event: WebKit2.LoadEvent) -> None:
        if event == WebKit2.LoadEvent.FINISHED:
            self._ready = True
            for payload in self._queue:
                self._eval_event(payload)
            self._queue.clear()

    def _on_js_message(self, _ucm: WebKit2.UserContentManager, js_result: WebKit2.JavascriptResult) -> None:
        try:
            raw = js_result.get_js_value().to_string()
            msg = json.loads(raw)
        except Exception:
            return
        mtype = msg.get("type")
        if mtype == "resize":
            w = max(76, min(680, int(msg.get("w", 76))))
            h = max(76, min(520, int(msg.get("h", 76))))
            self.set_size_request(w, h)
            self.resize(w, h)
            self._webview.set_size_request(w, h)
            kb = GtkLayerShell.KeyboardMode.ON_DEMAND if msg.get("wants_keyboard") else GtkLayerShell.KeyboardMode.NONE
            GtkLayerShell.set_keyboard_mode(self, kb)
            return
        if mtype == "submit":
            self._callbacks["submit"](str(msg.get("text", "")))
        elif mtype == "stop":
            self._callbacks["stop"]()
        elif mtype == "clear":
            self._callbacks["clear"]()
        elif mtype == "toggle_mic":
            self._callbacks["toggle_mic"](bool(msg.get("enabled", False)))
        elif mtype == "set_mode":
            self._callbacks["set_mode"](str(msg.get("mode", "smart")))
        elif mtype == "approval":
            self._callbacks["approval"](bool(msg.get("approved", False)))
        elif mtype == "toggle_tts":
            self._callbacks["toggle_tts"](bool(msg.get("enabled", True)))
        elif mtype == "set_voice":
            self._callbacks["set_voice"](str(msg.get("voice", "af_heart")))
        elif mtype == "toggle_desktop_audio":
            if cb := self._callbacks.get("toggle_desktop_audio"):
                cb(bool(msg.get("enabled", False)))
        elif mtype == "set_speed_tier":
            if cb := self._callbacks.get("set_speed_tier"):
                cb(str(msg.get("tier", "balanced")))
        elif mtype == "quit":
            self._callbacks["quit"]()

    def _eval_event(self, payload: dict[str, Any]) -> None:
        js = f"window.__skydiveEvent && window.__skydiveEvent({json.dumps(payload)});"
        self._webview.evaluate_javascript(js, -1, None, None, None, None, None)

    def send_event(self, payload: dict[str, Any]) -> None:
        if not self._ready:
            self._queue.append(payload)
            return
        self._eval_event(payload)
