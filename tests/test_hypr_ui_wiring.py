"""Unit tests for linux/hypr_ui dock_window & main callback/overlay wiring without GTK."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HYPR_UI_DIR = REPO_ROOT / "linux" / "hypr_ui"


def _load_overlay_shapes() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("overlay_shapes_test", HYPR_UI_DIR / "overlay_shapes.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["overlay_shapes_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_gi_stubs() -> dict[str, types.ModuleType]:
    gi = types.ModuleType("gi")
    gi.require_version = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    class _FakeWindow:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def set_decorated(self, *_args: Any) -> None: pass
        def set_app_paintable(self, *_args: Any) -> None: pass
        def set_resizable(self, *_args: Any) -> None: pass
        def set_default_size(self, *_args: Any) -> None: pass
        def set_size_request(self, *_args: Any) -> None: pass
        def resize(self, *_args: Any) -> None: pass
        def get_screen(self) -> Any: return None
        def set_visual(self, *_args: Any) -> None: pass
        def add(self, *_args: Any) -> None: pass

    gtk = types.ModuleType("gi.repository.Gtk")
    gtk.Window = _FakeWindow  # type: ignore[attr-defined]
    gtk.WindowType = types.SimpleNamespace(TOPLEVEL=0)  # type: ignore[attr-defined]
    gtk.main_quit = MagicMock()  # type: ignore[attr-defined]
    gtk.main = MagicMock()  # type: ignore[attr-defined]

    gdk = types.ModuleType("gi.repository.Gdk")
    gdk.RGBA = lambda *args: args  # type: ignore[attr-defined]

    glib = types.ModuleType("gi.repository.GLib")
    glib.idle_add = lambda fn, *args: fn(*args)  # type: ignore[attr-defined]
    glib.PRIORITY_DEFAULT = 0  # type: ignore[attr-defined]
    glib.unix_signal_add = MagicMock()  # type: ignore[attr-defined]

    layer = types.ModuleType("gi.repository.GtkLayerShell")
    layer.Layer = types.SimpleNamespace(OVERLAY=0)  # type: ignore[attr-defined]
    layer.Edge = types.SimpleNamespace(BOTTOM=0)  # type: ignore[attr-defined]
    layer.KeyboardMode = types.SimpleNamespace(NONE=0, ON_DEMAND=1)  # type: ignore[attr-defined]
    for fn_name in ("init_for_window", "set_layer", "set_namespace", "set_anchor", "set_margin", "set_exclusive_zone", "set_keyboard_mode"):
        setattr(layer, fn_name, MagicMock())

    webkit = types.ModuleType("gi.repository.WebKit2")
    webkit.HardwareAccelerationPolicy = types.SimpleNamespace(ALWAYS=0)  # type: ignore[attr-defined]
    webkit.LoadEvent = types.SimpleNamespace(FINISHED=3)  # type: ignore[attr-defined]
    webkit.UserContentManager = lambda: MagicMock()  # type: ignore[attr-defined]
    webkit.WebView = types.SimpleNamespace(new_with_user_content_manager=lambda _ucm: MagicMock())  # type: ignore[attr-defined]

    repo = types.ModuleType("gi.repository")
    repo.Gtk = gtk  # type: ignore[attr-defined]
    repo.Gdk = gdk  # type: ignore[attr-defined]
    repo.GLib = glib  # type: ignore[attr-defined]
    repo.GtkLayerShell = layer  # type: ignore[attr-defined]
    repo.WebKit2 = webkit  # type: ignore[attr-defined]
    gi.repository = repo  # type: ignore[attr-defined]
    return {
        "gi": gi,
        "gi.repository": repo,
        "gi.repository.Gtk": gtk,
        "gi.repository.Gdk": gdk,
        "gi.repository.GLib": glib,
        "gi.repository.GtkLayerShell": layer,
        "gi.repository.WebKit2": webkit,
    }


def _load_with_stubs(module_name: str, filename: str, extra_stubs: dict[str, Any] | None = None) -> types.ModuleType:
    saved: dict[str, Any] = {}
    stubs = _make_gi_stubs()
    if extra_stubs:
        stubs.update(extra_stubs)
    for k, v in stubs.items():
        if k in sys.modules:
            saved[k] = sys.modules[k]
        sys.modules[k] = v
    try:
        spec = importlib.util.spec_from_file_location(module_name, HYPR_UI_DIR / filename)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k in stubs:
            if k in saved:
                sys.modules[k] = saved[k]
            else:
                sys.modules.pop(k, None)


def _js_result(payload: dict[str, Any]) -> Any:
    js_val = types.SimpleNamespace(to_string=lambda: json.dumps(payload))
    return types.SimpleNamespace(get_js_value=lambda: js_val)


def test_dock_window_wires_desktop_audio_and_speed_tier() -> None:
    dock_mod = _load_with_stubs("dock_window_test", "dock_window.py")
    on_audio = MagicMock()
    on_tier = MagicMock()
    dock = dock_mod.SkydiveDockWindow(
        ui_url="http://127.0.0.1:8790/ui/index.html",
        on_submit=MagicMock(),
        on_stop=MagicMock(),
        on_clear=MagicMock(),
        on_toggle_mic=MagicMock(),
        on_set_mode=MagicMock(),
        on_approval=MagicMock(),
        on_toggle_tts=MagicMock(),
        on_set_voice=MagicMock(),
        on_quit=MagicMock(),
        on_toggle_desktop_audio=on_audio,
        on_set_speed_tier=on_tier,
    )
    dock._on_js_message(None, _js_result({"type": "toggle_desktop_audio", "enabled": True}))
    dock._on_js_message(None, _js_result({"type": "toggle_desktop_audio"}))
    dock._on_js_message(None, _js_result({"type": "set_speed_tier", "tier": "turbo"}))
    dock._on_js_message(None, _js_result({"type": "set_speed_tier"}))

    assert on_audio.call_args_list == [((True,),), ((False,),)]
    assert on_tier.call_args_list == [(("turbo",),), (("balanced",),)]


def test_dock_window_handles_optional_callbacks_omitted() -> None:
    dock_mod = _load_with_stubs("dock_window_optional_test", "dock_window.py")
    dock = dock_mod.SkydiveDockWindow(
        ui_url="http://127.0.0.1:8790/ui/index.html",
        on_submit=MagicMock(),
        on_stop=MagicMock(),
        on_clear=MagicMock(),
        on_toggle_mic=MagicMock(),
        on_set_mode=MagicMock(),
        on_approval=MagicMock(),
        on_toggle_tts=MagicMock(),
        on_set_voice=MagicMock(),
        on_quit=MagicMock(),
    )
    dock._on_js_message(None, _js_result({"type": "toggle_desktop_audio", "enabled": True}))
    dock._on_js_message(None, _js_result({"type": "set_speed_tier", "tier": "turbo"}))


def _load_main_module(overlay_shapes_mod: types.ModuleType) -> tuple[types.ModuleType, dict[str, MagicMock]]:
    created: dict[str, MagicMock] = {}

    def _make_client(**kwargs: Any) -> MagicMock:
        m = MagicMock()
        m.init_kwargs = kwargs
        m._tts = types.SimpleNamespace(voice="af_heart")
        created["client"] = m
        return m

    def _make_dock(**kwargs: Any) -> MagicMock:
        m = MagicMock()
        m.init_kwargs = kwargs
        created["dock"] = m
        return m

    def _make_overlay() -> MagicMock:
        m = MagicMock()
        created["overlay"] = m
        return m

    action_bridge_mod = types.ModuleType("action_bridge")
    action_bridge_mod.HyprActionBridge = MagicMock()  # type: ignore[attr-defined]
    dock_window_mod = types.ModuleType("dock_window")
    dock_window_mod.SkydiveDockWindow = _make_dock  # type: ignore[attr-defined]
    overlay_mod = types.ModuleType("overlay")
    overlay_mod.Annotation = overlay_shapes_mod.Annotation  # type: ignore[attr-defined]
    overlay_mod.SkydiveOverlayWindow = _make_overlay  # type: ignore[attr-defined]
    ws_bridge_mod = types.ModuleType("ws_bridge")
    ws_bridge_mod.SkydiveSessionClient = _make_client  # type: ignore[attr-defined]

    mod = _load_with_stubs(
        "hypr_ui_main_test",
        "main.py",
        extra_stubs={
            "action_bridge": action_bridge_mod,
            "dock_window": dock_window_mod,
            "overlay": overlay_mod,
            "ws_bridge": ws_bridge_mod,
        },
    )
    return mod, created


def test_runner_wires_telemetry_audio_and_speed_tier() -> None:
    shapes = _load_overlay_shapes()
    main_mod, created = _load_main_module(shapes)
    runner = main_mod.SkydiveRunner(mode="smart", ws_url="ws://x", ui_url="http://y")
    runner.start()

    client = created["client"]
    dock = created["dock"]
    assert dock.init_kwargs["on_toggle_desktop_audio"] is client.toggle_desktop_audio
    assert dock.init_kwargs["on_set_speed_tier"] is client.set_speed_tier

    on_telemetry = client.init_kwargs["on_telemetry"]
    on_telemetry({"tier": "turbo", "latencyMs": 123.4})
    dock.send_event.assert_any_call({"type": "telemetry", "tier": "turbo", "latencyMs": 123.4})


def test_poll_vlm_ready_reports_holo4(monkeypatch: pytest.MonkeyPatch) -> None:
    shapes = _load_overlay_shapes()
    main_mod, created = _load_main_module(shapes)
    runner = main_mod.SkydiveRunner(mode="smart", ws_url="ws://x", ui_url="http://y")
    runner.start()
    dock = created["dock"]
    dock.send_event.reset_mock()

    checks = iter([False, True])
    monkeypatch.setattr(main_mod, "_http_ok", lambda _url, timeout=1.0: next(checks))
    monkeypatch.setattr(main_mod.time, "sleep", lambda _s: None)
    runner._poll_vlm_ready()

    assert dock.send_event.call_args_list[0].args[0] == {
        "type": "state",
        "phase": "thinking",
        "label": "Starting Holo4…",
    }
    assert dock.send_event.call_args_list[1].args[0] == {
        "type": "state",
        "phase": "idle",
        "label": "",
    }


@pytest.mark.parametrize(
    "kind",
    ["label", "box", "circle", "ellipse", "arrow", "spotlight", "badge", "pen", "marker", "caption"],
)
def test_apply_overlay_handles_all_shapes_and_forwards_fields(kind: str) -> None:
    shapes = _load_overlay_shapes()
    main_mod, created = _load_main_module(shapes)
    runner = main_mod.SkydiveRunner(mode="smart", ws_url="ws://x", ui_url="http://y")
    runner.start()
    overlay = created["overlay"]

    runner._apply_overlay({
        "kind": kind,
        "x": 0.25,
        "y": 0.75,
        "w": 0.2,
        "h": 0.1,
        "text": "hi",
        "color": "emerald",
        "points": [(0.1, 0.2), (0.3, 0.4)],
        "angle": 15.5,
        "number": 3,
        "width": 4.5,
        "ttl_s": 12.0,
    })

    assert overlay.add_annotation.call_count == 1
    ann = overlay.add_annotation.call_args.args[0]
    assert isinstance(ann, shapes.Annotation)
    assert ann.kind == kind
    assert ann.angle == 15.5
    assert ann.number == 3
    assert ann.width == 4.5
    assert ann.ttl_s == 12.0
    assert ann.points == [(0.1, 0.2), (0.3, 0.4)]
