"""Tests for overlay shapes, ws_bridge ink/audio/tier wiring, and offscreen Cairo proof."""
from __future__ import annotations

import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
HYPR_UI = REPO / "linux/hypr_ui"
if str(HYPR_UI) not in sys.path:
    sys.path.insert(0, str(HYPR_UI))

from overlay_shapes import ink_to_overlay_event  # noqa: E402
from ws_bridge import MEDIA_HEADER, SkydiveSessionClient  # noqa: E402


class _FakeBridge:
    def __init__(self) -> None:
        self.mode = "smart"
        self.stopped = False
        self.last_latency_ms = 12.5
        self.last_tier = "atspi"

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        pass


def _make_client() -> tuple[SkydiveSessionClient, list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, Any]]]:
    overlays: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    posted: list[tuple[str, Any]] = []
    client = SkydiveSessionClient(
        on_state=lambda *_: None,
        on_overlay=overlays.append,
        on_approval=lambda *_: None,
        bridge=_FakeBridge(),
        on_telemetry=telemetry.append,
    )
    client._post = lambda kind, payload: posted.append((kind, payload))  # type: ignore[method-assign]
    return client, overlays, telemetry, posted


def test_emit_ink_handles_all_shapes() -> None:
    client, overlays, _tel, _posted = _make_client()
    payloads = [
        {"shape": "pen", "color": "cyan", "params": {"norm_points": [[0.1, 0.1], [0.2, 0.2]]}},
        {"shape": "marker", "color": "amber", "params": {"norm_points": [[0.2, 0.3], [0.4, 0.3]]}},
        {"shape": "circle", "color": "emerald", "params": {"nx": 0.5, "ny": 0.5, "r": 0.08}},
        {"shape": "ellipse", "color": "rose", "params": {"nx": 0.4, "ny": 0.5, "rx": 0.12, "ry": 0.06, "angle": 18}},
        {"shape": "arrow", "color": "cyan", "params": {"norm_points": [[0.2, 0.2], [0.45, 0.38]]}},
        {"shape": "box", "color": "violet", "params": {"nx": 0.6, "ny": 0.2, "nw": 0.18, "nh": 0.14}},
        {"shape": "spotlight", "color": "cyan", "params": {"nx": 0.3, "ny": 0.45, "nw": 0.28, "nh": 0.22}},
        {"shape": "badge", "color": "amber", "params": {"nx": 0.3, "ny": 0.34, "number": 1}},
        {"shape": "label", "color": "emerald", "params": {"nx": 0.69, "ny": 0.2, "text": "Target panel"}},
        {"shape": "caption", "params": {"text": "Click Export CSV to save the report."}},
        {"shape": "clear", "params": {}},
    ]
    for p in payloads:
        client._emit_ink(p)
    kinds = [o["kind"] for o in overlays]
    assert kinds == [
        "pen", "marker", "circle", "ellipse", "arrow",
        "box", "spotlight", "badge", "label", "caption", "clear",
    ]
    assert overlays[3]["angle"] == 18.0
    assert overlays[7]["number"] == 1
    assert overlays[8]["text"] == "Target panel"


def test_ink_norm_points_polyline_fallbacks() -> None:
    ell = ink_to_overlay_event({"shape": "ellipse", "params": {"norm_points": [[0.2, 0.4], [0.6, 0.6]], "angle": -15}})
    assert ell and ell["kind"] == "ellipse" and abs(ell["x"] - 0.4) < 1e-6 and ell["angle"] == -15.0
    spot = ink_to_overlay_event({"shape": "spotlight", "params": {"norm_points": [[0.1, 0.2], [0.5, 0.6]]}})
    assert spot and spot["kind"] == "spotlight" and abs(spot["w"] - 0.4) < 1e-6
    box = ink_to_overlay_event({"shape": "box", "params": {"norm_points": [[0.1, 0.2], [0.3, 0.5]]}})
    assert box and box["kind"] == "box" and abs(box["x"] - 0.1) < 1e-6


def test_desktop_audio_off_by_default_and_emits_kind3() -> None:
    client, _overlays, _tel, posted = _make_client()
    assert client._desktop_audio_on is False
    assert client._desktop_audio is None

    class _FakeReader:
        def __init__(self, on_chunk: Any, **_kw: Any) -> None:
            self._on_chunk = on_chunk
            self.running = False

        def start(self) -> str:
            self.running = True
            return "default_sink.monitor"

        def stop(self) -> None:
            self.running = False

    client._desktop_audio = _FakeReader(client._on_desktop_audio_chunk)  # type: ignore[assignment]
    client.toggle_desktop_audio(True)
    assert client._desktop_audio_on is True
    client._on_desktop_audio_chunk(b"\x01\x02" * 64, time.monotonic())
    bin_frames = [p for k, p in posted if k == "bytes"]
    assert len(bin_frames) == 1
    kind, _ts, seq = MEDIA_HEADER.unpack_from(bin_frames[0], 0)
    assert kind == 3 and seq == 1
    client.toggle_desktop_audio(False)
    assert client._desktop_audio_on is False
    assert client._desktop_audio.running is False  # type: ignore[attr-defined]


def test_speed_tier_switching_and_telemetry() -> None:
    client, _overlays, telemetry, posted = _make_client()
    assert client._speed_tier == "balanced"
    client.set_speed_tier("turbo")
    assert client._speed_tier == "turbo"
    assert telemetry[-1]["tier"] == "turbo"
    assert any(k == "json" and p.get("type") == "session.config" and p["data"]["speed_tier"] == "turbo" for k, p in posted)
    client.set_speed_tier("guide")
    assert client._bridge.mode == "guide"
    client.set_speed_tier("bogus")
    assert client._speed_tier == "guide"


def test_cairo_offscreen_render_all_shapes(tmp_path: Path) -> None:
    out = tmp_path / "overlay_shapes_proof.png"
    script = f"""
import sys, cairo
sys.path.insert(0, {str(HYPR_UI)!r})
from overlay_shapes import Annotation, ClickRipple, CursorTrailPoint, draw_annotation, draw_cursor, draw_cursor_trail, draw_ripple
w, h = 1280, 720
surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
cr = cairo.Context(surf)
cr.set_source_rgb(0.10, 0.12, 0.16); cr.rectangle(0, 0, w, h); cr.fill()
cr.set_source_rgb(0.18, 0.21, 0.27); cr.rectangle(180, 170, 380, 260); cr.fill()
cr.rectangle(680, 120, 420, 340); cr.fill()
now, t0 = 100.0, 99.2
shapes = [
    Annotation(kind="spotlight", x=0.29, y=0.42, w=0.27, h=0.30, color="cyan", created_at=t0),
    Annotation(kind="ellipse", x=0.29, y=0.42, w=0.11, h=0.06, angle=-14.0, color="rose", width=4.0, created_at=t0),
    Annotation(kind="box", x=0.58, y=0.22, w=0.24, h=0.22, color="violet", width=3.0, created_at=t0),
    Annotation(kind="arrow", points=[(0.58, 0.33), (0.41, 0.40)], color="cyan", width=3.5, created_at=t0),
    Annotation(kind="pen", points=[(0.62, 0.56), (0.68, 0.53), (0.75, 0.57), (0.82, 0.54)], color="emerald", width=4.0, created_at=t0),
    Annotation(kind="marker", points=[(0.60, 0.64), (0.84, 0.64)], color="amber", width=4.0, created_at=t0),
    Annotation(kind="badge", x=0.29, y=0.25, number=1, color="amber", created_at=t0),
    Annotation(kind="badge", x=0.58, y=0.22, number=2, color="emerald", created_at=t0),
    Annotation(kind="label", x=0.70, y=0.20, text="Export Report Panel", color="violet", created_at=t0),
    Annotation(kind="caption", text="Step 1: Highlight the export trigger, then confirm in the side panel.", created_at=t0),
]
for a in shapes:
    if a.kind == "spotlight": draw_annotation(cr, a, w, h, now)
for a in shapes:
    if a.kind not in ("spotlight", "caption"): draw_annotation(cr, a, w, h, now)
draw_ripple(cr, ClickRipple(x=0.29, y=0.42, created_at=now - 0.18, color="cyan"), w, h, now)
draw_cursor_trail(cr, [CursorTrailPoint(0.50, 0.36, now - 0.18), CursorTrailPoint(0.45, 0.38, now - 0.10), CursorTrailPoint(0.40, 0.40, now - 0.02)], w, h, now)
draw_cursor(cr, 0.40 * w, 0.40 * h)
for a in shapes:
    if a.kind == "caption": draw_annotation(cr, a, w, h, now)
surf.write_to_png({str(out)!r})
"""
    res = subprocess.run(["/usr/bin/python3", "-c", script], capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, f"Cairo render failed:\n{res.stderr}"
    assert out.exists() and out.stat().st_size > 15_000
    assert struct.unpack_from(">II", out.read_bytes(), 16) == (1280, 720)
