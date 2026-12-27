"""Unit tests for Hyprland/Wayland native modules (no live desktop clicks)."""
from __future__ import annotations

import io
import struct
import time

from PIL import Image

from skydive_agent.actions.atspi_grounder import find_exact_control, format_a11y_hint, redact_controls
from skydive_agent.actions.hypr_capture import compute_thumb_gray, frame_diff_mad
from skydive_agent.actions.hypr_executor import HyprlandExecutor
from skydive_agent.actions.takeover_guard import TakeoverGuard
from skydive_agent.actions.wayland_input import _wl_fixed, _wl_msg, _wl_str
from skydive_agent.actions.wayland_keymap import KEY_NAMES, MOD_BITS, build_us_xkb_keymap
from skydive_agent.audio.pipewire_io import PiperTTSPlayer
from skydive_agent.safety.guardrails import SafetyGuardrails
from skydive_agent.types import ActionCommand, ScreenFrame


def test_wayland_wire_framing():
    s = _wl_str("wl_seat")
    assert len(s) % 4 == 0
    assert struct.unpack("<I", s[:4])[0] == len(b"wl_seat\x00")
    msg = _wl_msg(2, 1, b"\x01\x02\x03\x04")
    oid, sz_op = struct.unpack("<II", msg[:8])
    assert oid == 2 and (sz_op >> 16) == 12 and (sz_op & 0xFFFF) == 1
    assert _wl_fixed(1.5) == 384


def test_xkb_keymap_contains_required_sections():
    km = build_us_xkb_keymap()
    assert km.endswith(b"\x00")
    for token in (b"xkb_keymap", b"xkb_keycodes", b"xkb_symbols", b"Control_L", b"Return"):
        assert token in km
    assert KEY_NAMES["return"] == 28 and KEY_NAMES["v"] == 47
    assert MOD_BITS["ctrl"] == 4 and MOD_BITS["super"] == 64


def test_frame_diff_detects_change():
    a = Image.new("RGB", (320, 180), (10, 10, 10))
    b = Image.new("RGB", (320, 180), (10, 10, 10))
    c = Image.new("RGB", (320, 180), (240, 240, 240))
    ta, tb, tc = compute_thumb_gray(a), compute_thumb_gray(b), compute_thumb_gray(c)
    assert frame_diff_mad(None, ta) == 255.0
    assert frame_diff_mad(ta, tb) == 0.0
    assert frame_diff_mad(ta, tc) > 200.0


def test_atspi_redaction_and_exact_match():
    raw = [
        {"role": "push button", "name": "Export CSV", "x": 200, "y": 300, "w": 80, "h": 40},
        {"role": "entry", "name": "Password input", "x": 500, "y": 500, "w": 120, "h": 40},
        {"role": "push button", "name": "API Key Copy", "x": 600, "y": 500, "w": 80, "h": 40},
        {"role": "push button", "name": "Save", "x": 100, "y": 100, "w": 50, "h": 30},
        {"role": "push button", "name": "Save", "x": 800, "y": 100, "w": 50, "h": 30},
    ]
    ctrls = redact_controls(raw)
    names = [c.name for c in ctrls]
    assert "Export CSV" in names
    assert "Password input" not in names and "API Key Copy" not in names
    assert find_exact_control("export csv", ctrls) is not None
    assert find_exact_control("save", ctrls) is None  # ambiguous
    assert "Export CSV" in format_a11y_hint(ctrls)


def test_takeover_guard_triggers_and_respects_grace():
    events = []
    pos = [100, 100]
    guard = TakeoverGuard(
        on_takeover=lambda e, a: events.append((e, a)),
        cursor_fn=lambda: (pos[0], pos[1]),
        threshold_px=25.0,
        poll_hz=120.0,
        grace_ms=40.0,
    )
    guard.start()
    try:
        # Own synthetic move inside grace window must NOT trigger.
        guard.note_synthetic_move(500, 500)
        pos[0], pos[1] = 520, 500
        time.sleep(0.02)
        assert not events
        # Wait past grace window, then move physically away -> must trigger quickly.
        time.sleep(0.05)
        pos[0], pos[1] = 700, 700
        t0 = time.perf_counter()
        while not events and (time.perf_counter() - t0) < 0.2:
            time.sleep(0.002)
        assert events and guard.triggered
        assert (time.perf_counter() - t0) < 0.1
    finally:
        guard.stop()


def test_guardrails_matrix():
    g = SafetyGuardrails("guide")
    assert g.evaluate("label", {"text": "hi"}).decision == "allow"
    assert g.evaluate("click", {"x": 100, "y": 100}).decision == "block"

    g.set_mode("smart")
    assert g.evaluate("click", {"x": 100, "y": 100}, active_window={"class": "foot", "title": "term"}).decision == "allow"
    assert g.evaluate("click", {"x": 100, "y": 100}, active_window={"class": "bitwarden", "title": "Bitwarden"}).decision == "confirm"
    assert g.evaluate("click", {"x": 100, "y": 100}, active_window={"class": "chrome", "title": "Vest Account 02"}).decision == "confirm"
    assert g.evaluate("run_bash", {"cmd": "rm -rf ~/Downloads/old"}, raw="rm -rf ~/Downloads/old").decision == "confirm"
    assert g.evaluate("run_bash", {"cmd": "cat .env"}, raw="cat .env").decision == "block"
    assert g.evaluate("click", {"x": 10, "y": 10}, target_label="Delete permanently").decision == "confirm"

    g.set_mode("ask")
    assert g.evaluate("click", {"x": 10, "y": 10}).decision == "confirm"

    g.set_mode("auto")
    assert g.evaluate("click", {"x": 10, "y": 10}).decision == "allow"
    assert g.evaluate("run_bash", {"cmd": "cat ~/.ssh/id_ed25519"}, raw="cat ~/.ssh/id_ed25519").decision == "block"
    assert g.evaluate("open_app", {"app": "~/wallet.json"}).decision == "block"
    assert g.evaluate("open_url", {"url": "file:///home/user/.env"}).decision == "block"

    # Regression checks for raw="" and newline-chained bash commands in smart mode
    g.set_mode("smart")
    assert g.evaluate("run_bash", {"cmd": "rm -rf /tmp/foo"}, raw="").decision == "confirm"
    assert g.evaluate("run_bash", {"cmd": "sudo ls"}, raw="").decision == "confirm"
    assert g.evaluate("run_bash", {"cmd": "echo hi\nrm -rf /tmp/x"}, raw="").decision == "confirm"


def test_guardrails_local_config(tmp_path):
    cfg = tmp_path / "guardrails.local.json"
    cfg.write_text(
        '{"extra_secret_paths": ["custom-vault"], "extra_sensitive_windows": ["\\\\bmy-bank\\\\b"]}',
        encoding="utf-8",
    )
    g = SafetyGuardrails(mode="auto", local_config_path=cfg)
    assert g.evaluate("run_bash", {"cmd": "cat ~/custom-vault/key"}).decision == "block"
    g.set_mode("smart")
    assert g.evaluate("click", {"x": 1, "y": 1}, active_window={"title": "My-Bank Portal"}).decision == "confirm"


def test_hypr_executor_ultrawide_mapping_and_pause():
    class FakeInput:
        def __init__(self):
            self.calls = []
            self.released = False
        def set_move_callback(self, cb): pass
        def click(self, x, y, **kw): self.calls.append(("click", x, y, kw))
        def release_all(self): self.released = True
        def close(self): pass

    fake = FakeInput()
    ex = HyprlandExecutor(coord_space="normalized", safety_mode="auto", input_backend=fake)
    frame = ScreenFrame(jpeg_bytes=b"", width=960, height=402, display_bounds=(0, 0, 3440, 1440))
    assert ex._map_xy(500, 500, frame) == (1720, 720)
    assert ex._map_xy(0, 0, frame) == (0, 0)
    assert ex._map_xy(1000, 1000, frame) == (3439, 1439)

    ex.pause()
    assert ex.paused and fake.released
    ex.close()


def test_piper_tts_available_and_stop_fast():
    tts = PiperTTSPlayer()
    assert tts.available
    elapsed_ms = tts.stop()
    assert elapsed_ms < 50.0
