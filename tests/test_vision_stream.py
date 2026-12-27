"""Unit tests for Wayland screencopy, FrameRingBuffer, HyprCapture fallback, and harness fixes."""
from __future__ import annotations

import io
import struct
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.arena_browser import ArenaBrowser
from benchmarks.arena_runner import build_parser
from benchmarks.desktop_bench import _make_synthetic_ui_probe, _probe_grounder_endpoint
from skydive_agent.actions.hypr_capture import HyprCapture
from skydive_agent.actions.wayland_screencopy import (
    DRM_ABGR2101010,
    DRM_ABGR8888,
    DRM_ARGB2101010,
    DRM_XBGR2101010,
    DRM_XBGR8888,
    DRM_XRGB2101010,
    WL_SHM_ARGB8888,
    WL_SHM_XRGB8888,
    decode_shm_to_bgr,
    encode_shm_frame,
    resize_and_encode_bgr,
)
from skydive_agent.perception import FrameRingBuffer


def _pack_pixel_32(fmt: int, r: int, g: int, b: int) -> bytes:
    if fmt in (WL_SHM_ARGB8888, WL_SHM_XRGB8888):
        return bytes((b, g, r, 255))
    if fmt in (DRM_ABGR8888, DRM_XBGR8888):
        return bytes((r, g, b, 255))
    if fmt in (DRM_ARGB2101010, DRM_XRGB2101010):
        val = ((b << 2) & 0x3FF) | (((g << 2) & 0x3FF) << 10) | (((r << 2) & 0x3FF) << 20) | (0x3 << 30)
        return struct.pack("<I", val)
    if fmt in (DRM_ABGR2101010, DRM_XBGR2101010):
        val = ((r << 2) & 0x3FF) | (((g << 2) & 0x3FF) << 10) | (((b << 2) & 0x3FF) << 20) | (0x3 << 30)
        return struct.pack("<I", val)
    raise ValueError(fmt)


@pytest.mark.parametrize(
    "fmt",
    [
        WL_SHM_ARGB8888, WL_SHM_XRGB8888,
        DRM_ABGR8888, DRM_XBGR8888,
        DRM_ARGB2101010, DRM_XRGB2101010,
        DRM_ABGR2101010, DRM_XBGR2101010,
    ],
)
def test_decode_shm_to_bgr_formats_and_stride(fmt: int) -> None:
    w, h, stride = 2, 2, 12  # 4 bytes extra padding per row
    pad = b"\xaa\xbb\xcc\xdd"
    top = _pack_pixel_32(fmt, 200, 40, 16) + _pack_pixel_32(fmt, 12, 180, 32) + pad
    bot = _pack_pixel_32(fmt, 24, 60, 220) + _pack_pixel_32(fmt, 100, 100, 100) + pad
    bgr = decode_shm_to_bgr(top + bot, w, h, stride, fmt, y_invert=False)
    assert bgr.shape == (2, 2, 3)
    assert tuple(int(x) for x in bgr[0, 0]) == (16, 40, 200)
    assert tuple(int(x) for x in bgr[0, 1]) == (32, 180, 12)
    assert tuple(int(x) for x in bgr[1, 0]) == (220, 60, 24)

    inv = decode_shm_to_bgr(top + bot, w, h, stride, fmt, y_invert=True)
    assert tuple(int(x) for x in inv[0, 0]) == (220, 60, 24)


def test_decode_shm_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="Unsupported wl_shm format"):
        decode_shm_to_bgr(bytes(16), 2, 2, 8, 0xDEADBEEF)


def test_encode_shm_frame_and_fallback_resize() -> None:
    w, h = 160, 90
    raw = np.zeros((h, w, 4), dtype=np.uint8)
    raw[:, :, 2] = 180  # red in BGRA
    raw[:, :, 3] = 255
    jpg, nw, nh, thumb = encode_shm_frame(raw.tobytes(), w, h, w * 4, WL_SHM_XRGB8888, max_edge=80, jpeg_quality=80)
    assert jpg[:2] == b"\xff\xd8"
    assert (nw, nh) == (80, 45)
    assert thumb.shape == (36, 64)

    bgr = np.zeros((90, 160, 3), dtype=np.uint8)
    bgr[:, :, 0] = 220
    jpg2, nw2, nh2 = resize_and_encode_bgr(bgr, max_edge=80, jpeg_quality=75)
    assert jpg2[:2] == b"\xff\xd8" and (nw2, nh2) == (80, 45)


def test_frame_ring_buffer_window_motion_and_eviction() -> None:
    ring: FrameRingBuffer[str] = FrameRingBuffer(max_seconds=10.0, max_frames=50)
    assert ring.latest() is None
    assert ring.at_time(1.0) is None
    assert ring.motion_energy(0.0) == 0.0

    t_vals = [10.0, 12.0, 14.0, 16.0, 18.0]
    thumbs = [np.full((4, 4), i * 20.0, dtype=np.float32) for i in range(5)]
    for t, th in zip(t_vals, thumbs):
        ring.push(f"f{int(t)}", t_mono=t, thumb=th)

    assert len(ring) == 5
    assert ring.latest() is not None and ring.latest().frame == "f18"
    assert ring.at_time(13.8) is not None and ring.at_time(13.8).frame == "f14"
    win = ring.window(10.0, 18.0, max_frames=3)
    assert [e.frame for e in win] == ["f10", "f14", "f18"]
    assert pytest.approx(ring.motion_energy(12.0), rel=1e-3) == 20.0

    # Pushing at t=25.0 should evict entries older than 15.0.
    ring.push("f25", t_mono=25.0, thumb=np.full((4, 4), 100.0, dtype=np.float32))
    assert all(e.t_mono >= 15.0 for e in ring.window(0.0, 30.0, max_frames=10))


def test_frame_ring_buffer_thread_safe() -> None:
    ring: FrameRingBuffer[int] = FrameRingBuffer(max_seconds=12.0, max_frames=120)
    errs: list[Exception] = []

    def writer(base: int) -> None:
        try:
            for i in range(40):
                ring.push(base + i, t_mono=100.0 + i * 0.05)
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=writer, args=(k * 100,)) for k in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errs
    assert 1 <= len(ring) <= 120


def test_hypr_capture_falls_back_to_grim_on_screencopy_error() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), (10, 120, 200)).save(buf, format="PPM")
    ppm = buf.getvalue()

    cap = HyprCapture(max_edge=960, jpeg_quality=80, prefer_screencopy=True)
    with (
        patch.dict("os.environ", {"WAYLAND_DISPLAY": "wayland-1", "XDG_RUNTIME_DIR": "/run/user/1000"}),
        patch("skydive_agent.actions.hypr_capture.query_hypr_monitors", return_value=[]),
        patch("skydive_agent.actions.hypr_capture.WaylandScreencopy.capture_jpeg", side_effect=RuntimeError("no global")),
        patch("skydive_agent.actions.hypr_capture.subprocess.check_output", return_value=ppm) as mock_grim,
    ):
        frame = cap.capture(force=True)
        assert frame is not None and frame.jpeg_bytes[:2] == b"\xff\xd8"
        assert cap.last_backend == "grim"
        assert mock_grim.called
        # Second identical frame with force=False should be gated out.
        assert cap.capture(force=False, diff_threshold=1.0) is None
    cap.close()


def test_arena_browser_unmutes_headless_audio(tmp_path: Path) -> None:
    captured_kwargs: dict[str, object] = {}
    fake_page = MagicMock()
    fake_ctx = MagicMock()
    fake_ctx.new_page.return_value = fake_page
    fake_browser = MagicMock()
    fake_browser.new_context.return_value = fake_ctx
    fake_pw = MagicMock()
    fake_pw.chromium.launch.side_effect = lambda **kw: (captured_kwargs.update(kw) or fake_browser)
    fake_cm = MagicMock()
    fake_cm.start.return_value = fake_pw

    with (
        patch("playwright.sync_api.sync_playwright", return_value=fake_cm),
        patch("benchmarks.arena_browser._resolve_chromium_path", return_value="/usr/bin/chromium"),
    ):
        ab = ArenaBrowser(arena_dir=tmp_path, sink_name="icarus_bench_sink", headless=True)
        ab.start()
        try:
            assert captured_kwargs.get("ignore_default_args") == ["--mute-audio"]
            env = captured_kwargs.get("env")
            assert isinstance(env, dict) and env.get("PULSE_SINK") == "icarus_bench_sink"
        finally:
            ab.close()


def test_arena_runner_new_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.auto_start is False
    assert args.fps == 10.0
    assert args.audio_kind == 3
    args2 = build_parser().parse_args(["--auto-start", "--audio-kind", "2", "--fps", "15"])
    assert args2.auto_start is True and args2.audio_kind == 2 and args2.fps == 15.0


def test_desktop_bench_grounding_probe_mocked() -> None:
    jpg, label, box = _make_synthetic_ui_probe()
    assert jpg[:2] == b"\xff\xd8" and label == "Deploy"
    with patch("benchmarks.desktop_bench._http_ok", return_value=False):
        skipped = _probe_grounder_endpoint("d1-2B", "http://127.0.0.1:18495", jpg, label, box)
        assert skipped["status"] == "skipped"

    fake_resp = MagicMock()
    fake_resp.read.return_value = b'{"choices":[{"message":{"content":"780,780"}}]}'
    fake_resp.__enter__.return_value = fake_resp
    with (
        patch("benchmarks.desktop_bench._http_ok", return_value=True),
        patch("benchmarks.desktop_bench.urllib.request.urlopen", return_value=fake_resp),
    ):
        hit = _probe_grounder_endpoint("d1-2B", "http://127.0.0.1:18495", jpg, label, box)
        assert hit["status"] == "ok" and hit["hit"] is True
