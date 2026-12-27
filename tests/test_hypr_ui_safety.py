"""Regression tests for Hyprland keybinding safety, Unix IPC, lazy overlay, and TTS toggle."""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HYPR_UI = REPO / "linux/hypr_ui"
if str(HYPR_UI) not in sys.path:
    sys.path.insert(0, str(HYPR_UI))


def test_skydive_lua_avoids_scratchpad_collision() -> None:
    lua = Path.home() / ".config/hypr/skydive.lua"
    if not lua.exists():
        return
    text = lua.read_text()
    # Active lines only (ignore comments): Skydive registers zero global hotkeys.
    code_lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    active = "\n".join(code_lines)
    assert "o.bind(" not in active
    assert "skydive-pill" in active
    assert "skydive-overlay" in active

    if shutil.which("hyprctl"):
        res = subprocess.run(["hyprctl", "binds", "-j"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and res.stdout.strip():
            binds = json.loads(res.stdout)
            s_binds = [b for b in binds if b.get("modmask") == 72 and str(b.get("key", "")).upper() == "S"]
            skydive_binds = [b for b in binds if "skydive" in json.dumps(b).lower()]
            assert len(s_binds) == 1 and "scratchpad" in str(s_binds[0].get("description", "")).lower()
            assert len(skydive_binds) == 0


def test_main_does_not_override_sigusr1_or_sigusr2() -> None:
    src = (HYPR_UI / "main.py").read_text()
    assert "signal.SIGUSR1" not in src
    assert "signal.SIGUSR2" not in src
    assert "start_ipc_server" in src


def test_unix_ipc_server_protocol(tmp_path: Path) -> None:
    sock_path = tmp_path / "ui.sock"
    script = f"""
import socket, sys, threading, time
from pathlib import Path
sys.path.insert(0, {str(HYPR_UI)!r})
import main as ui_main
received = []
stop_evt = threading.Event()
sock_path = Path({str(sock_path)!r})
ui_main.start_ipc_server(sock_path, received.append, stop_evt)
for _ in range(40):
    if sock_path.exists():
        break
    time.sleep(0.02)
assert sock_path.exists()
assert (sock_path.stat().st_mode & 0o777) == 0o600
def send(msg):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        s.connect(str(sock_path))
        s.sendall((msg + "\\n").encode())
        return s.recv(64).decode().strip()
assert send("ping") == "pong"
assert send("toggle") == "ok"
assert send("stop") == "ok"
assert send("bogus") == "err"
assert received == ["toggle", "stop"]
stop_evt.set()
time.sleep(0.35)
assert not sock_path.exists()
"""
    res = subprocess.run(["/usr/bin/python3", "-c", script], capture_output=True, text=True, timeout=10)
    assert res.returncode == 0, f"IPC test failed:\nstdout={res.stdout}\nstderr={res.stderr}"


def test_session_client_tts_toggle_suppresses_and_stops() -> None:
    import asyncio
    from ws_bridge import SkydiveSessionClient  # type: ignore[import-not-found]

    class _FakeBridge:
        mode = "smart"
        def set_mode(self, _m: str) -> None:
            pass
        def close(self) -> None:
            pass

    client = SkydiveSessionClient(
        on_state=lambda *_: None,
        on_overlay=lambda *_: None,
        on_approval=lambda *_: None,
        bridge=_FakeBridge(),
    )
    calls: list[str] = []

    class _FakeTTS:
        available = True
        def stop(self) -> None:
            calls.append("stop")
        def speak(self, text: str, async_play: bool = True, on_done=None) -> None:
            calls.append(f"speak:{text}")
            if on_done:
                on_done()

    client._tts = _FakeTTS()  # type: ignore[assignment]
    client.set_tts_enabled(False)
    assert calls == ["stop"]
    asyncio.run(client._handle_event(None, {"type": "tts.speak", "data": {"text": "hello"}}))
    assert calls == ["stop"]
    client.set_tts_enabled(True)
    asyncio.run(client._handle_event(None, {"type": "tts.speak", "data": {"text": "hi"}}))
    assert calls == ["stop", "speak:hi"]


def test_overlay_lazy_source_contract() -> None:
    src = (HYPR_UI / "overlay.py").read_text()
    assert 'self.connect("size-allocate", self._apply_click_through)' in src
    assert "self._area.input_shape_combine_region(empty)" in src
    assert "self._visible = False" in src
    assert "self.hide()" in src
    # main.py must NOT eagerly show_all() the overlay at startup.
    main_src = (HYPR_UI / "main.py").read_text()
    assert "self._overlay.show_all()" not in main_src


def test_pipewire_mic_raw_pcm_and_ws_bridge_voice_contracts() -> None:
    import inspect
    from skydive_agent.audio.pipewire_io import PipeWireMicReader, PiperTTSPlayer
    import numpy as np

    # Source contract: pw-record MUST pass --raw (otherwise emits big-endian .au garbage!)
    src = inspect.getsource(PipeWireMicReader.start)
    assert '"--raw"' in src
    assert '"--latency"' in src

    # Real 0.25s capture check: never emits b'.snd' Sun AU header or clipped 15k+ RMS noise
    chunks: list[bytes] = []
    mic = PipeWireMicReader(on_chunk=chunks.append, sample_rate=24000, chunk_ms=40)
    mic.start()
    time.sleep(0.35)
    mic.stop()
    assert chunks, "PipeWireMicReader produced no PCM chunks"
    raw = b"".join(chunks)
    assert not raw.startswith(b".snd"), "pw-record emitted Sun .au header instead of raw PCM!"
    s = np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype=np.int16).astype(np.float32)
    assert float(np.sqrt(np.mean(s * s))) < 8000.0

    # PiperTTSPlayer.speak calls on_done when unavailable/empty
    done: list[bool] = []
    p = PiperTTSPlayer()
    p._piper = None
    p.speak("hello", async_play=False, on_done=lambda: done.append(True))
    assert done == [True]

    # ws_bridge protocol & TTS/stop contracts
    ws_src = (HYPR_UI / "ws_bridge.py").read_text()
    assert '"type": "session.create"' in ws_src
    assert '"session.hello"' not in ws_src
    assert '"capabilities": ["fresh_frame"]' in ws_src
    assert "self._stop_mic()" in ws_src
    assert "on_done=" in ws_src

