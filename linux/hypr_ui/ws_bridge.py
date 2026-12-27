"""Full-duplex WebSocket bridge (`ws://127.0.0.1:8790/v1/session`) for native Hyprland UI."""
from __future__ import annotations

import asyncio, io, json, struct, sys, threading, time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import websockets
from PIL import Image

_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from overlay_shapes import ink_to_overlay_event  # noqa: E402
from skydive_agent.actions.hypr_capture import HyprCapture, compute_thumb_gray, frame_diff_mad  # noqa: E402
from skydive_agent.audio.desktop_audio import DesktopAudioReader  # noqa: E402
from skydive_agent.audio.pipewire_io import PipeWireMicReader, PiperTTSPlayer  # noqa: E402
from skydive_agent.audio.stream_tts import NeuralTTSPlayer  # noqa: E402
from skydive_agent.types import ScreenFrame  # noqa: E402

MEDIA_HEADER = struct.Struct(">BdI")
SPEED_TIERS = ("balanced", "turbo", "guide")


class SkydiveSessionClient:
    """Thread-safe asyncio WS client driving GTK3 UI callbacks."""

    def __init__(self, *, ws_url: str = "ws://127.0.0.1:8790/v1/session", on_state: Callable[[str, str], None],
                 on_overlay: Callable[[dict[str, Any]], None], on_approval: Callable[[str], None],
                 bridge: Any, safety_mode: str = "smart",
                 on_telemetry: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.ws_url = ws_url
        self._on_state, self._on_overlay, self._on_approval = on_state, on_overlay, on_approval
        self._on_telemetry = on_telemetry
        self._bridge = bridge
        self._bridge.set_mode(safety_mode)
        self._capture = HyprCapture(max_edge=960, jpeg_quality=82)
        self._tts = NeuralTTSPlayer(voice="af_heart", speed=1.05, fallback=PiperTTSPlayer())
        self._tts_enabled = True
        self._mic: PipeWireMicReader | None = None
        self._desktop_audio: DesktopAudioReader | None = None
        self._desktop_audio_on = False  # Off by default at rest
        self._speed_tier = "guide" if safety_mode == "guide" else "balanced"
        self._live_on = False
        self._stop_evt = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._out_q: asyncio.Queue[tuple[str, Any]] | None = None
        self._live_evt: asyncio.Event | None = None
        self._latest_frame: ScreenFrame | None = None
        self._frame_seq = self._aud_seq = self._desk_seq = 0
        self._t0 = time.monotonic()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_thread, name="skydive-ws", daemon=True)
        self._thread.start()

    def _run_thread(self) -> None:
        asyncio.run(self._connect_loop())

    def _post(self, kind: str, payload: Any) -> None:
        loop, q = self._loop, self._out_q
        if loop is None or q is None or self._stop_evt.is_set():
            return
        try:
            loop.call_soon_threadsafe(self._enqueue, q, kind, payload)
        except Exception:
            pass

    @staticmethod
    def _enqueue(q: asyncio.Queue[tuple[str, Any]], kind: str, payload: Any) -> None:
        if kind == "bytes" and q.qsize() > 36:
            return
        q.put_nowait((kind, payload))

    def _emit_telemetry(self, *, latency_ms: float | None = None, active_tier: str | None = None) -> None:
        if self._on_telemetry is None: return
        data: dict[str, Any] = {"tier": self._speed_tier}
        if latency_ms is not None: data["latencyMs"] = round(float(latency_ms), 1)
        if active_tier: data["activeTier"] = active_tier
        self._on_telemetry(data)

    def set_voice(self, voice_id: str) -> None:
        self._tts.set_voice(voice_id)
        if self._tts_enabled and self._tts.available: self._tts.speak("Hey, how does this sound?", async_play=True)

    def set_tts_enabled(self, enabled: bool) -> None:
        self._tts_enabled = bool(enabled)
        if not self._tts_enabled:
            self._tts.stop(); self._post("json", {"type": "tts.state", "data": {"speaking": False}})

    def set_mode(self, mode: str) -> None:
        self._bridge.set_mode(mode)
        self._speed_tier = "guide" if mode == "guide" else ("balanced" if self._speed_tier == "guide" else self._speed_tier)
        self._emit_telemetry(); self._on_state("GUIDE" if mode == "guide" else "READY", f"Mode: {mode}")

    def set_speed_tier(self, tier: str) -> None:
        clean = (tier or "balanced").strip().lower()
        if clean not in SPEED_TIERS: return
        self._speed_tier = clean
        if clean == "guide": self._bridge.set_mode("guide")
        elif self._bridge.mode == "guide": self._bridge.set_mode("smart")
        self._post("json", {"type": "session.config", "data": {"speed_tier": clean}})
        self._emit_telemetry(); self._on_state("GUIDE" if clean == "guide" else "READY", f"Tier: {clean}")

    def toggle_desktop_audio(self, enabled: bool) -> None:
        self._desktop_audio_on = bool(enabled)
        if not self._desktop_audio_on:
            self._stop_desktop_audio(); self._post("json", {"type": "desktop_audio.state", "data": {"enabled": False}})
            self._on_state("READY", "Desktop audio off."); return
        if self._desktop_audio is None:
            self._desktop_audio = DesktopAudioReader(on_chunk=self._on_desktop_audio_chunk, sample_rate=24000, chunk_ms=40)
        try:
            src = self._desktop_audio.start()
            self._post("json", {"type": "desktop_audio.state", "data": {"enabled": True, "source": src}})
            self._on_state("READY", f"Desktop audio on ({src})")
        except Exception as exc:
            self._desktop_audio_on = False; self._on_state("READY", f"Desktop audio error: {exc}")

    def _stop_desktop_audio(self) -> None:
        if self._desktop_audio is not None: self._desktop_audio.stop()

    def _on_desktop_audio_chunk(self, pcm: bytes, _t_mono: float) -> None:
        if not self._desktop_audio_on or self._stop_evt.is_set(): return
        self._desk_seq += 1
        self._post("bytes", MEDIA_HEADER.pack(3, time.monotonic() - self._t0, self._desk_seq) + pcm)

    def submit_task(self, text: str) -> None:
        clean = (text or "").strip()
        if not clean: return
        self._tts.stop()
        fast_note = self._bridge.try_atspi_fastpath(clean)
        if fast_note is not None:
            self._emit_telemetry(latency_ms=getattr(self._bridge, "last_latency_ms", None), active_tier=getattr(self._bridge, "last_tier", "atspi"))
            self._on_state("READY", fast_note); return
        self._on_state("THINKING", clean)
        self._post("json", {"type": "input.text.append", "data": {"text": clean, "speed_tier": self._speed_tier}})

    def stop(self) -> None:
        was_live, self._live_on, self._desktop_audio_on = self._live_on, False, False
        self._stop_mic(); self._stop_desktop_audio(); self._tts.stop(); self._bridge.stop()
        if was_live: self._post("json", {"type": "live.stop", "data": {}})
        self._post("json", {"type": "tts.state", "data": {"speaking": False}})
        self._post("json", {"type": "computer.input.nack", "data": {"scope": "user"}})
        self._on_state("READY", "Stopped.")

    def resolve_approval(self, approved: bool) -> None: self._bridge.resolve_approval(approved)

    def toggle_mic(self, enabled: bool) -> None:
        self._live_on = bool(enabled)
        if self._loop and self._live_evt: self._loop.call_soon_threadsafe(self._live_evt.set)
        if enabled:
            self._start_mic(); self._post("json", {"type": "live.start", "data": {}})
            self._on_state("LISTENING", "Local mic active (Silero VAD + SenseVoice)")
        else:
            self._stop_mic(); self._post("json", {"type": "live.stop", "data": {}})
            self._on_state("READY", "Mic muted.")

    def _start_mic(self) -> None:
        if self._mic is None: self._mic = PipeWireMicReader(on_chunk=self._on_mic_chunk, sample_rate=24000, chunk_ms=40)
        try: self._mic.start()
        except Exception as exc: self._on_state("READY", f"Mic error: {exc}")

    def _stop_mic(self) -> None:
        if self._mic is not None: self._mic.stop()

    def _on_mic_chunk(self, pcm: bytes) -> None:
        if not self._live_on or self._stop_evt.is_set():
            return
        if self._tts.speaking and len(pcm) >= 64:
            samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype=np.int16).astype(np.float32)
            if float(np.sqrt(np.mean(samples * samples))) > 2600.0:
                self._tts.stop()
                self._post("json", {"type": "tts.state", "data": {"speaking": False}})
        self._aud_seq += 1
        self._post("bytes", MEDIA_HEADER.pack(2, time.monotonic() - self._t0, self._aud_seq) + pcm)

    async def _send_frame(self, ws: Any, frame: ScreenFrame, msg_type: str, **extra: Any) -> None:
        self._frame_seq += 1
        self._latest_frame = frame
        b = frame.display_bounds or (0, 0, 3440, 1440)
        await ws.send(MEDIA_HEADER.pack(1, time.monotonic() - self._t0, self._frame_seq) + frame.jpeg_bytes)
        await ws.send(json.dumps({
            "type": msg_type,
            "data": {"seq": self._frame_seq, "display": 1, "display_bounds": list(b), "width": frame.width, "height": frame.height, **extra},
        }))

    async def _connect_loop(self) -> None:
        self._loop, self._live_evt = asyncio.get_running_loop(), asyncio.Event()
        while not self._stop_evt.is_set():
            try:
                async with websockets.connect(self.ws_url, max_size=16 * 1024 * 1024, ping_interval=20) as ws:
                    self._out_q = asyncio.Queue()
                    self._on_state("GUIDE" if self._bridge.mode == "guide" else "READY", "Connected (full-duplex)")
                    f0 = await asyncio.to_thread(self._capture.capture, force=True)
                    b = (f0.display_bounds if f0 else None) or (0, 0, 3440, 1440)
                    await ws.send(json.dumps({
                        "type": "session.create", "id": "hypr_ui", "ts": 0.0,
                        "data": {"platform": "linux", "mode": "drive", "modes": ["drive", "dry-run"],
                                 "capabilities": ["fresh_frame"], "live": self._live_on, "speed_tier": self._speed_tier,
                                 "displays": [{"id": 1, "width_pt": b[2], "height_pt": b[3], "scale": 1.0, "origin": [b[0], b[1]]}]},
                    }))
                    await ws.send(json.dumps({"type": "live.start" if self._live_on else "live.stop", "data": {}}))
                    if f0 is not None: await self._send_frame(ws, f0, "media.frame.meta", change_ratio=0.0)
                    tasks = [asyncio.create_task(self._sender(ws)), asyncio.create_task(self._screen_watcher(ws))]
                    try:
                        async for raw in ws:
                            if isinstance(raw, str): await self._handle_event(ws, json.loads(raw))
                    finally:
                        for t in tasks: t.cancel()
            except Exception as exc:
                if self._stop_evt.is_set(): return
                self._on_state("OFFLINE", f"Backend reconnecting… ({str(exc)[:48]})")
                await asyncio.sleep(1.5)

    async def _sender(self, ws: Any) -> None:
        assert self._out_q is not None
        while not self._stop_evt.is_set():
            kind, payload = await self._out_q.get()
            if kind == "json":
                if isinstance(payload, dict) and payload.get("type") == "input.text.append":
                    fresh = await asyncio.to_thread(self._capture.capture, force=True)
                    if fresh is not None: await self._send_frame(ws, fresh, "media.frame.meta", change_ratio=0.0)
                await ws.send(json.dumps(payload))
            elif kind == "bytes":
                await ws.send(payload)

    async def _screen_watcher(self, ws: Any) -> None:
        prev_thumb: np.ndarray | None = None
        last_emit = 0.0
        while not self._stop_evt.is_set():
            if not self._live_on:
                assert self._live_evt is not None
                self._live_evt.clear()
                try: await asyncio.wait_for(self._live_evt.wait(), timeout=0.6)
                except TimeoutError: pass
                continue
            await asyncio.sleep(0.28)
            frame = await asyncio.to_thread(self._capture.capture, force=True)
            if frame is None: continue
            with Image.open(io.BytesIO(frame.jpeg_bytes)) as im: thumb = compute_thumb_gray(im)
            now, mad = time.monotonic(), frame_diff_mad(prev_thumb, thumb)
            if prev_thumb is not None and mad < 1.2 and (now - last_emit) < 2.0: continue
            prev_thumb, last_emit = thumb, now
            await self._send_frame(ws, frame, "media.frame.meta", change_ratio=round(mad / 255.0, 4))

    async def _handle_event(self, ws: Any, msg: dict[str, Any]) -> None:
        etype, d = msg.get("type", ""), msg.get("data") or {}
        if etype == "live.transcript":
            txt = str(d.get("text") or "").strip()
            if txt: self._on_state("LISTENING", f"Heard: {txt}")
        elif etype == "say":
            txt = str(d.get("text") or "").strip()
            if txt: self._on_overlay({"kind": "caption", "text": txt}); self._on_state("READY", txt)
        elif etype == "ink.draw": self._emit_ink(d)
        elif etype == "cursor.move":
            if isinstance(d.get("nx"), (int, float)) and isinstance(d.get("ny"), (int, float)):
                self._on_overlay({"kind": "cursor", "x": float(d["nx"]), "y": float(d["ny"])})
        elif etype == "tts.speak":
            txt = str(d.get("text") or "").strip()
            if txt and self._tts_enabled and self._tts.available:
                self._post("json", {"type": "tts.state", "data": {"speaking": True}})
                self._tts.speak(txt, async_play=True, on_done=lambda: self._post("json", {"type": "tts.state", "data": {"speaking": False}}))
        elif etype == "tts.stop":
            self._tts.stop(); self._post("json", {"type": "tts.state", "data": {"speaking": False}})
        elif etype == "computer.label.updated":
            lbl = str(d.get("detail") or d.get("label") or "").strip()
            if lbl: self._on_state(lbl, "")
        elif etype == "media.frame.request":
            req_id, fresh = d.get("request_id", ""), await asyncio.to_thread(self._capture.capture, force=True)
            if fresh is not None: await self._send_frame(ws, fresh, "media.frame.result", request_id=req_id, ok=True)
            else: await ws.send(json.dumps({"type": "media.frame.result", "data": {"request_id": req_id, "ok": False}}))
        elif etype == "computer.commands":
            results = await self._bridge.execute_batch(d.get("cmds") or [], self._latest_frame)
            if results: self._emit_telemetry(latency_ms=results[-1].get("exec_ms"), active_tier=str(d.get("tier") or self._speed_tier))
            await ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))

    def _emit_ink(self, d: dict[str, Any]) -> None:
        ev = ink_to_overlay_event(d)
        if ev is not None: self._on_overlay(ev)

    def close(self) -> None:
        self._stop_evt.set(); self._desktop_audio_on = False; self._stop_mic(); self._stop_desktop_audio(); self._tts.stop(); self._bridge.close()
