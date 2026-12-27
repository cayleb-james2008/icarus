"""Streaming neural TTS client (`POST /v1/tts/stream` -> `pw-play --raw`) with Piper fallback."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from typing import Callable

from .pipewire_io import PiperTTSPlayer


class NeuralTTSPlayer:
    """Streams Kokoro-82M 24 kHz PCM from the local backend into `pw-play` with <15 ms stop."""

    def __init__(
        self,
        *,
        stream_url: str = "http://127.0.0.1:8790/v1/tts/stream",
        voice_url: str = "http://127.0.0.1:8790/v1/tts/voice",
        voice: str = "af_heart",
        speed: float = 1.05,
        sample_rate: int = 24000,
        fallback: PiperTTSPlayer | None = None,
    ) -> None:
        self.stream_url = stream_url
        self.voice_url = voice_url
        self.voice = voice
        self.speed = speed
        self.sample_rate = sample_rate
        self._fallback = fallback or PiperTTSPlayer()
        self._lock = threading.Lock()
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._stop_evt = threading.Event()
        self._speaking = False
        self._last_stop_ts = 0.0

    @property
    def available(self) -> bool:
        return bool(shutil.which("pw-play"))

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._speaking or self._fallback.speaking

    def set_voice(self, voice_id: str) -> None:
        clean = (voice_id or "").strip()
        if not clean:
            return
        self.voice = clean
        try:
            req = urllib.request.Request(
                self.voice_url,
                data=json.dumps({"voice": clean}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5):
                pass
        except Exception:
            pass

    def speak(self, text: str, *, async_play: bool = True, on_done: Callable[[], None] | None = None) -> None:
        cleaned = (text or "").strip()
        if not cleaned or not self.available:
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass
            return
        self.stop()
        if async_play:
            threading.Thread(target=self._run_stream, args=(cleaned, on_done), name="skydive-kokoro-play", daemon=True).start()
        else:
            self._run_stream(cleaned, on_done)

    def _run_stream(self, text: str, on_done: Callable[[], None] | None) -> None:
        self._stop_evt.clear()
        with self._lock:
            self._speaking = True
        p_play: subprocess.Popen[bytes] | None = None
        used_fallback = False
        try:
            req = urllib.request.Request(
                self.stream_url,
                data=json.dumps({"text": text, "voice": self.voice, "speed": self.speed}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                p_play = subprocess.Popen(
                    ["pw-play", "--raw", "--rate", str(self.sample_rate), "--channels", "1", "--format", "s16", "-"],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                )
                with self._lock:
                    if self._stop_evt.is_set():
                        os.killpg(p_play.pid, signal.SIGKILL)
                        return
                    self._play_proc = p_play
                while not self._stop_evt.is_set():
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    if p_play.stdin is not None:
                        p_play.stdin.write(chunk)
                        p_play.stdin.flush()
                if p_play.stdin is not None:
                    p_play.stdin.close()
                if not self._stop_evt.is_set():
                    p_play.wait(timeout=45.0)
        except Exception:
            if not self._stop_evt.is_set() and self._fallback.available:
                used_fallback = True
                self._fallback.speak(text, async_play=False, on_done=on_done)
        finally:
            if p_play is not None and p_play.poll() is None and self._stop_evt.is_set():
                try:
                    os.killpg(p_play.pid, signal.SIGKILL)
                except Exception:
                    pass
            with self._lock:
                if p_play is None or self._play_proc is p_play:
                    self._play_proc = None
                    self._speaking = False
            if not used_fallback and on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass

    def stop(self) -> float:
        t0 = time.perf_counter()
        self._stop_evt.set()
        self._fallback.stop()
        with self._lock:
            p = self._play_proc
            self._play_proc = None
            self._speaking = False
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                p.wait(timeout=0.2)
            except Exception:
                pass
        self._last_stop_ts = time.monotonic()
        return (time.perf_counter() - t0) * 1000.0
