"""Local PipeWire microphone capture and Piper TTS playback with instant barge-in.

Avoids PortAudio quirks on Omarchy/PipeWire by streaming directly from `pw-record`
and playing synthesized speech from `~/.local/bin/piper` into `pw-play`.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

DEFAULT_PIPER_BIN = Path.home() / ".local/bin/piper"
DEFAULT_PIPER_VOICE = Path.home() / ".local/share/piper/voices/en_US-lessac-medium.onnx"


def find_piper_binary() -> str | None:
    if DEFAULT_PIPER_BIN.is_file() and os.access(DEFAULT_PIPER_BIN, os.X_OK):
        return str(DEFAULT_PIPER_BIN)
    return shutil.which("piper")


def find_piper_voice(explicit: str = "") -> Path | None:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p
    if DEFAULT_PIPER_VOICE.is_file():
        return DEFAULT_PIPER_VOICE
    voices_dir = Path.home() / ".local/share/piper/voices"
    if voices_dir.is_dir():
        found = sorted(voices_dir.glob("*.onnx"))
        if found:
            return found[0]
    return None


class PipeWireMicReader:
    """Streams 16 kHz mono PCM16 audio frames from PipeWire (`pw-record`)."""

    def __init__(
        self,
        *,
        on_chunk: Callable[[bytes], None],
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        target: str = "",
    ) -> None:
        self._on_chunk = on_chunk
        self.sample_rate = sample_rate
        self.chunk_bytes = int(sample_rate * 2 * chunk_ms / 1000.0)
        self.target = target
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.running:
            return
        if not shutil.which("pw-record"):
            raise RuntimeError("pw-record not found")
        cmd = [
            "pw-record",
            "--raw",
            "--format", "s16",
            "--rate", str(self.sample_rate),
            "--channels", "1",
            "--latency", "40ms",
        ]
        if self.target:
            cmd.extend(["--target", self.target])
        cmd.append("-")
        self._stop_evt.clear()
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._thread = threading.Thread(target=self._loop, name="skydive-pw-mic", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        buf = bytearray()
        try:
            while not self._stop_evt.is_set():
                data = proc.stdout.read(self.chunk_bytes)
                if not data:
                    break
                buf.extend(data)
                while len(buf) >= self.chunk_bytes and not self._stop_evt.is_set():
                    frame = bytes(buf[: self.chunk_bytes])
                    del buf[: self.chunk_bytes]
                    self._on_chunk(frame)
        finally:
            if not self._stop_evt.is_set():
                self.stop()

    def stop(self) -> None:
        self._stop_evt.set()
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=0.3)


class PiperTTSPlayer:
    """Streams local Piper speech directly into `pw-play` with <20ms stop/barge-in."""

    def __init__(self, *, voice_path: str = "", sample_rate: int = 22050) -> None:
        self._piper = find_piper_binary()
        self._voice = find_piper_voice(voice_path)
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._piper_proc: subprocess.Popen[bytes] | None = None
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._speaking = False
        self._last_stop_ts = 0.0
        self._last_speak_ms = 0.0

    @property
    def available(self) -> bool:
        return bool(self._piper and self._voice and shutil.which("pw-play"))

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._speaking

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
            threading.Thread(target=self._run_speak, args=(cleaned, on_done), name="skydive-piper-tts", daemon=True).start()
        else:
            self._run_speak(cleaned, on_done)

    def _run_speak(self, text: str, on_done: Callable[[], None] | None = None) -> None:
        assert self._piper is not None and self._voice is not None
        t0 = time.perf_counter()
        with self._lock:
            self._speaking = True
            p_piper = subprocess.Popen(
                [self._piper, "--model", str(self._voice), "--output-raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            p_play = subprocess.Popen(
                [
                    "pw-play",
                    "--raw",
                    "--rate", str(self.sample_rate),
                    "--channels", "1",
                    "--format", "s16",
                    "-",
                ],
                stdin=p_piper.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            if p_piper.stdout is not None:
                p_piper.stdout.close()
            self._piper_proc = p_piper
            self._play_proc = p_play
        try:
            if p_piper.stdin is not None:
                p_piper.stdin.write((text + "\n").encode("utf-8"))
                p_piper.stdin.close()
            p_play.wait(timeout=45.0)
        except Exception:
            self.stop()
        finally:
            finished = False
            with self._lock:
                if self._play_proc is p_play:
                    self._piper_proc = None
                    self._play_proc = None
                    self._speaking = False
                    self._last_speak_ms = (time.perf_counter() - t0) * 1000.0
                    finished = True
            if finished and on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass

    def stop(self) -> float:
        """Immediately kill active Piper + pw-play processes. Returns elapsed ms."""
        t0 = time.perf_counter()
        with self._lock:
            procs = (self._play_proc, self._piper_proc)
            self._play_proc = None
            self._piper_proc = None
            self._speaking = False
        for p in procs:
            if p is not None and p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
        for p in procs:
            if p is not None:
                try:
                    p.wait(timeout=0.2)
                except Exception:
                    pass
        elapsed = (time.perf_counter() - t0) * 1000.0
        self._last_stop_ts = time.monotonic()
        return elapsed
