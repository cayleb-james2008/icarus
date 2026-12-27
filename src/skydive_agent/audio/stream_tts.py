"""Streaming neural TTS client (local tuned Kokoro-82M fast path + HTTP stream + Piper fallback)."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .pipewire_io import PiperTTSPlayer

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_FIRST_CLAUSE_RE = re.compile(r"^(.{3,72}?(?:[,;:\u2014]|\s+(?:and|but|so|because|then|which|while|or)\b))\s+(.+)$", re.IGNORECASE)
DEFAULT_KOKORO_DIR = Path.home() / ".local/share/skydive-agent/models/kokoro"


def split_first_clause(text: str, *, max_first_chars: int = 72) -> list[str]:
    """Split text so the very first spoken clause is short for low TTFA (<220 ms warm)."""
    clean = " ".join((text or "").strip().split())
    if not clean:
        return []
    sentences = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
    if not sentences:
        return [clean]
    first, rest = sentences[0], sentences[1:]
    if len(first) > 24:
        m = _FIRST_CLAUSE_RE.match(first)
        if m and len(m.group(1).strip()) <= max_first_chars:
            return [m.group(1).strip(), m.group(2).strip(), *rest]
    return [first, *rest]


def _float_to_s16le(samples: np.ndarray, *, sample_rate: int = 24000) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    fade_n = min(arr.size // 4, int(sample_rate * 0.008))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    return np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


def build_tuned_kokoro(model_path: Path | None = None, voices_path: Path | None = None, *, num_threads: int | None = None):
    """Load Kokoro-82M with tuned ORT `SessionOptions` (optimal 8 intra-op threads on multi-core CPU)."""
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    m_path = Path(model_path or (DEFAULT_KOKORO_DIR / "kokoro-v1.0.onnx"))
    v_path = Path(voices_path or (DEFAULT_KOKORO_DIR / "voices-v1.0.bin"))
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads) if num_threads is not None else max(2, min(8, os.cpu_count() or 4))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(m_path), sess_options=opts, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(sess, str(v_path))


class FastKokoroEngine:
    """Thread-safe tuned Kokoro-82M engine with prewarm and aggressive first-clause streaming."""

    def __init__(self, *, model_path: Path | None = None, voices_path: Path | None = None, num_threads: int | None = None) -> None:
        self.model_path = Path(model_path or (DEFAULT_KOKORO_DIR / "kokoro-v1.0.onnx"))
        self.voices_path = Path(voices_path or (DEFAULT_KOKORO_DIR / "voices-v1.0.bin"))
        self.num_threads = num_threads
        self._lock = threading.Lock()
        self._engine = None
        self.last_ttfa_ms: float | None = None

    @property
    def available(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def _ensure_loaded(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    self._engine = build_tuned_kokoro(self.model_path, self.voices_path, num_threads=self.num_threads)
        return self._engine

    def prewarm(self, *, voice: str = "af_heart", speed: float = 1.05) -> float:
        if not self.available:
            return 0.0
        t0 = time.perf_counter()
        eng = self._ensure_loaded()
        with self._lock:
            eng.create("Ready.", voice=voice, speed=speed, lang="en-us")
        return (time.perf_counter() - t0) * 1000.0

    def stream_pcm(self, text: str, *, voice: str = "af_heart", speed: float = 1.05) -> Iterator[bytes]:
        clauses = split_first_clause(text)
        if not clauses or not self.available:
            return
        eng = self._ensure_loaded()
        eff_speed = max(0.7, min(1.5, float(speed or 1.05)))
        t_start, first = time.perf_counter(), True
        for clause in clauses:
            with self._lock:
                samples, sr = eng.create(clause, voice=voice, speed=eff_speed, lang="en-us")
            pcm = _float_to_s16le(samples, sample_rate=int(sr or 24000))
            if pcm:
                if first:
                    self.last_ttfa_ms, first = (time.perf_counter() - t_start) * 1000.0, False
                yield pcm


class NeuralTTSPlayer:
    """Streams Kokoro-82M 24 kHz PCM into `pw-play` with <15 ms stop/barge-in."""

    def __init__(
        self, *, stream_url: str = "http://127.0.0.1:8790/v1/tts/stream",
        voice_url: str = "http://127.0.0.1:8790/v1/tts/voice", voice: str = "af_heart",
        speed: float = 1.05, sample_rate: int = 24000, fallback: PiperTTSPlayer | None = None,
        local_engine: FastKokoroEngine | None = None,
    ) -> None:
        self.stream_url, self.voice_url, self.voice = stream_url, voice_url, voice
        self.speed, self.sample_rate = speed, sample_rate
        self._fallback = fallback or PiperTTSPlayer()
        self._local_engine = local_engine
        self._lock = threading.Lock()
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._stop_evt = threading.Event()
        self._speaking = False
        self._last_stop_ts = 0.0
        self.last_ttfa_ms: float | None = None

    @property
    def available(self) -> bool:
        return bool(shutil.which("pw-play"))

    @property
    def speaking(self) -> bool:
        with self._lock:
            return self._speaking or self._fallback.speaking

    def set_voice(self, voice_id: str) -> None:
        if not (clean := (voice_id or "").strip()):
            return
        self.voice = clean
        try:
            req = urllib.request.Request(self.voice_url, data=json.dumps({"voice": clean}).encode(), headers={"Content-Type": "application/json"}, method="POST")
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

    def _spawn_player(self) -> subprocess.Popen[bytes] | None:
        p = subprocess.Popen(
            ["pw-play", "--raw", "--rate", str(self.sample_rate), "--channels", "1", "--format", "s16", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        with self._lock:
            if self._stop_evt.is_set():
                os.killpg(p.pid, signal.SIGKILL)
                return None
            self._play_proc = p
        return p

    def _pipe_chunks(self, p_play: subprocess.Popen[bytes], chunks: Iterator[bytes], t0: float) -> None:
        for chunk in chunks:
            if self._stop_evt.is_set() or not chunk:
                break
            if self.last_ttfa_ms is None:
                self.last_ttfa_ms = (time.perf_counter() - t0) * 1000.0
            if p_play.stdin is not None:
                p_play.stdin.write(chunk)
                p_play.stdin.flush()

    def _run_stream(self, text: str, on_done: Callable[[], None] | None) -> None:
        self._stop_evt.clear()
        with self._lock:
            self._speaking = True
        p_play: subprocess.Popen[bytes] | None = None
        used_fallback, t0 = False, time.perf_counter()
        try:
            if self._local_engine is not None and self._local_engine.available:
                p_play = self._spawn_player()
                if p_play is not None:
                    self._pipe_chunks(p_play, self._local_engine.stream_pcm(text, voice=self.voice, speed=self.speed), t0)
            else:
                req = urllib.request.Request(self.stream_url, data=json.dumps({"text": text, "voice": self.voice, "speed": self.speed}).encode(), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}")
                    p_play = self._spawn_player()
                    if p_play is not None:
                        self._pipe_chunks(p_play, iter(lambda: resp.read(4096), b""), t0)
            if p_play is not None and p_play.stdin is not None:
                p_play.stdin.close()
            if p_play is not None and not self._stop_evt.is_set():
                p_play.wait(timeout=45.0)
        except Exception:
            if not self._stop_evt.is_set() and self._fallback.available:
                used_fallback = True
                self._fallback.speak(text, async_play=False, on_done=on_done)
        finally:
            if p_play is not None and p_play.poll() is None and self._stop_evt.is_set():
                try:
                    os.killpg(p_play.pid, signal.SIGKILL)
                except OSError:
                    pass
            with self._lock:
                if p_play is None or self._play_proc is p_play:
                    self._play_proc, self._speaking = None, False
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
            p, self._play_proc, self._speaking = self._play_proc, None, False
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=0.05)
            except Exception:
                pass
        self._last_stop_ts = time.monotonic()
        return (time.perf_counter() - t0) * 1000.0
