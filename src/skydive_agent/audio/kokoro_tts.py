"""Local Kokoro-82M neural TTS synthesizer (CPU ONNX, 0 GPU contention, 24 kHz mono s16le)."""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Iterator

import numpy as np

CURATED_VOICES: list[tuple[str, str]] = [
    ("af_heart", "Heart"),
    ("af_bella", "Bella"),
    ("af_sky", "Sky"),
    ("am_fenrir", "Fenrir"),
    ("am_michael", "Michael"),
    ("bm_george", "George"),
]
DEFAULT_VOICE = "af_heart"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def default_kokoro_paths() -> tuple[Path, Path]:
    base = Path.home() / ".local/share/skydive-agent/models/kokoro"
    return base / "kokoro-v1.0.onnx", base / "voices-v1.0.bin"


def split_sentences(text: str) -> list[str]:
    clean = " ".join((text or "").strip().split())
    if not clean:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
    return parts or [clean]


def _float_to_s16le(samples: np.ndarray, *, sample_rate: int = 24000) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    # Apply tiny 10ms fade-in/out to prevent clicks between sentences.
    fade_n = min(arr.size // 4, int(sample_rate * 0.01))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    return np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


class KokoroSynthesizer:
    """Thread-safe lazy Kokoro-82M ONNX engine streaming 24 kHz PCM sentence-by-sentence."""

    def __init__(self, model_path: Path | None = None, voices_path: Path | None = None) -> None:
        dm, dv = default_kokoro_paths()
        self.model_path = Path(model_path or dm)
        self.voices_path = Path(voices_path or dv)
        self._lock = threading.Lock()
        self._engine = None
        self._available_voices: list[str] = []
        self.last_synth_ms: float | None = None

    @property
    def available(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def _ensure_loaded(self):
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                from .stream_tts import build_tuned_kokoro
                self._engine = build_tuned_kokoro(self.model_path, self.voices_path)
                self._available_voices = list(self._engine.get_voices())
            return self._engine

    def prewarm(self) -> None:
        if not self.available:
            return
        try:
            eng = self._ensure_loaded()
            with self._lock:
                eng.create("Ready.", voice=DEFAULT_VOICE, speed=1.05, lang="en-us")
        except Exception as exc:
            print(f"[TTS] Kokoro prewarm warning: {exc}", flush=True)

    def resolve_voice(self, voice: str | None) -> str:
        req = (voice or DEFAULT_VOICE).strip()
        if not req:
            return DEFAULT_VOICE
        if self._available_voices and req not in self._available_voices:
            return DEFAULT_VOICE
        return req

    def list_curated_voices(self) -> list[dict[str, str]]:
        return [{"id": vid, "label": label} for vid, label in CURATED_VOICES]

    def stream_pcm_24k(self, text: str, *, voice: str = DEFAULT_VOICE, speed: float = 1.05) -> Iterator[bytes]:
        if not self.available:
            return
        sentences = split_sentences(text)
        if not sentences:
            return
        eng = self._ensure_loaded()
        chosen = self.resolve_voice(voice)
        eff_speed = max(0.7, min(1.5, float(speed or 1.05)))
        for sent in sentences:
            t0 = time.perf_counter()
            with self._lock:
                samples, sr = eng.create(sent, voice=chosen, speed=eff_speed, lang="en-us")
            self.last_synth_ms = (time.perf_counter() - t0) * 1000.0
            pcm = _float_to_s16le(samples, sample_rate=int(sr or 24000))
            if pcm:
                yield pcm
