"""Real-time CPU non-speech audio perception: pitch, chroma, onset/BPM, and CED-Tiny tagging."""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CED_DIR = Path.home() / ".local/share/skydive-agent/models/sherpa-onnx-ced-tiny-audio-tagging-2024-04-19"
_EPS = 1e-9


def hz_to_midi(f0_hz: float) -> float:
    return 0.0 if f0_hz <= 0.0 else 69.0 + 12.0 * math.log2(f0_hz / 440.0)


@dataclass(frozen=True)
class PitchFrame:
    f0_hz: float
    midi: float
    confidence: float
    backend: str


@dataclass(frozen=True)
class AudioTag:
    name: str
    index: int
    prob: float


@dataclass(frozen=True)
class NonSpeechSnapshot:
    t_mono: float
    f0_hz: float
    midi: float
    pitch_confidence: float
    pitch_backend: str
    chroma: tuple[float, ...]
    onset: bool
    spectral_flux: float
    bpm: float
    beat_phase: float
    tags: tuple[AudioTag, ...] = ()
    analysis_ms: float = 0.0


def _yin_pitch(samples: np.ndarray, sample_rate: int, *, fmin: float = 65.0, fmax: float = 1000.0, threshold: float = 0.15) -> PitchFrame:
    x = np.asarray(samples, dtype=np.float32)
    n = x.size
    if n < 64 or float(np.mean(x * x)) < 1e-6:
        return PitchFrame(0.0, 0.0, 0.0, "yin")
    x = x - float(np.mean(x))
    tau_min = max(2, int(sample_rate / max(fmax, 20.0)))
    tau_max = min(n // 2, int(sample_rate / max(fmin, 20.0)))
    if tau_max <= tau_min + 2:
        return PitchFrame(0.0, 0.0, 0.0, "yin")
    fft_n = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=fft_n)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_n)[: tau_max + 1]
    e0 = float(ac[0])
    if e0 <= _EPS:
        return PitchFrame(0.0, 0.0, 0.0, "yin")
    d = np.maximum(0.0, 2.0 * (e0 - ac[1 : tau_max + 1]))
    cs = np.cumsum(d)
    taus = np.arange(1, tau_max + 1, dtype=np.float32)
    cmndf = np.ones_like(d)
    valid = cs > _EPS
    cmndf[valid] = d[valid] * taus[valid] / cs[valid]
    search = cmndf[tau_min - 1 : tau_max]
    below = np.flatnonzero(search < threshold)
    idx = (int(below[0]) if below.size > 0 else int(np.argmin(search))) + tau_min - 1
    if below.size > 0:
        while idx + 1 < tau_max and cmndf[idx + 1] < cmndf[idx]:
            idx += 1
    conf = max(0.0, min(1.0, 1.0 - float(cmndf[idx])))
    if conf < 0.35:
        return PitchFrame(0.0, 0.0, conf, "yin")
    tau = float(idx + 1)
    if 0 < idx < cmndf.size - 1:
        y0, y1, y2 = float(cmndf[idx - 1]), float(cmndf[idx]), float(cmndf[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > _EPS:
            tau += 0.5 * (y0 - y2) / denom
    f0 = float(sample_rate) / max(1.0, tau)
    return PitchFrame(f0, hz_to_midi(f0), conf, "yin") if fmin <= f0 <= fmax else PitchFrame(0.0, 0.0, 0.0, "yin")


def compute_chroma(samples: np.ndarray, sample_rate: int, *, n_fft: int = 2048) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    chroma = np.zeros(12, dtype=np.float32)
    if x.size < 32:
        return chroma
    win_n = min(x.size, n_fft)
    size = max(n_fft, win_n)
    mag = np.abs(np.fft.rfft(x[-win_n:] * np.hanning(win_n).astype(np.float32), n=size))
    freqs = np.fft.rfftfreq(size, d=1.0 / float(sample_rate))
    mask = (freqs >= 65.0) & (freqs <= 2000.0)
    if np.any(mask):
        bins = np.rint(69.0 + 12.0 * np.log2(freqs[mask] / 440.0)).astype(np.int32) % 12
        np.add.at(chroma, bins, mag[mask] ** 2)
        norm = float(np.linalg.norm(chroma))
        if norm > _EPS:
            chroma /= norm
    return chroma


def match_chroma_transposed(query_chroma: np.ndarray, ref_chroma: np.ndarray) -> tuple[float, int]:
    q = np.asarray(query_chroma, dtype=np.float32).reshape(12)
    r = np.asarray(ref_chroma, dtype=np.float32).reshape(12)
    qn, rn = float(np.linalg.norm(q)), float(np.linalg.norm(r))
    if qn <= _EPS or rn <= _EPS:
        return 0.0, 0
    q_u, r_u = q / qn, r / rn
    best_sim, best_shift = -1.0, 0
    for shift in range(-6, 6):
        sim = float(np.dot(np.roll(q_u, shift), r_u))
        if sim > best_sim:
            best_sim, best_shift = sim, shift
    return max(0.0, min(1.0, best_sim)), best_shift


def match_melody_contour(query_midi: np.ndarray | list[float], ref_midi: np.ndarray | list[float], *, shift_range: tuple[int, int] = (-12, 12)) -> tuple[float, int]:
    q = np.asarray(query_midi, dtype=np.float32)
    r = np.asarray(ref_midi, dtype=np.float32)
    n = min(q.size, r.size)
    if n < 2:
        return 0.0, 0
    q, r = q[:n], r[:n]
    dq, dr = np.diff(q), np.diff(r)
    dq_n, dr_n = float(np.linalg.norm(dq)), float(np.linalg.norm(dr))
    interval_sim = (1.0 if (dq_n <= _EPS and dr_n <= _EPS) else 0.0) if (dq_n <= _EPS or dr_n <= _EPS) else max(0.0, float(np.dot(dq, dr) / (dq_n * dr_n)))
    best_err, best_shift = float("inf"), 0
    for s in range(shift_range[0], shift_range[1] + 1):
        err = float(np.mean(np.abs((q + s) - r)))
        if err < best_err:
            best_err, best_shift = err, s
    return 0.5 * interval_sim + 0.5 * max(0.0, 1.0 - best_err / 6.0), best_shift


class CEDAudioTagger:
    """Lazy wrapper around `sherpa_onnx.AudioTagging` using `CED-Tiny` (527 AudioSet classes)."""

    def __init__(self, model_dir: Path | str | None = None, *, top_k: int = 5, num_threads: int = 2) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_CED_DIR
        self.top_k, self.num_threads = max(1, int(top_k)), max(1, int(num_threads))
        self._tagger: Any = None
        self._load_attempted = False
        self._lock = threading.Lock()

    def _model_paths(self) -> tuple[Path, Path] | None:
        labels = self.model_dir / "class_labels_indices.csv"
        if not self.model_dir.is_dir() or not labels.is_file():
            return None
        for fname in ("model.int8.onnx", "model.onnx"):
            cand = self.model_dir / fname
            if cand.is_file() and cand.stat().st_size > 0:
                return cand, labels
        return None

    @property
    def available(self) -> bool:
        return self._model_paths() is not None

    def _ensure_loaded(self) -> Any:
        if self._tagger is not None or self._load_attempted:
            return self._tagger
        with self._lock:
            if self._tagger is not None or self._load_attempted:
                return self._tagger
            self._load_attempted = True
            paths = self._model_paths()
            if paths is None:
                return None
            try:
                import sherpa_onnx
                cfg = sherpa_onnx.AudioTaggingConfig(
                    model=sherpa_onnx.AudioTaggingModelConfig(ced=str(paths[0]), num_threads=self.num_threads, debug=False, provider="cpu"),
                    labels=str(paths[1]),
                    top_k=self.top_k,
                )
                self._tagger = sherpa_onnx.AudioTagging(cfg)
            except Exception:
                self._tagger = None
            return self._tagger

    def tag(self, samples: np.ndarray, sample_rate: int = 16000) -> list[AudioTag]:
        tagger = self._ensure_loaded()
        x = np.asarray(samples, dtype=np.float32).ravel()
        if tagger is None or x.size < 160:
            return []
        with self._lock:
            stream = tagger.create_stream()
            stream.accept_waveform(sample_rate=int(sample_rate), waveform=x)
            events = tagger.compute(stream)
        return [AudioTag(str(ev.name), int(ev.index), float(ev.prob)) for ev in (events or [])]


@dataclass
class NonSpeechAnalyzer:
    """Low-latency CPU analyzer combining SwiftF0/YIN pitch, chroma, onset/BPM, and CED-Tiny."""

    sample_rate: int = 16000
    window_samples: int = 1024
    pitch_window_samples: int = 4096
    use_swift_f0: bool = True
    tagger: CEDAudioTagger | None = None
    _buf: np.ndarray = field(init=False, repr=False)
    _pitch_buf: np.ndarray = field(init=False, repr=False)
    _prev_mag: np.ndarray | None = field(default=None, init=False, repr=False)
    _flux_hist: deque[float] = field(default_factory=lambda: deque(maxlen=40), init=False, repr=False)
    _onset_times: deque[float] = field(default_factory=lambda: deque(maxlen=24), init=False, repr=False)
    _last_onset_t: float = field(default=-10.0, init=False, repr=False)
    _bpm: float = field(default=0.0, init=False, repr=False)
    _swift: Any = field(default=None, init=False, repr=False)
    _swift_tried: bool = field(default=False, init=False, repr=False)
    _last_tags: tuple[AudioTag, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        self._buf = np.zeros(max(256, self.window_samples), dtype=np.float32)
        self._pitch_buf = np.zeros(max(self.window_samples, self.pitch_window_samples), dtype=np.float32)

    def _get_swift(self) -> Any:
        if not self.use_swift_f0 or self._swift_tried:
            return self._swift
        self._swift_tried = True
        try:
            from swift_f0 import SwiftF0
            self._swift = SwiftF0(threads=1, spin=False)
        except Exception:
            self._swift = None
        return self._swift

    def _estimate_pitch(self, buf: np.ndarray) -> PitchFrame:
        sf = self._get_swift()
        if sf is not None and buf.size >= 2048:
            try:
                res = sf.detect(buf, self.sample_rate)
                if res.pitch_hz.size > 0:
                    confs = np.asarray(res.confidence, dtype=np.float32)
                    idx = int(np.argmax(confs))
                    conf = float(confs[idx])
                    hz = float(res.pitch_hz[idx]) if conf >= 0.45 else 0.0
                    return PitchFrame(hz, hz_to_midi(hz), conf, "swift-f0")
            except Exception:
                pass
        return _yin_pitch(buf[-self.window_samples :], self.sample_rate)

    def _update_onset_bpm(self, frame: np.ndarray, t_mono: float) -> tuple[bool, float, float, float]:
        mag = np.abs(np.fft.rfft(frame * np.hanning(frame.size).astype(np.float32)))
        if self._prev_mag is None or self._prev_mag.shape != mag.shape:
            self._prev_mag = mag
            return False, 0.0, self._bpm, 0.0
        diff = mag - self._prev_mag
        flux = float(np.sum(diff[diff > 0.0]))
        self._prev_mag = mag
        self._flux_hist.append(flux)
        hist = np.asarray(self._flux_hist, dtype=np.float32)
        is_onset = flux > (float(np.mean(hist) + 1.8 * np.std(hist)) + 0.5) and (t_mono - self._last_onset_t) >= 0.18
        if is_onset:
            self._last_onset_t = t_mono
            self._onset_times.append(t_mono)
            if len(self._onset_times) >= 3:
                iois = np.diff(np.asarray(self._onset_times, dtype=np.float64))
                valid = iois[(iois >= 0.15) & (iois <= 1.5)]
                if valid.size > 0:
                    bpms = 60.0 / valid
                    while np.any(bpms < 60.0):
                        bpms = np.where(bpms < 60.0, bpms * 2.0, bpms)
                    while np.any(bpms > 200.0):
                        bpms = np.where(bpms > 200.0, bpms * 0.5, bpms)
                    med = float(np.median(bpms))
                    self._bpm = med if self._bpm <= 0.0 else (0.7 * self._bpm + 0.3 * med)
        phase = (((t_mono - self._last_onset_t) % (60.0 / self._bpm)) / (60.0 / self._bpm)) if (self._bpm > 0.0 and self._last_onset_t >= 0.0) else 0.0
        return is_onset, flux, self._bpm, phase

    def analyze_hop(self, pcm_or_float: bytes | np.ndarray, t_mono: float | None = None, *, run_tagger: bool = False) -> NonSpeechSnapshot:
        t0 = time.perf_counter()
        stamp = time.monotonic() if t_mono is None else t_mono
        hop = (np.frombuffer(pcm_or_float, dtype="<i2").astype(np.float32) / 32768.0) if isinstance(pcm_or_float, (bytes, bytearray, memoryview)) else np.asarray(pcm_or_float, dtype=np.float32).ravel()
        if hop.size > 0:
            self._buf = hop[-self._buf.size :].copy() if hop.size >= self._buf.size else np.concatenate((self._buf[hop.size :], hop))
            self._pitch_buf = hop[-self._pitch_buf.size :].copy() if hop.size >= self._pitch_buf.size else np.concatenate((self._pitch_buf[hop.size :], hop))
        pitch = self._estimate_pitch(self._pitch_buf)
        chroma = compute_chroma(self._buf, self.sample_rate, n_fft=min(2048, self._buf.size * 2))
        onset, flux, bpm, phase = self._update_onset_bpm(self._buf, stamp)
        if run_tagger and self.tagger is not None:
            self._last_tags = tuple(self.tagger.tag(self._buf, self.sample_rate))
        return NonSpeechSnapshot(stamp, pitch.f0_hz, pitch.midi, pitch.confidence, pitch.backend, tuple(float(v) for v in chroma), onset, flux, round(bpm, 2), round(phase, 4), self._last_tags, round((time.perf_counter() - t0) * 1000.0, 3))
