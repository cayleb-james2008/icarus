"""Shared monotonic AV clock for aligning mic, desktop audio, video frames, and TTS playback."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def now_mono() -> float:
    """Return the shared monotonic timestamp in seconds."""
    return time.monotonic()


def bytes_to_duration_s(byte_count: int, sample_rate: int, *, channels: int = 1, sample_width: int = 2) -> float:
    return max(0.0, float(byte_count) / float(max(1, sample_rate * channels * sample_width)))


@dataclass(frozen=True)
class AudioSpan:
    """Half-open monotonic interval `[t_onset_mono, t_end_mono]` tagged with its source."""

    t_onset_mono: float
    t_end_mono: float
    source: str = "mic"
    sample_rate: int = 16000

    @property
    def duration_s(self) -> float:
        return max(0.0, self.t_end_mono - self.t_onset_mono)

    @property
    def duration_ms(self) -> float:
        return self.duration_s * 1000.0

    def contains(self, t_mono: float) -> bool:
        return self.t_onset_mono <= t_mono <= self.t_end_mono

    def overlaps(self, other: AudioSpan) -> bool:
        return self.t_onset_mono <= other.t_end_mono and other.t_onset_mono <= self.t_end_mono

    def shift(self, delta_s: float) -> AudioSpan:
        return AudioSpan(self.t_onset_mono + delta_s, self.t_end_mono + delta_s, self.source, self.sample_rate)

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "t_onset_mono": self.t_onset_mono,
            "t_end_mono": self.t_end_mono,
            "duration_ms": round(self.duration_ms, 3),
            "source": self.source,
            "sample_rate": self.sample_rate,
        }


@dataclass
class _SourceStats:
    ema_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    samples_seen: int = 0
    drift_ms: float = 0.0
    offset_s: float = 0.0
    updates: int = 0


@dataclass
class AVClock:
    """Thread-safe latency, offset, and drift accounting across audio/video capture streams."""

    ema_alpha: float = 0.2
    epoch_mono: float = field(default_factory=now_mono)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _sources: dict[str, _SourceStats] = field(default_factory=dict, repr=False)

    def elapsed_s(self, t_mono: float | None = None) -> float:
        return (now_mono() if t_mono is None else t_mono) - self.epoch_mono

    def set_offset_ms(self, source: str, offset_ms: float) -> None:
        with self._lock:
            self._sources.setdefault(source, _SourceStats()).offset_s = float(offset_ms) / 1000.0

    def offset_s(self, source: str) -> float:
        with self._lock:
            st = self._sources.get(source)
            return st.offset_s if st is not None else 0.0

    def record_latency(self, source: str, capture_mono: float, emit_mono: float | None = None) -> float:
        lat_ms = max(0.0, ((now_mono() if emit_mono is None else emit_mono) - capture_mono) * 1000.0)
        with self._lock:
            st = self._sources.setdefault(source, _SourceStats())
            st.last_latency_ms = lat_ms
            st.ema_latency_ms = lat_ms if st.updates == 0 else (1.0 - self.ema_alpha) * st.ema_latency_ms + self.ema_alpha * lat_ms
            st.updates += 1
            return st.ema_latency_ms

    def record_drift(self, source: str, samples_seen: int, elapsed_s: float, sample_rate: int) -> float:
        drift_ms = (float(samples_seen) / float(max(1, sample_rate)) - elapsed_s) * 1000.0
        with self._lock:
            st = self._sources.setdefault(source, _SourceStats())
            st.samples_seen, st.drift_ms = samples_seen, drift_ms
        return drift_ms

    def align_timestamp(self, t_mono: float, source: str) -> float:
        with self._lock:
            st = self._sources.get(source)
            return t_mono if st is None else t_mono - (st.ema_latency_ms / 1000.0) + st.offset_s

    def span_from_chunk(
        self, chunk_bytes: int, sample_rate: int, t_end_mono: float | None = None, *,
        source: str = "mic", channels: int = 1, sample_width: int = 2,
    ) -> AudioSpan:
        end_t = now_mono() if t_end_mono is None else t_end_mono
        dur_s = bytes_to_duration_s(chunk_bytes, sample_rate, channels=channels, sample_width=sample_width)
        return AudioSpan(end_t - dur_s, end_t, source, sample_rate)

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                name: {
                    "ema_latency_ms": round(st.ema_latency_ms, 3),
                    "last_latency_ms": round(st.last_latency_ms, 3),
                    "drift_ms": round(st.drift_ms, 3),
                    "offset_ms": round(st.offset_s * 1000.0, 3),
                    "samples_seen": float(st.samples_seen),
                    "updates": float(st.updates),
                }
                for name, st in self._sources.items()
            }
