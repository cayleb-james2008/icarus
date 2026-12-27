"""Tier 0.5 general-purpose audio reflex engine: melody match, rhythm follow, deictic frames."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Any, Callable, Sequence

import numpy as np

from skydive_agent.audio.av_clock import AVClock, now_mono
from skydive_agent.audio.non_speech import NonSpeechAnalyzer, match_melody_contour
from skydive_agent.perception.frame_ring import FrameRingBuffer, RingFrame


@dataclass(frozen=True)
class MatchEvent:
    """Emitted when incoming audio matches a registered melody contour."""
    name: str
    similarity: float
    semitone_shift: int
    t_mono: float


@dataclass
class _RegisteredMelody:
    name: str
    contour: np.ndarray
    threshold: float
    cooldown_s: float
    last_emit_t: float = -1e9


def _to_float_pcm(pcm: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    return np.asarray(pcm, dtype=np.float32).ravel()


def _extract_note_sequence(midi_frames: Sequence[float], *, min_run: int = 2, tol: float = 0.65) -> list[float]:
    if not midi_frames:
        return []
    notes: list[float] = []
    run: list[float] = [float(midi_frames[0])]
    for val in midi_frames[1:]:
        v = float(val)
        if abs(v - float(np.median(run))) <= tol:
            run.append(v)
        else:
            if len(run) >= min_run:
                notes.append(float(np.median(run)))
            run = [v]
    if len(run) >= min_run:
        notes.append(float(np.median(run)))
    return notes


class AudioReflexEngine:
    """Composes `NonSpeechAnalyzer`, `FrameRingBuffer`, and `AVClock` for real-time reflexes."""

    def __init__(
        self,
        analyzer: NonSpeechAnalyzer | None = None,
        frame_ring: FrameRingBuffer[Any] | None = None,
        av_clock: AVClock | None = None,
        *,
        match_threshold: float = 0.85,
        match_cooldown_s: float = 1.0,
        note_tolerance_st: float = 0.65,
        min_note_frames: int = 2,
        on_key_trigger: Callable[[str, int, float], Any] | None = None,
        on_match: Callable[[MatchEvent], Any] | None = None,
    ) -> None:
        self.analyzer = analyzer if analyzer is not None else NonSpeechAnalyzer(use_swift_f0=False)
        self.frame_ring = frame_ring if frame_ring is not None else FrameRingBuffer()
        self.av_clock = av_clock if av_clock is not None else AVClock()
        self.match_threshold = float(match_threshold)
        self.match_cooldown_s = float(match_cooldown_s)
        self.note_tolerance_st = float(note_tolerance_st)
        self.min_note_frames = max(1, int(min_note_frames))
        self.on_key_trigger = on_key_trigger
        self.on_match = on_match

        self._lock = threading.RLock()
        self._melodies: dict[str, _RegisteredMelody] = {}
        self._recent_notes: deque[float] = deque(maxlen=64)
        self._cur_run: list[float] = []

        self._rhythm_lock = threading.Lock()
        self._rhythm_stop = threading.Event()
        self._rhythm_thread: threading.Thread | None = None
        self._live_bpm: float = 0.0
        self._anchor_beat_t: float | None = None
        self._phase_offset_s: float = 0.0
        self._beat_history: deque[tuple[str, int, float]] = deque(maxlen=256)

    @property
    def rhythm_active(self) -> bool:
        t = self._rhythm_thread
        return t is not None and t.is_alive()

    @property
    def live_bpm(self) -> float:
        with self._rhythm_lock:
            return self._live_bpm

    @property
    def beat_history(self) -> list[tuple[str, int, float]]:
        with self._rhythm_lock:
            return list(self._beat_history)

    def _contour_from_pcm(self, pcm: bytes | bytearray | memoryview | np.ndarray, sample_rate: int) -> np.ndarray:
        samples = _to_float_pcm(pcm)
        if samples.size == 0:
            return np.zeros(0, dtype=np.float32)
        local = NonSpeechAnalyzer(sample_rate=sample_rate, window_samples=min(1024, max(256, samples.size)), use_swift_f0=False)
        hop = max(256, min(480, samples.size))
        midis: list[float] = []
        for i in range(0, samples.size, hop):
            chunk = samples[i : i + hop]
            if chunk.size < 64:
                break
            snap = local.analyze_hop(chunk, t_mono=i / float(sample_rate))
            if snap.midi > 0.0 and snap.pitch_confidence >= 0.4:
                midis.append(snap.midi)
        return np.asarray(_extract_note_sequence(midis, min_run=self.min_note_frames, tol=self.note_tolerance_st), dtype=np.float32)

    def register_melody(
        self,
        name: str,
        contour_or_pcm: Sequence[float] | bytes | bytearray | memoryview | np.ndarray,
        *,
        sample_rate: int = 16000,
        threshold: float | None = None,
        cooldown_s: float | None = None,
        is_pcm: bool | None = None,
    ) -> np.ndarray:
        """Register a named melody contour (MIDI sequence or raw PCM audio)."""
        if isinstance(contour_or_pcm, (bytes, bytearray, memoryview)):
            contour = self._contour_from_pcm(contour_or_pcm, sample_rate)
        else:
            arr = np.asarray(contour_or_pcm, dtype=np.float32).ravel()
            treat_as_pcm = is_pcm if is_pcm is not None else (arr.size > 128 or (arr.size > 16 and float(np.max(np.abs(arr))) <= 2.0))
            contour = self._contour_from_pcm(arr, sample_rate) if treat_as_pcm else arr
        if contour.size < 2:
            raise ValueError(f"Melody '{name}' requires at least 2 notes, got {contour.size}")
        thr = self.match_threshold if threshold is None else float(threshold)
        cd = self.match_cooldown_s if cooldown_s is None else float(cooldown_s)
        with self._lock:
            self._melodies[name] = _RegisteredMelody(name, contour.copy(), thr, cd)
        return contour.copy()

    def unregister_melody(self, name: str) -> None:
        with self._lock:
            self._melodies.pop(name, None)

    def _commit_run(self) -> bool:
        if len(self._cur_run) >= self.min_note_frames:
            self._recent_notes.append(float(np.median(self._cur_run)))
            self._cur_run.clear()
            return True
        self._cur_run.clear()
        return False

    def _push_pitch(self, midi: float, conf: float) -> bool:
        if midi <= 0.0 or conf < 0.4:
            return self._commit_run()
        if not self._cur_run or abs(midi - float(np.median(self._cur_run))) <= self.note_tolerance_st:
            self._cur_run.append(midi)
            return False
        committed = self._commit_run()
        self._cur_run.append(midi)
        return committed

    def _check_melodies(self, t_mono: float) -> list[MatchEvent]:
        notes = list(self._recent_notes)
        if len(self._cur_run) >= self.min_note_frames:
            notes.append(float(np.median(self._cur_run)))
        if len(notes) < 2:
            return []
        events: list[MatchEvent] = []
        with self._lock:
            for mel in self._melodies.values():
                if t_mono - mel.last_emit_t < mel.cooldown_s or len(notes) < int(mel.contour.size):
                    continue
                tail = np.asarray(notes[-int(mel.contour.size) :], dtype=np.float32)
                sim, shift_to_ref = match_melody_contour(tail, mel.contour, shift_range=(-12, 12))
                if sim >= mel.threshold:
                    mel.last_emit_t = t_mono
                    events.append(MatchEvent(mel.name, round(float(sim), 4), int(-shift_to_ref), float(t_mono)))
        if self.on_match is not None:
            for ev in events:
                self.on_match(ev)
        return events

    def feed_audio(self, pcm: bytes | bytearray | memoryview | np.ndarray, sr: int = 16000, t_mono: float | None = None) -> list[MatchEvent]:
        """Process audio through `NonSpeechAnalyzer`, updating rhythm state and melody matching."""
        samples = _to_float_pcm(pcm)
        if samples.size == 0:
            return []
        base_t = now_mono() if t_mono is None else float(t_mono)
        hop = max(256, min(480, samples.size))
        emitted: list[MatchEvent] = []
        for offset in range(0, samples.size, hop):
            chunk = samples[offset : offset + hop]
            if chunk.size < 64:
                break
            chunk_t = base_t + (offset / float(max(1, sr)))
            snap = self.analyzer.analyze_hop(chunk, t_mono=chunk_t)
            if snap.bpm > 0.0:
                with self._rhythm_lock:
                    self._live_bpm = snap.bpm
                    if snap.onset:
                        self._anchor_beat_t = chunk_t
            self._push_pitch(snap.midi, snap.pitch_confidence)
            if self._melodies:
                emitted.extend(self._check_melodies(chunk_t))
        return emitted

    def reset_melody_buffer(self) -> None:
        self._recent_notes.clear()
        self._cur_run.clear()

    def start_rhythm(
        self,
        key_or_cb: str | Callable[[int, float], Any],
        bpm: float | None = None,
        phase_offset_ms: float = 0.0,
        *,
        max_beats: int | None = None,
    ) -> None:
        """Start the low-jitter beat-phase scheduler bound to a key name or callback."""
        self.stop_rhythm()
        self._rhythm_stop.clear()
        self._phase_offset_s = float(phase_offset_ms) / 1000.0
        with self._rhythm_lock:
            if bpm is not None and bpm > 0.0:
                self._live_bpm = float(bpm)
            if self._anchor_beat_t is None:
                self._anchor_beat_t = now_mono()
        label = key_or_cb if isinstance(key_or_cb, str) else getattr(key_or_cb, "__name__", "callback")

        def _loop() -> None:
            beat_idx, next_t = 0, now_mono() + max(0.0, self._phase_offset_s)
            while not self._rhythm_stop.is_set() and (max_beats is None or beat_idx < max_beats):
                cur_bpm = self.live_bpm
                if cur_bpm <= 0.0:
                    self._rhythm_stop.wait(0.01)
                    continue
                period = 60.0 / cur_bpm
                while not self._rhythm_stop.is_set():
                    rem = next_t - now_mono()
                    if rem <= 0.0:
                        break
                    if rem > 0.002:
                        self._rhythm_stop.wait(min(rem - 0.0015, 0.02))
                if self._rhythm_stop.is_set():
                    break
                fire_t = now_mono()
                with self._rhythm_lock:
                    self._beat_history.append((label, beat_idx, fire_t))
                if callable(key_or_cb):
                    key_or_cb(beat_idx, fire_t)
                elif self.on_key_trigger is not None:
                    self.on_key_trigger(key_or_cb, beat_idx, fire_t)
                beat_idx += 1
                next_t = fire_t + period if (fire_t - (next_t + period)) > period * 0.5 else next_t + period

        self._rhythm_thread = threading.Thread(target=_loop, name="audio-reflex-rhythm", daemon=True)
        self._rhythm_thread.start()

    def stop_rhythm(self, timeout_s: float = 1.0) -> None:
        self._rhythm_stop.set()
        t = self._rhythm_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        self._rhythm_thread = None

    def deictic_onset_frames(
        self,
        t_onset_mono: float,
        *,
        pre_s: float = 0.45,
        post_s: float = 0.15,
        max_frames: int = 5,
        source: str | None = None,
    ) -> list[RingFrame[Any]]:
        """Pull frames around a deictic word onset aligned to the monotonic AV clock."""
        aligned_t = self.av_clock.align_timestamp(float(t_onset_mono), source) if source is not None else float(t_onset_mono)
        return self.frame_ring.window(aligned_t - float(pre_s), aligned_t + float(post_s), max_frames=max_frames)
