"""Tier 0.5 audio reflex engine: melody/chroma match, audio watches, rhythm/repeat, deictic frames."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Any, Callable, Sequence

import numpy as np

from skydive_agent.audio.av_clock import AVClock, now_mono
from skydive_agent.audio.non_speech import NonSpeechAnalyzer, compute_chroma, match_melody_contour
from skydive_agent.perception.frame_ring import FrameRingBuffer, RingFrame
from skydive_agent.perception.intent_filter import SelectiveSpeechFilter


@dataclass(frozen=True)
class MatchEvent:
    name: str; similarity: float; semitone_shift: int; t_mono: float

@dataclass
class _RegisteredMelody:
    name: str; contour: np.ndarray; threshold: float; cooldown_s: float
    last_emit_t: float = -1e9; chroma_seq: np.ndarray | None = None; chroma_raw_len: int = 0

@dataclass
class _AudioWatchRule:
    rule_id: str; intent: str; action: str; addressee: str | None; cooldown_s: float; last_fire_t: float = -1e9

def _to_float_pcm(pcm: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0 if isinstance(pcm, (bytes, bytearray, memoryview)) else np.asarray(pcm, dtype=np.float32).ravel()

def _extract_note_sequence(midi_frames: Sequence[float], *, min_run: int = 2, tol: float = 0.65) -> list[float]:
    if not midi_frames:
        return []
    notes, run = [], [float(midi_frames[0])]
    for val in midi_frames[1:]:
        v = float(val)
        if abs(v - float(np.median(run))) <= tol:
            run.append(v)
        else:
            if len(run) >= min_run: notes.append(float(np.median(run)))
            run = [v]
    return notes + ([float(np.median(run))] if len(run) >= min_run else [])

def _downsample_chroma(frames: Sequence[np.ndarray], target_len: int) -> np.ndarray | None:
    active = [f for f in frames if f.size == 12 and float(np.linalg.norm(f)) > 1e-4]
    if len(active) < 2:
        return None
    mat = np.stack(active, axis=0).astype(np.float32)
    k = max(2, min(int(target_len), mat.shape[0]))
    edges = np.linspace(0, mat.shape[0], num=k + 1, dtype=np.int32)
    out = np.zeros((k, 12), dtype=np.float32)
    for i in range(k):
        vec = np.mean(mat[int(edges[i]) : max(int(edges[i]) + 1, int(edges[i + 1]))], axis=0)
        out[i] = vec / n if (n := float(np.linalg.norm(vec))) > 1e-6 else 0.0
    return out

def match_chroma_sequence(query_seq: np.ndarray, ref_seq: np.ndarray) -> tuple[float, int]:
    """Transposition-invariant cosine similarity between two `(K, 12)` chroma matrices."""
    q, r = np.asarray(query_seq, dtype=np.float32), np.asarray(ref_seq, dtype=np.float32)
    if q.ndim != 2 or r.ndim != 2 or q.shape != r.shape or q.shape[1] != 12 or q.shape[0] < 2:
        return 0.0, 0
    best_sim, best_shift = max(((float(np.mean(np.sum(np.roll(q, s, axis=1) * r, axis=1))), s) for s in range(-6, 6)), key=lambda x: x[0])
    return max(0.0, min(1.0, best_sim)), int(-best_shift)

def _stop_worker(ev: threading.Event, thread: threading.Thread | None, timeout_s: float) -> None:
    ev.set()
    if thread is not None and thread.is_alive(): thread.join(timeout=timeout_s)


class AudioReflexEngine:
    """Composes `NonSpeechAnalyzer`, `FrameRingBuffer`, `AVClock`, and `SelectiveSpeechFilter`."""

    def __init__(
        self, analyzer: NonSpeechAnalyzer | None = None, frame_ring: FrameRingBuffer[Any] | None = None,
        av_clock: AVClock | None = None, *, match_threshold: float = 0.85, match_cooldown_s: float = 1.0,
        note_tolerance_st: float = 0.65, min_note_frames: int = 2,
        on_key_trigger: Callable[[str, int, float], Any] | None = None,
        on_match: Callable[[MatchEvent], Any] | None = None,
        on_audio_watch_fire: Callable[[str, str, str], Any] | None = None,
        speech_filter: SelectiveSpeechFilter | None = None, pcm_ring_seconds: float = 12.0,
    ) -> None:
        self.analyzer = analyzer if analyzer is not None else NonSpeechAnalyzer(use_swift_f0=False)
        self.frame_ring = frame_ring if frame_ring is not None else FrameRingBuffer()
        self.av_clock = av_clock if av_clock is not None else AVClock()
        self.match_threshold, self.match_cooldown_s = float(match_threshold), float(match_cooldown_s)
        self.note_tolerance_st, self.min_note_frames = float(note_tolerance_st), max(1, int(min_note_frames))
        self.on_key_trigger, self.on_match, self.on_audio_watch_fire = on_key_trigger, on_match, on_audio_watch_fire
        self._speech_filter, self._lock = speech_filter or SelectiveSpeechFilter(), threading.RLock()
        self._melodies: dict[str, _RegisteredMelody] = {}; self._watches: dict[str, _AudioWatchRule] = {}
        self._recent_notes: deque[float] = deque(maxlen=64); self._cur_run: list[float] = []
        self._pcm_ring_s, self._pcm_sr, self._pcm_buf = max(1.0, float(pcm_ring_seconds)), 16000, np.zeros(0, dtype=np.float32)
        self._chroma_buf: deque[tuple[float, np.ndarray]] = deque(maxlen=640)
        self._rhythm_lock = threading.Lock(); self._rhythm_stop, self._repeat_stop = threading.Event(), threading.Event()
        self._rhythm_thread = self._repeat_thread = None; self._repeat_paused_until, self._pause_s_on_stop = 0.0, 2.0
        self._live_bpm, self._anchor_beat_t, self._phase_offset_s = 0.0, None, 0.0
        self._beat_history: deque[tuple[str, int, float]] = deque(maxlen=256)

    @property
    def rhythm_active(self) -> bool: return self._rhythm_thread is not None and self._rhythm_thread.is_alive()
    @property
    def auto_repeat_active(self) -> bool: return self._repeat_thread is not None and self._repeat_thread.is_alive()
    @property
    def live_bpm(self) -> float:
        with self._rhythm_lock: return self._live_bpm
    @property
    def beat_history(self) -> list[tuple[str, int, float]]:
        with self._rhythm_lock: return list(self._beat_history)

    def _contour_from_pcm(self, pcm: bytes | bytearray | memoryview | np.ndarray, sample_rate: int) -> np.ndarray:
        samples = _to_float_pcm(pcm)
        if samples.size == 0: return np.zeros(0, dtype=np.float32)
        local = NonSpeechAnalyzer(sample_rate=sample_rate, window_samples=min(1024, max(256, samples.size)), use_swift_f0=False)
        hop, midis = max(256, min(480, samples.size)), []
        for i in range(0, samples.size, hop):
            if (chunk := samples[i : i + hop]).size < 64: break
            snap = local.analyze_hop(chunk, t_mono=i / float(sample_rate))
            if snap.midi > 0.0 and snap.pitch_confidence >= 0.4: midis.append(snap.midi)
        return np.asarray(_extract_note_sequence(midis, min_run=self.min_note_frames, tol=self.note_tolerance_st), dtype=np.float32)

    def register_melody(
        self, name: str, contour_or_pcm: Sequence[float] | bytes | bytearray | memoryview | np.ndarray, *,
        sample_rate: int = 16000, threshold: float | None = None, cooldown_s: float | None = None, is_pcm: bool | None = None,
    ) -> np.ndarray:
        if isinstance(contour_or_pcm, (bytes, bytearray, memoryview)):
            contour = self._contour_from_pcm(contour_or_pcm, sample_rate)
        else:
            arr = np.asarray(contour_or_pcm, dtype=np.float32).ravel()
            treat_as_pcm = is_pcm if is_pcm is not None else (arr.size > 128 or (arr.size > 16 and float(np.max(np.abs(arr))) <= 2.0))
            contour = self._contour_from_pcm(arr, sample_rate) if treat_as_pcm else arr
        if contour.size < 2: raise ValueError(f"Melody '{name}' requires at least 2 notes, got {contour.size}")
        thr = self.match_threshold if threshold is None else float(threshold)
        cd = self.match_cooldown_s if cooldown_s is None else float(cooldown_s)
        with self._lock: self._melodies[name] = _RegisteredMelody(name, contour.copy(), thr, cd)
        return contour.copy()

    def capture_melody(self, name: str, *, seconds: float = 4.0, threshold: float = 0.78, cooldown_s: float = 2.0) -> dict[str, Any]:
        """Extract MIDI contour + transposition-invariant chroma matrix from the last `seconds` of buffered audio."""
        with self._lock:
            sr, n_want = self._pcm_sr, int(round(max(0.25, float(seconds)) * self._pcm_sr))
            seg = self._pcm_buf[-n_want:].copy() if self._pcm_buf.size > n_want else self._pcm_buf.copy()
            chroma_entries = list(self._chroma_buf)
        if seg.size < 128: raise ValueError(f"Insufficient buffered audio to capture '{name}'")
        contour = self._contour_from_pcm(seg, sr)
        cutoff_t = (chroma_entries[-1][0] - float(seconds)) if chroma_entries else 0.0
        raw_chromas = [c for t, c in chroma_entries if t >= cutoff_t and float(np.linalg.norm(c)) > 1e-4]
        if len(raw_chromas) < 2:
            hop = max(256, min(480, seg.size))
            raw_chromas = [c for i in range(0, seg.size, hop) if seg[i : i + hop].size >= 64 and float(np.linalg.norm(c := compute_chroma(seg[max(0, i - 1024) : i + hop], sr))) > 1e-4]
        chroma_seq = _downsample_chroma(raw_chromas, target_len=min(24, max(6, len(raw_chromas))))
        if contour.size < 2 and chroma_seq is None: raise ValueError(f"Captured audio for '{name}' lacks both melody contour and chroma")
        with self._lock: self._melodies[name] = _RegisteredMelody(name, contour.copy(), float(threshold), float(cooldown_s), chroma_seq=chroma_seq, chroma_raw_len=len(raw_chromas))
        return {"name": name, "notes": contour.tolist(), "chroma_frames": int(chroma_seq.shape[0]) if chroma_seq is not None else 0, "seconds": float(seconds), "threshold": float(threshold)}

    def unregister_melody(self, name: str) -> None:
        with self._lock: self._melodies.pop(name, None)

    def register_audio_watch(self, rule_id: str, *, intent: str = "direct_stop", action: str, addressee: str | None = None, cooldown_s: float = 1.5) -> None:
        addr = addressee.strip().lower() if addressee and addressee.strip() else None
        with self._lock: self._watches[rule_id] = _AudioWatchRule(rule_id, intent.strip().lower(), str(action), addr, max(0.0, float(cooldown_s)))

    def clear_audio_watches(self) -> None:
        with self._lock: self._watches.clear()

    def has_audio_watches(self) -> bool:
        with self._lock: return bool(self._watches)

    def eval_audio_watch(self, transcript: str, t_mono: float | None = None) -> list[tuple[str, str]]:
        if not self.has_audio_watches(): return []
        res, now_t, fired = self._speech_filter.classify(transcript), (now_mono() if t_mono is None else float(t_mono)), []
        with self._lock:
            for rule in self._watches.values():
                if res.intent.value != rule.intent or (rule.intent == "direct_stop" and not res.should_cancel): continue
                if (rule.addressee is not None and (res.addressee or "").lower() != rule.addressee) or (now_t - rule.last_fire_t) < rule.cooldown_s: continue
                rule.last_fire_t = now_t
                if rule.intent == "direct_stop" and self.auto_repeat_active: self.pause_auto_repeat(self._pause_s_on_stop)
                fired.append((rule.rule_id, rule.action))
        if self.on_audio_watch_fire is not None:
            for rid, action in fired: self.on_audio_watch_fire(rid, action, transcript)
        return fired

    def _push_pitch(self, midi: float, conf: float) -> None:
        if midi <= 0.0 or conf < 0.4 or (self._cur_run and abs(midi - float(np.median(self._cur_run))) > self.note_tolerance_st):
            if len(self._cur_run) >= self.min_note_frames: self._recent_notes.append(float(np.median(self._cur_run)))
            self._cur_run.clear()
        if midi > 0.0 and conf >= 0.4: self._cur_run.append(midi)

    def _check_melodies(self, t_mono: float) -> list[MatchEvent]:
        notes = list(self._recent_notes) + ([float(np.median(self._cur_run))] if len(self._cur_run) >= self.min_note_frames else [])
        events: list[MatchEvent] = []
        with self._lock:
            for mel in self._melodies.values():
                if t_mono - mel.last_emit_t < mel.cooldown_s: continue
                best_sim, best_shift = 0.0, 0
                if mel.contour.size >= 2 and len(notes) >= int(mel.contour.size):
                    sim, shift_to_ref = match_melody_contour(np.asarray(notes[-int(mel.contour.size) :], dtype=np.float32), mel.contour)
                    best_sim, best_shift = sim, int(-shift_to_ref)
                if mel.chroma_seq is not None and mel.chroma_raw_len >= 2 and len(self._chroma_buf) >= mel.chroma_raw_len:
                    if (q_seq := _downsample_chroma([c for _, c in list(self._chroma_buf)[-mel.chroma_raw_len :]], mel.chroma_seq.shape[0])) is not None:
                        c_sim, c_shift = match_chroma_sequence(q_seq, mel.chroma_seq)
                        if c_sim > best_sim: best_sim, best_shift = c_sim, c_shift
                if best_sim >= mel.threshold:
                    mel.last_emit_t = t_mono
                    events.append(MatchEvent(mel.name, round(float(best_sim), 4), int(best_shift), float(t_mono)))
        if self.on_match is not None:
            for ev in events: self.on_match(ev)
        return events

    def feed_audio(self, pcm: bytes | bytearray | memoryview | np.ndarray, sr: int = 16000, t_mono: float | None = None) -> list[MatchEvent]:
        if (samples := _to_float_pcm(pcm)).size == 0: return []
        sr_i, base_t = max(1, int(sr)), (now_mono() if t_mono is None else float(t_mono))
        with self._lock:
            self._pcm_sr = sr_i; self._pcm_buf = np.concatenate((self._pcm_buf, samples))[-int(self._pcm_ring_s * sr_i) :]
        hop, emitted = max(256, min(480, samples.size)), []
        for offset in range(0, samples.size, hop):
            if (chunk := samples[offset : offset + hop]).size < 64: break
            chunk_t = base_t + (offset / float(sr_i)); snap = self.analyzer.analyze_hop(chunk, t_mono=chunk_t)
            if snap.chroma and len(snap.chroma) == 12:
                with self._lock: self._chroma_buf.append((chunk_t, np.asarray(snap.chroma, dtype=np.float32)))
            if snap.bpm > 0.0:
                with self._rhythm_lock:
                    self._live_bpm = snap.bpm; self._anchor_beat_t = chunk_t if snap.onset else self._anchor_beat_t
            self._push_pitch(snap.midi, snap.pitch_confidence)
            if self._melodies: emitted.extend(self._check_melodies(chunk_t))
        return emitted

    def reset_melody_buffer(self) -> None:
        self._recent_notes.clear(); self._cur_run.clear()

    def start_rhythm(self, key_or_cb: str | Callable[[int, float], Any], bpm: float | None = None, phase_offset_ms: float = 0.0, *, max_beats: int | None = None) -> None:
        self.stop_rhythm(); self._rhythm_stop.clear(); self._phase_offset_s = float(phase_offset_ms) / 1000.0
        with self._rhythm_lock:
            self._live_bpm = float(bpm) if bpm is not None and bpm > 0.0 else self._live_bpm
            self._anchor_beat_t = now_mono() if self._anchor_beat_t is None else self._anchor_beat_t
        label = key_or_cb if isinstance(key_or_cb, str) else getattr(key_or_cb, "__name__", "callback")
        def _loop() -> None:
            beat_idx, next_t = 0, now_mono() + max(0.0, self._phase_offset_s)
            while not self._rhythm_stop.is_set() and (max_beats is None or beat_idx < max_beats):
                if (cur_bpm := self.live_bpm) <= 0.0: self._rhythm_stop.wait(0.01); continue
                period = 60.0 / cur_bpm
                while not self._rhythm_stop.is_set() and (rem := next_t - now_mono()) > 0.0:
                    if rem > 0.002: self._rhythm_stop.wait(min(rem - 0.0015, 0.02))
                if self._rhythm_stop.is_set(): break
                fire_t = now_mono()
                with self._rhythm_lock: self._beat_history.append((label, beat_idx, fire_t))
                if callable(key_or_cb): key_or_cb(beat_idx, fire_t)
                elif self.on_key_trigger is not None: self.on_key_trigger(key_or_cb, beat_idx, fire_t)
                beat_idx += 1; next_t = fire_t + period if (fire_t - (next_t + period)) > period * 0.5 else next_t + period
        self._rhythm_thread = threading.Thread(target=_loop, name="audio-reflex-rhythm", daemon=True); self._rhythm_thread.start()

    def stop_rhythm(self, timeout_s: float = 1.0) -> None:
        _stop_worker(self._rhythm_stop, self._rhythm_thread, timeout_s); self._rhythm_thread = None

    def start_auto_repeat(self, action_cb: Callable[[int, float], Any], *, interval_ms: float = 350.0, pause_s_on_stop: float = 2.0) -> None:
        self.stop_auto_repeat(); self._repeat_stop.clear()
        self._repeat_paused_until, self._pause_s_on_stop, period_s = 0.0, max(0.0, float(pause_s_on_stop)), max(0.02, float(interval_ms) / 1000.0)
        def _loop() -> None:
            idx = 0
            while not self._repeat_stop.is_set():
                if (now_t := now_mono()) < self._repeat_paused_until:
                    self._repeat_stop.wait(min(0.05, self._repeat_paused_until - now_t)); continue
                action_cb(idx, now_t); idx += 1; self._repeat_stop.wait(period_s)
        self._repeat_thread = threading.Thread(target=_loop, name="audio-reflex-repeat", daemon=True); self._repeat_thread.start()

    def pause_auto_repeat(self, seconds: float) -> None:
        self._repeat_paused_until = max(self._repeat_paused_until, now_mono() + max(0.0, float(seconds)))

    def stop_auto_repeat(self, timeout_s: float = 1.0) -> None:
        _stop_worker(self._repeat_stop, self._repeat_thread, timeout_s); self._repeat_thread = None

    def clear_all(self) -> None:
        self.stop_rhythm(); self.stop_auto_repeat()
        with self._lock:
            self._melodies.clear(); self._watches.clear(); self._recent_notes.clear(); self._cur_run.clear()
            self._pcm_buf = np.zeros(0, dtype=np.float32); self._chroma_buf.clear()

    def deictic_onset_frames(self, t_onset_mono: float, *, pre_s: float = 0.45, post_s: float = 0.15, max_frames: int = 5, source: str | None = None) -> list[RingFrame[Any]]:
        aligned_t = self.av_clock.align_timestamp(float(t_onset_mono), source) if source is not None else float(t_onset_mono)
        return self.frame_ring.window(aligned_t - float(pre_s), aligned_t + float(post_s), max_frames=max_frames)
