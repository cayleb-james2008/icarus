"""Session audio routing: selective user mic (kind=2) and speech + non-speech desktop audio (kind=3)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import numpy as np

from ..actions.reflex_parser import contains_deictic_cue
from ..audio.asr_timestamps import decode_with_metadata
from ..audio.av_clock import AVClock, now_mono
from ..audio.non_speech import CEDAudioTagger, NonSpeechAnalyzer, NonSpeechSnapshot
from ..audio.vad import rms_dbfs
from ..perception.intent_filter import IntentResult, SelectiveSpeechFilter, SpeechIntent
from ..types import ScreenFrame

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NON_CANCEL_INTENTS: frozenset[SpeechIntent] = frozenset({
    SpeechIntent.NEGATED_STOP,
    SpeechIntent.QUOTED_SPEECH,
    SpeechIntent.OTHER_ADDRESSEE,
    SpeechIntent.BACKGROUND_CHATTER,
})


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Fast linear PCM16 mono resampler (e.g. 24 kHz stream -> 16 kHz VAD/ASR)."""
    if src_rate == dst_rate or len(pcm) < 4:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_src = samples.shape[0]
    n_dst = max(1, int(round(n_src * dst_rate / float(src_rate))))
    out = np.interp(np.linspace(0.0, 1.0, num=n_dst, endpoint=False), np.linspace(0.0, 1.0, num=n_src, endpoint=False), samples)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes()


def _midi_to_note(midi: float) -> str:
    return "" if midi <= 0.0 else f"{_NOTE_NAMES[int(round(midi)) % 12]}{(int(round(midi)) // 12) - 1}"


@dataclass(frozen=True)
class MicTranscriptAction:
    """Routing decision for a finalized user microphone transcript (`kind=2`)."""
    action: str  # "start_task" | "stop_task" | "inject_stream" | "ignore"
    intent: IntentResult
    text: str


def classify_user_mic_transcript(
    transcript: str, *, task_active: bool, speech_filter: SelectiveSpeechFilter | None = None,
) -> MicTranscriptAction:
    """Filter finalized mic speech so non-command chatter never cancels an active task."""
    clean = (transcript or "").strip()
    res = (speech_filter or SelectiveSpeechFilter()).classify(clean)
    if not task_active:
        return MicTranscriptAction(action="start_task", intent=res, text=clean)
    if res.intent == SpeechIntent.DIRECT_STOP:
        return MicTranscriptAction(action="stop_task", intent=res, text=clean)
    if res.intent == SpeechIntent.SELF_CORRECTION:
        return MicTranscriptAction(action="inject_stream", intent=res, text=(res.revised_text or clean).strip())
    if res.intent in _NON_CANCEL_INTENTS:
        return MicTranscriptAction(action="ignore", intent=res, text=clean)
    if res.intent == SpeechIntent.NEW_COMMAND:
        return MicTranscriptAction(action="start_task", intent=res, text=clean)
    return MicTranscriptAction(action="ignore", intent=res, text=clean)


def format_desktop_audio_note(text: str, *, onset_s: float | None = None, metadata: dict[str, Any] | None = None) -> str:
    clean = " ".join((text or "").split()).strip()
    ts_val = onset_s
    if metadata and ts_val is None and (words := metadata.get("words") or []) and hasattr(words[0], "start_s"):
        ts_val = float(words[0].start_s)
    return f"Live desktop audio [t={ts_val:.2f}s]: {clean}" if ts_val is not None else f"Live desktop audio: {clean}"


def format_desktop_sound_note(snap: NonSpeechSnapshot, *, rel_t: float) -> str | None:
    """Format a concise non-speech sound note (`tags`, `pitch`, `bpm`) when informative."""
    parts: list[str] = []
    if snap.tags:
        top = [f"{tg.name}({tg.prob:.2f})" for tg in snap.tags[:3] if tg.prob >= 0.12]
        if top:
            parts.append("tags=[" + ",".join(top) + "]")
    if snap.f0_hz > 0.0 and snap.pitch_confidence >= 0.45:
        note = _midi_to_note(snap.midi)
        parts.append(f"pitch={snap.f0_hz:.0f}Hz({note})" if note else f"pitch={snap.f0_hz:.0f}Hz")
    if snap.bpm > 0.0:
        parts.append(f"bpm={snap.bpm:.0f}")
    if snap.onset:
        parts.append("onset")
    if not parts:
        return None
    return f"Live desktop sound [t={max(0.0, rel_t):.2f}s]: " + " ".join(parts)


class DesktopAudioRouter:
    """Non-cancelling `kind=3` desktop audio segmenter: speech ASR + non-speech perception."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        speech_dbfs: float = -40.0,
        min_speech_bytes: int | None = None,
        silence_flush_chunks: int = 4,
        max_buffer_seconds: float = 6.0,
        av_clock: AVClock | None = None,
        non_speech: NonSpeechAnalyzer | None = None,
        audio_reflex: Any | None = None,
        sound_note_interval_s: float = 0.5,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.speech_dbfs = float(speech_dbfs)
        self.min_speech_bytes = int(min_speech_bytes) if min_speech_bytes is not None else int(self.sample_rate * 2 * 0.25)
        self.silence_flush_chunks = max(1, int(silence_flush_chunks))
        self.max_buffer_bytes = int(self.sample_rate * 2 * max(1.0, float(max_buffer_seconds)))
        self.av_clock = av_clock or AVClock()
        self.non_speech = non_speech if non_speech is not None else NonSpeechAnalyzer(
            sample_rate=self.sample_rate, use_swift_f0=True, tagger=CEDAudioTagger(top_k=3),
        )
        self.audio_reflex = audio_reflex
        self.sound_note_interval_s = max(0.15, float(sound_note_interval_s))
        self._buf = bytearray()
        self._in_speech = False
        self._silence_chunks = 0
        self._onset_rel_s: float | None = None
        self._onset_mono: float | None = None
        self._base_ts: float | None = None
        self._last_sound_note_t: float = -1e9
        self._tag_buf = bytearray()
        self._tag_bytes_threshold = int(self.sample_rate * 2 * 0.45)

    def reset(self) -> None:
        self._buf.clear()
        self._tag_buf.clear()
        self._in_speech = False
        self._silence_chunks = 0; self._onset_rel_s = None; self._onset_mono = None
        self._base_ts = None; self._last_sound_note_t = -1e9

    def _rel_time(self, ts: float | None, span_t_mono: float) -> float:
        if ts is not None:
            val = float(ts)
            if val > 1e8:
                if self._base_ts is None:
                    self._base_ts = val
                return max(0.0, val - self._base_ts)
            return max(0.0, val)
        return max(0.0, span_t_mono - self.av_clock.epoch_mono)

    def feed_pcm_24k(self, payload: bytes, *, ts: float | None = None) -> list[tuple[bytes, float | None]]:
        """Ingest 24 kHz mono PCM16 (`kind=3`) and return `(pcm16k, rel_onset_s)` utterances."""
        if not payload or (len(payload) % 2) != 0:
            return []
        pcm16k = resample_pcm16(payload, 24000, self.sample_rate)
        if not pcm16k:
            return []
        chunk_db = rms_dbfs(pcm16k)
        span = self.av_clock.span_from_chunk(len(pcm16k), self.sample_rate, source="desktop")
        rel_s = self._rel_time(ts, span.t_onset_mono)
        emitted: list[tuple[bytes, float | None]] = []

        if chunk_db >= self.speech_dbfs:
            if not self._in_speech:
                self._in_speech = True
                self._onset_rel_s = rel_s
                self._onset_mono = span.t_onset_mono
            self._silence_chunks = 0
            self._buf.extend(pcm16k)
            self._tag_buf.extend(pcm16k)
            if len(self._tag_buf) > self._tag_bytes_threshold * 2:
                self._tag_buf = self._tag_buf[-self._tag_bytes_threshold * 2 :]
        elif self._in_speech:
            self._silence_chunks += 1
            self._buf.extend(pcm16k)
            if self._silence_chunks >= self.silence_flush_chunks:
                utter = self._flush()
                if utter is not None:
                    emitted.append(utter)

        if len(self._buf) >= self.max_buffer_bytes:
            utter = self._flush()
            if utter is not None:
                emitted.append(utter)
        return emitted

    def analyze_non_speech(self, pcm16k: bytes, *, rel_t: float) -> str | None:
        """Run `NonSpeechAnalyzer` + optional `AudioReflexEngine`, rate-limited to `sound_note_interval_s`."""
        if not pcm16k:
            return None
        mono_t = now_mono()
        if self.audio_reflex is not None:
            try:
                self.audio_reflex.feed_audio(pcm16k, sr=self.sample_rate, t_mono=mono_t)
            except Exception as exc:
                print(f"[DESKTOP_AUDIO ERROR] audio_reflex.feed_audio failed: {exc}", flush=True)
        if (mono_t - self._last_sound_note_t) < self.sound_note_interval_s:
            return None
        run_tag = False
        snap = self.non_speech.analyze_hop(pcm16k, t_mono=mono_t, run_tagger=run_tag)
        tagger = getattr(self.non_speech, "tagger", None)
        if tagger is not None and len(pcm16k) >= int(self.sample_rate * 2 * 0.25):
            try:
                wav = np.frombuffer(pcm16k, dtype="<i2").astype(np.float32) / 32768.0
                if wav.size < self.sample_rate:
                    wav = np.pad(wav, (0, self.sample_rate - wav.size))
                snap = NonSpeechSnapshot(
                    snap.t_mono, snap.f0_hz, snap.midi, snap.pitch_confidence, snap.pitch_backend,
                    snap.chroma, snap.onset, snap.spectral_flux, snap.bpm, snap.beat_phase,
                    tuple(tagger.tag(wav, self.sample_rate)), snap.analysis_ms,
                )
            except Exception as exc:
                print(f"[DESKTOP_AUDIO ERROR] tagger failed: {exc}", flush=True)
        note = format_desktop_sound_note(snap, rel_t=rel_t)
        if note:
            self._last_sound_note_t = mono_t
        return note

    def flush(self) -> tuple[bytes, float | None] | None:
        """Force-flush any buffered desktop speech segment."""
        return self._flush()

    def _flush(self) -> tuple[bytes, float | None] | None:
        pcm = bytes(self._buf)
        onset = self._onset_rel_s
        self._buf.clear()
        self._in_speech = False
        self._silence_chunks = 0
        self._onset_rel_s = None
        if len(pcm) < self.min_speech_bytes:
            return None
        return pcm, onset

    def _deictic_frames(self, frame_ring: Any, onset_mono: float | None) -> list[ScreenFrame]:
        if frame_ring is None or onset_mono is None:
            return []
        try:
            entries = frame_ring.window(onset_mono - 0.45, onset_mono + 0.15, max_frames=3)
            return [e.frame for e in entries if getattr(e, "frame", None) is not None]
        except Exception:
            return []

    async def decode_and_push(
        self,
        pcm16k: bytes,
        *,
        onset_s: float | None,
        asr: Any,
        runtime: Any,
        frame: ScreenFrame | None,
        frame_ring: Any | None = None,
        emit_cb: Callable[..., Awaitable[Any]] | None = None,
    ) -> str | None:
        """Analyze desktop audio (speech ASR + non-speech pitch/tags/BPM) and push into runtime."""
        if not pcm16k:
            return None
        rel_t = float(onset_s) if onset_s is not None else max(0.0, now_mono() - self.av_clock.epoch_mono)
        emitted_note: str | None = None
        try:
            sound_note = await asyncio.to_thread(self.analyze_non_speech, pcm16k, rel_t=rel_t)
            metadata: dict[str, Any] | None = None
            raw_text = ""
            recognizer = getattr(asr, "_recognizer", None)
            if recognizer is not None and hasattr(recognizer, "create_stream"):
                samples = np.frombuffer(pcm16k, dtype="<i2").astype(np.float32) / 32768.0
                raw_text, metadata = await asyncio.to_thread(decode_with_metadata, recognizer, samples, self.sample_rate)
            elif asr is not None and hasattr(asr, "transcribe"):
                asr_ev = await asr.transcribe(pcm16k, self.sample_rate)
                raw_text = str(getattr(asr_ev, "text", "") or "")

            clean = " ".join(raw_text.split()).strip()
            if clean:
                note = format_desktop_audio_note(clean, onset_s=rel_t, metadata=metadata)
                if sound_note:
                    suffix = sound_note.split(": ", 1)[1] if ": " in sound_note else sound_note
                    note = f"{note} ({suffix})"
                print(f"[DESKTOP_AUDIO] {note}", flush=True)
                if contains_deictic_cue(clean):
                    for df in self._deictic_frames(frame_ring, self._onset_mono or now_mono()):
                        runtime.push_live_stream_update(frame=df)
                runtime.push_live_stream_update(speech=note, frame=frame)
                emitted_note = note
                if emit_cb is not None:
                    await emit_cb("live.desktop_audio", text=clean, note=note, onset_s=rel_t, audio_kind="speech")
            elif sound_note:
                print(f"[DESKTOP_AUDIO] {sound_note}", flush=True)
                runtime.push_live_stream_update(speech=sound_note, frame=frame)
                emitted_note = sound_note
                if emit_cb is not None:
                    await emit_cb("live.desktop_audio", text=sound_note, note=sound_note, onset_s=rel_t, audio_kind="sound")
            return emitted_note
        except Exception as exc:
            print(f"[DESKTOP_AUDIO ERROR] decode_and_push failed: {exc}", flush=True)
            return emitted_note
