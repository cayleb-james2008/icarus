"""Session audio routing: selective user mic (kind=2) and speech + non-speech desktop audio (kind=3)."""
from __future__ import annotations

import asyncio, inspect, re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import numpy as np

from ..actions.reflex_parser import contains_deictic_cue
from ..audio.asr_timestamps import decode_with_metadata
from ..audio.av_clock import AVClock, now_mono
from ..audio.non_speech import CEDAudioTagger, NonSpeechAnalyzer, NonSpeechSnapshot
from ..audio.vad import rms_dbfs
from ..perception.deictic_strip import build_deictic_contact_sheet
from ..perception.intent_filter import IntentResult, SelectiveSpeechFilter, SpeechIntent, is_dangling_self_correction
from ..types import ScreenFrame

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NON_SPEECH_TAGS = ("music", "ping", "ding", "synthesizer", "drum")
_SHORT_FILLERS = frozenset({"oh", "oh.", "?", "hmm", "hmm.", "uh", "um", "ah", "ah.", "hm"})
_PARTIAL_MIN_SPEECH_S, _PARTIAL_CHECK_INTERVAL_S, _STITCH_WINDOW_S = 0.35, 0.24, 2.2
_ASR_HOMOPHONE_PATTERNS = (
    (re.compile(r"\b(go\s+back|back|step\s+back|rewind|skip|move|go\s+forward|forward)\s+to\b", re.I), r"\1 two"),
    (re.compile(r"\bto\s+(ahead|back|frames|pictures|photos|images|slides|steps|seconds|times|more|ago|left|right|up|down)\b", re.I), r"two \1"),
    (re.compile(r"\b(number|item|step|frame|slide|option|picture)\s+to\b", re.I), r"\1 two"),
    (re.compile(r"\b(wait|for|hold\s+for)\s+to\s+(seconds|minutes|beats)\b", re.I), r"\1 two \2"),
)
_FORWARD_DEICTIC_RE = re.compile(r"\b(next|ahead|following|coming\s+up|this\s+one|upcoming|after\s+this)\b", re.I)


def normalize_asr_homophones(text: str) -> str:
    out = text or ""
    for pat, repl in _ASR_HOMOPHONE_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _has_forward_deictic(text: str) -> bool:
    return bool(text and _FORWARD_DEICTIC_RE.search(text))


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Fast linear PCM16 mono resampler (e.g. 24 kHz stream -> 16 kHz VAD/ASR)."""
    if src_rate == dst_rate or len(pcm) < 4:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_dst = max(1, int(round(samples.shape[0] * dst_rate / float(src_rate))))
    out = np.interp(np.linspace(0.0, 1.0, num=n_dst, endpoint=False), np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False), samples)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes()


def _midi_to_note(midi: float) -> str:
    return "" if midi <= 0.0 else f"{_NOTE_NAMES[int(round(midi)) % 12]}{(int(round(midi)) // 12) - 1}"

@dataclass(frozen=True)
class MicTranscriptAction:
    action: str  # "start_task" | "stop_task" | "inject_stream" | "ignore"
    intent: IntentResult
    text: str

def classify_user_mic_transcript(transcript: str, *, task_active: bool, speech_filter: SelectiveSpeechFilter | None = None) -> MicTranscriptAction:
    clean = (transcript or "").strip()
    res = (speech_filter or SelectiveSpeechFilter()).classify(clean)
    if not task_active or res.intent == SpeechIntent.NEW_COMMAND:
        return MicTranscriptAction("start_task", res, clean)
    if res.intent == SpeechIntent.DIRECT_STOP:
        return MicTranscriptAction("stop_task", res, clean)
    if res.intent == SpeechIntent.SELF_CORRECTION:
        return MicTranscriptAction("inject_stream", res, (res.revised_text or clean).strip())
    return MicTranscriptAction("ignore", res, clean)

def format_intent_tag(res: IntentResult) -> str:
    name = res.addressee.capitalize() if res.addressee else None
    if res.intent == SpeechIntent.DIRECT_STOP:
        return f"[intent=direct_stop addressee={name} -> STOP NOW]" if name else "[intent=direct_stop -> STOP NOW]"
    if res.intent == SpeechIntent.NEGATED_STOP:
        return "[intent=negated_stop -> KEEP GOING, DO NOT STOP]"
    if res.intent == SpeechIntent.QUOTED_SPEECH:
        return "[intent=quoted_speech -> IGNORE, DO NOT STOP]"
    if res.intent == SpeechIntent.OTHER_ADDRESSEE:
        return f"[intent=other_addressee addressee={name} -> IGNORE, DO NOT STOP]" if name else "[intent=other_addressee -> IGNORE, DO NOT STOP]"
    if res.intent == SpeechIntent.SELF_CORRECTION:
        return f'[intent=self_correction revised="{res.revised_text}"]' if res.revised_text else "[intent=self_correction]"
    return ""


def is_asr_filler_hallucination(text: str, snap: NonSpeechSnapshot | None) -> bool:
    clean = " ".join((text or "").split()).strip()
    if not clean or snap is None or not snap.tags or not (len(clean) <= 6 or clean.lower() in _SHORT_FILLERS):
        return False
    if not any(tok in str(snap.tags[0].name).lower() for tok in _NON_SPEECH_TAGS):
        return False
    return max((float(t.prob) for t in snap.tags if "speech" in str(t.name).lower()), default=0.0) < 0.25


def format_desktop_audio_note(text: str, *, onset_s: float | None = None, metadata: dict[str, Any] | None = None) -> str:
    clean = " ".join((text or "").split()).strip()
    ts_val = onset_s
    if metadata and ts_val is None and (words := metadata.get("words") or []) and hasattr(words[0], "start_s"):
        ts_val = float(words[0].start_s)
    return f"Live desktop audio [t={ts_val:.2f}s]: {clean}" if ts_val is not None else f"Live desktop audio: {clean}"


def format_desktop_sound_note(snap: NonSpeechSnapshot, *, rel_t: float) -> str | None:
    parts: list[str] = []
    if snap.tags and (top := [f"{tg.name}({tg.prob:.2f})" for tg in snap.tags[:3] if tg.prob >= 0.12]):
        parts.append("tags=[" + ",".join(top) + "]")
    if snap.f0_hz > 0.0 and snap.pitch_confidence >= 0.45:
        note = _midi_to_note(snap.midi)
        parts.append(f"pitch={snap.f0_hz:.0f}Hz({note})" if note else f"pitch={snap.f0_hz:.0f}Hz")
    if snap.bpm > 0.0:
        parts.append(f"bpm={snap.bpm:.0f}")
    if snap.chroma and len(snap.chroma) == 12 and (peak := max(float(v) for v in snap.chroma)) >= 0.35:
        ranked = sorted(range(12), key=lambda i: float(snap.chroma[i]), reverse=True)
        if (dom := [_NOTE_NAMES[i] for i in ranked[:3] if float(snap.chroma[i]) >= peak * 0.45]):
            parts.append("chroma=" + ",".join(dom))
    if snap.onset:
        parts.append("onset")
    return f"Live desktop sound [t={max(0.0, rel_t):.2f}s]: " + " ".join(parts) if parts else None


class DesktopAudioRouter:
    """Non-cancelling `kind=3` desktop audio segmenter: speech ASR + non-speech + partial watches."""

    def __init__(
        self, *, sample_rate: int = 16000, speech_dbfs: float = -40.0, min_speech_bytes: int | None = None,
        silence_flush_chunks: int = 4, max_buffer_seconds: float = 6.0, av_clock: AVClock | None = None,
        non_speech: NonSpeechAnalyzer | None = None, audio_reflex: Any | None = None,
        speech_filter: SelectiveSpeechFilter | None = None, sound_note_interval_s: float = 0.5,
    ) -> None:
        self.sample_rate, self.speech_dbfs = max(8000, int(sample_rate)), float(speech_dbfs)
        self.min_speech_bytes = int(min_speech_bytes) if min_speech_bytes is not None else int(self.sample_rate * 2 * 0.25)
        self.silence_flush_chunks = max(1, int(silence_flush_chunks))
        self.max_buffer_bytes = int(self.sample_rate * 2 * max(1.0, float(max_buffer_seconds)))
        self.av_clock = av_clock or AVClock()
        self.non_speech = non_speech if non_speech is not None else NonSpeechAnalyzer(sample_rate=self.sample_rate, use_swift_f0=True, tagger=CEDAudioTagger(top_k=3))
        self.audio_reflex, self.speech_filter = audio_reflex, speech_filter or SelectiveSpeechFilter()
        self.sound_note_interval_s = max(0.15, float(sound_note_interval_s))
        self._buf, self._tag_buf = bytearray(), bytearray()
        self._tag_bytes_threshold = int(self.sample_rate * 2 * 0.45)
        self._in_speech, self._silence_chunks = False, 0
        self._onset_rel_s = self._onset_mono = self._last_flushed_onset_mono = self._base_ts = None
        self._last_sound_note_t = self._last_partial_watch_t = self._pending_correction_t = -1e9
        self._last_snap: NonSpeechSnapshot | None = None
        self._partial_asr, self._partial_action_cb = None, None
        self._pending_correction: tuple[str, float, float] | None = None

    def set_partial_watch_hook(self, asr: Any, emit_action_cb: Callable[[str, str, str], Any] | None) -> None:
        self._partial_asr, self._partial_action_cb = asr, emit_action_cb

    def reset(self) -> None:
        self._buf.clear(); self._tag_buf.clear(); self._in_speech, self._silence_chunks = False, 0
        self._onset_rel_s = self._onset_mono = self._last_flushed_onset_mono = self._base_ts = self._last_snap = self._pending_correction = None
        self._last_sound_note_t = self._last_partial_watch_t = self._pending_correction_t = -1e9

    def _rel_time(self, ts: float | None, span_t_mono: float) -> float:
        if ts is None:
            return max(0.0, span_t_mono - self.av_clock.epoch_mono)
        val = float(ts)
        if val <= 1e8:
            return max(0.0, val)
        if self._base_ts is None:
            self._base_ts = val
        return max(0.0, val - self._base_ts)

    def feed_pcm_24k(self, payload: bytes, *, ts: float | None = None) -> list[tuple[bytes, float | None]]:
        if not payload or (len(payload) % 2) != 0:
            return []
        pcm16k = resample_pcm16(payload, 24000, self.sample_rate)
        if not pcm16k:
            return []
        mono_now = now_mono()
        if self.audio_reflex is not None:
            try:
                self.audio_reflex.feed_audio(pcm16k, sr=self.sample_rate, t_mono=mono_now)
            except Exception as exc:
                print(f"[DESKTOP_AUDIO ERROR] audio_reflex.feed_audio failed: {exc}", flush=True)
        span = self.av_clock.span_from_chunk(len(pcm16k), self.sample_rate, source="desktop")
        rel_s, emitted = self._rel_time(ts, span.t_onset_mono), []
        if rms_dbfs(pcm16k) >= self.speech_dbfs:
            if not self._in_speech:
                self._in_speech, self._onset_rel_s, self._onset_mono = True, rel_s, mono_now
            self._silence_chunks = 0
            self._buf.extend(pcm16k)
            self._tag_buf.extend(pcm16k)
            if len(self._tag_buf) > self._tag_bytes_threshold * 2:
                self._tag_buf = self._tag_buf[-self._tag_bytes_threshold * 2 :]
        elif self._in_speech:
            self._silence_chunks += 1
            self._buf.extend(pcm16k)
            if self._silence_chunks >= self.silence_flush_chunks and (utter := self._flush()) is not None:
                emitted.append(utter)
        if len(self._buf) >= self.max_buffer_bytes and (utter := self._flush()) is not None:
            emitted.append(utter)
        return emitted

    async def _decode_pcm(self, pcm16k: bytes, asr: Any) -> tuple[str, dict[str, Any] | None]:
        recognizer = getattr(asr, "_recognizer", None)
        if recognizer is not None and hasattr(recognizer, "create_stream"):
            samples = np.frombuffer(pcm16k, dtype="<i2").astype(np.float32) / 32768.0
            return await asyncio.to_thread(decode_with_metadata, recognizer, samples, self.sample_rate)
        if asr is not None and hasattr(asr, "transcribe"):
            return str(getattr(await asr.transcribe(pcm16k, self.sample_rate), "text", "") or ""), None
        return "", None

    async def maybe_check_partial_watch(
        self, asr: Any | None = None, on_action: Callable[[str, str, str], Any] | None = None,
    ) -> list[tuple[str, str]]:
        """Run a throttled partial ASR decode while speech is active if any audio watch is armed."""
        reflex = self.audio_reflex
        if reflex is None or not hasattr(reflex, "has_audio_watches") or not reflex.has_audio_watches():
            return []
        min_bytes, now_t = int(self.sample_rate * 2 * _PARTIAL_MIN_SPEECH_S), now_mono()
        if not self._in_speech or len(self._buf) < min_bytes or (now_t - self._last_partial_watch_t) < _PARTIAL_CHECK_INTERVAL_S:
            return []
        use_asr, use_cb = (asr if asr is not None else self._partial_asr), (on_action if on_action is not None else self._partial_action_cb)
        if use_asr is None:
            return []
        self._last_partial_watch_t = now_t
        raw_text, _ = await self._decode_pcm(bytes(self._buf), use_asr)
        clean = " ".join(raw_text.split()).strip()
        if not clean:
            return []
        hits = list(reflex.eval_audio_watch(clean, t_mono=now_mono()))
        if use_cb is not None and getattr(reflex, "on_audio_watch_fire", None) != use_cb:
            for rule_id, action in hits:
                if inspect.isawaitable(res := use_cb(rule_id, action, clean)): await res
        return hits

    def _analyze_snap(self, pcm16k: bytes, *, rel_t: float) -> tuple[str | None, NonSpeechSnapshot | None]:
        mono_t = now_mono()
        if (mono_t - self._last_sound_note_t) < self.sound_note_interval_s:
            return None, self._last_snap
        snap = self.non_speech.analyze_hop(pcm16k, t_mono=mono_t, run_tagger=False)
        tagger = getattr(self.non_speech, "tagger", None)
        if tagger is not None and len(pcm16k) >= int(self.sample_rate * 2 * 0.25):
            try:
                wav = np.frombuffer(pcm16k, dtype="<i2").astype(np.float32) / 32768.0
                wav = np.pad(wav, (0, self.sample_rate - wav.size)) if wav.size < self.sample_rate else wav
                snap = NonSpeechSnapshot(
                    snap.t_mono, snap.f0_hz, snap.midi, snap.pitch_confidence, snap.pitch_backend,
                    snap.chroma, snap.onset, snap.spectral_flux, snap.bpm, snap.beat_phase,
                    tuple(tagger.tag(wav, self.sample_rate)), snap.analysis_ms,
                )
            except Exception as exc:
                print(f"[DESKTOP_AUDIO ERROR] tagger failed: {exc}", flush=True)
        self._last_snap = snap
        note = format_desktop_sound_note(snap, rel_t=rel_t)
        if note:
            self._last_sound_note_t = mono_t
        return note, snap

    def analyze_non_speech(self, pcm16k: bytes, *, rel_t: float) -> str | None:
        return self._analyze_snap(pcm16k, rel_t=rel_t)[0] if pcm16k else None
    def flush(self) -> tuple[bytes, float | None] | None:
        return self._flush()
    def _flush(self) -> tuple[bytes, float | None] | None:
        pcm, onset = bytes(self._buf), self._onset_rel_s
        self._last_flushed_onset_mono = self._onset_mono
        self._buf.clear(); self._in_speech, self._silence_chunks = False, 0
        self._onset_rel_s = self._onset_mono = None
        return (pcm, onset) if len(pcm) >= self.min_speech_bytes else None

    async def decode_and_push(
        self, pcm16k: bytes, *, onset_s: float | None, asr: Any, runtime: Any,
        frame: ScreenFrame | None, frame_ring: Any | None = None,
        emit_cb: Callable[..., Awaitable[Any]] | None = None, onset_mono: float | None = None,
    ) -> str | None:
        """Analyze desktop audio, stitch dangling self-corrections, and deliver stamped deictic strips."""
        if not pcm16k:
            return None
        now_t = now_mono()
        rel_t = float(onset_s) if onset_s is not None else max(0.0, now_t - self.av_clock.epoch_mono)
        ref_mono = onset_mono if onset_mono is not None else (self._onset_mono if self._onset_mono is not None else (self._last_flushed_onset_mono or now_t))
        try:
            sound_note, snap = await asyncio.to_thread(self._analyze_snap, pcm16k, rel_t=rel_t)
            raw_text, metadata = await self._decode_pcm(pcm16k, asr)
            clean = normalize_asr_homophones(" ".join(raw_text.split()).strip())
            if clean and not is_asr_filler_hallucination(clean, snap):
                if self._pending_correction is not None and (now_t - self._pending_correction_t) <= _STITCH_WINDOW_S:
                    p_text, p_rel, p_mono = self._pending_correction
                    clean, rel_t, ref_mono, self._pending_correction = f"{p_text} {clean}".strip(), p_rel, p_mono, None
                elif is_dangling_self_correction(clean):
                    self._pending_correction, self._pending_correction_t = (clean, rel_t, ref_mono), now_t
                else:
                    self._pending_correction = None
                intent_res = self.speech_filter.classify(clean)
                if self.audio_reflex is not None and hasattr(self.audio_reflex, "has_audio_watches") and self.audio_reflex.has_audio_watches():
                    self.audio_reflex.eval_audio_watch(clean, t_mono=now_t)
                note = format_desktop_audio_note(clean, onset_s=rel_t, metadata=metadata)
                if (intent_tag := format_intent_tag(intent_res)):
                    note = f"{note} {intent_tag}"
                if sound_note:
                    note = f"{note} ({sound_note.split(': ', 1)[1] if ': ' in sound_note else sound_note})"
                if contains_deictic_cue(clean) and (deictic := build_deictic_contact_sheet(frame_ring, ref_mono)):
                    note = f"{note} [frames={','.join(lbl for _, lbl in deictic)}]"
                    if hasattr(runtime, "push_deictic_frames") and callable(runtime.push_deictic_frames):
                        runtime.push_deictic_frames(deictic)
                    else:
                        for df, _ in deictic:
                            runtime.push_live_stream_update(frame=df)
                if _has_forward_deictic(clean) and frame_ring is not None and hasattr(runtime, "push_deictic_frames") and callable(runtime.push_deictic_frames):
                    async def _followup(r=runtime, fr=frame_ring, om=ref_mono) -> None:
                        await asyncio.sleep(2.3)
                        if (sheet := build_deictic_contact_sheet(fr, om, pre_s=2.0, post_s=2.6)):
                            r.push_deictic_frames(sheet)
                    try:
                        asyncio.get_running_loop().create_task(_followup())
                    except RuntimeError:
                        pass
                print(f"[DESKTOP_AUDIO] {note}", flush=True)
                runtime.push_live_stream_update(speech=note, frame=frame)
                if emit_cb is not None:
                    await emit_cb("live.desktop_audio", text=clean, note=note, onset_s=rel_t, audio_kind="speech", intent=intent_res.intent.value)
                return note
            if sound_note:
                print(f"[DESKTOP_AUDIO] {sound_note}", flush=True)
                runtime.push_live_stream_update(speech=sound_note, frame=frame)
                if emit_cb is not None:
                    await emit_cb("live.desktop_audio", text=sound_note, note=sound_note, onset_s=rel_t, audio_kind="sound")
                return sound_note
            return None
        except Exception as exc:
            print(f"[DESKTOP_AUDIO ERROR] decode_and_push failed: {exc}", flush=True)
            return None
