"""Session audio routing: selective user mic filtering (kind=2) and non-cancelling desktop audio (kind=3)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import numpy as np

from ..audio.asr_timestamps import decode_with_metadata
from ..audio.av_clock import AVClock, now_mono
from ..audio.vad import rms_dbfs
from ..perception.intent_filter import IntentResult, SelectiveSpeechFilter, SpeechIntent
from ..types import ScreenFrame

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
    x_old = np.linspace(0.0, 1.0, num=n_src, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    out = np.interp(x_new, x_old, samples)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes()


@dataclass(frozen=True)
class MicTranscriptAction:
    """Routing decision for a finalized user microphone transcript (`kind=2`)."""

    action: str  # "start_task" | "stop_task" | "inject_stream" | "ignore"
    intent: IntentResult
    text: str


def classify_user_mic_transcript(
    transcript: str,
    *,
    task_active: bool,
    speech_filter: SelectiveSpeechFilter | None = None,
) -> MicTranscriptAction:
    """Filter finalized mic speech so non-command chatter never cancels an active task."""
    clean = (transcript or "").strip()
    flt = speech_filter or SelectiveSpeechFilter()
    res = flt.classify(clean)
    if not task_active:
        return MicTranscriptAction(action="start_task", intent=res, text=clean)
    if res.intent == SpeechIntent.DIRECT_STOP:
        return MicTranscriptAction(action="stop_task", intent=res, text=clean)
    if res.intent == SpeechIntent.SELF_CORRECTION:
        revised = (res.revised_text or clean).strip()
        return MicTranscriptAction(action="inject_stream", intent=res, text=revised)
    if res.intent in _NON_CANCEL_INTENTS:
        return MicTranscriptAction(action="ignore", intent=res, text=clean)
    if res.intent == SpeechIntent.NEW_COMMAND:
        return MicTranscriptAction(action="start_task", intent=res, text=clean)
    return MicTranscriptAction(action="ignore", intent=res, text=clean)


def format_desktop_audio_note(
    text: str,
    *,
    onset_s: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Format a timestamped `Live desktop audio:` note for the runtime stream."""
    clean = " ".join((text or "").split()).strip()
    ts_val = onset_s
    if metadata:
        words = metadata.get("words") or []
        if words and hasattr(words[0], "start_s") and ts_val is None:
            ts_val = float(words[0].start_s)
    if ts_val is not None:
        return f"Live desktop audio [t={ts_val:.2f}s]: {clean}"
    return f"Live desktop audio: {clean}"


class DesktopAudioRouter:
    """Non-cancelling `kind=3` desktop/environment audio segmenter and ASR-to-stream feeder."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        speech_dbfs: float = -40.0,
        min_speech_bytes: int | None = None,
        silence_flush_chunks: int = 4,
        max_buffer_seconds: float = 6.0,
        av_clock: AVClock | None = None,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.speech_dbfs = float(speech_dbfs)
        self.min_speech_bytes = (
            int(min_speech_bytes)
            if min_speech_bytes is not None
            else int(self.sample_rate * 2 * 0.25)
        )
        self.silence_flush_chunks = max(1, int(silence_flush_chunks))
        self.max_buffer_bytes = int(self.sample_rate * 2 * max(1.0, float(max_buffer_seconds)))
        self.av_clock = av_clock or AVClock()
        self._buf = bytearray()
        self._in_speech = False
        self._silence_chunks = 0
        self._onset_mono: float | None = None
        self._base_ts: float | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._in_speech = False
        self._silence_chunks = 0
        self._onset_mono = None
        self._base_ts = None

    def feed_pcm_24k(self, payload: bytes, *, ts: float | None = None) -> list[tuple[bytes, float | None]]:
        """Ingest 24 kHz mono PCM16 (`kind=3`) and return `(pcm16k, onset_s)` utterances."""
        if not payload or (len(payload) % 2) != 0:
            return []
        pcm16k = resample_pcm16(payload, 24000, self.sample_rate)
        if not pcm16k:
            return []
        chunk_db = rms_dbfs(pcm16k)
        span = self.av_clock.span_from_chunk(len(pcm16k), self.sample_rate, source="desktop")
        if self._base_ts is None and ts is not None:
            self._base_ts = float(ts)
        emitted: list[tuple[bytes, float | None]] = []

        if chunk_db >= self.speech_dbfs:
            if not self._in_speech:
                self._in_speech = True
                self._onset_mono = float(ts) if ts is not None else span.t_onset_mono
            self._silence_chunks = 0
            self._buf.extend(pcm16k)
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

    def flush(self) -> tuple[bytes, float | None] | None:
        """Force-flush any buffered desktop speech segment."""
        return self._flush()

    def _flush(self) -> tuple[bytes, float | None] | None:
        pcm = bytes(self._buf)
        onset = self._onset_mono
        self._buf.clear()
        self._in_speech = False
        self._silence_chunks = 0
        self._onset_mono = None
        if len(pcm) < self.min_speech_bytes:
            return None
        return pcm, onset

    async def decode_and_push(
        self,
        pcm16k: bytes,
        *,
        onset_s: float | None,
        asr: Any,
        runtime: Any,
        frame: ScreenFrame | None,
        emit_cb: Callable[..., Awaitable[Any]] | None = None,
    ) -> str | None:
        """Transcribe desktop audio and inject into runtime live stream without cancelling."""
        if not pcm16k:
            return None
        metadata: dict[str, Any] | None = None
        raw_text = ""
        recognizer = getattr(asr, "_recognizer", None)
        if recognizer is not None and hasattr(recognizer, "create_stream"):
            samples = np.frombuffer(pcm16k, dtype="<i2").astype(np.float32) / 32768.0
            raw_text, metadata = await asyncio.to_thread(
                decode_with_metadata, recognizer, samples, self.sample_rate
            )
        else:
            asr_ev = await asr.transcribe(pcm16k, self.sample_rate)
            raw_text = str(getattr(asr_ev, "text", "") or "")

        clean = " ".join(raw_text.split()).strip()
        if not clean:
            return None
        note = format_desktop_audio_note(
            clean,
            onset_s=onset_s if onset_s is not None else now_mono() - self.av_clock.epoch_mono,
            metadata=metadata,
        )
        runtime.push_live_stream_update(speech=note, frame=frame)
        if emit_cb is not None:
            await emit_cb("live.desktop_audio", text=clean, note=note, onset_s=onset_s)
        return note
