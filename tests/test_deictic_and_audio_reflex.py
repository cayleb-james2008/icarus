"""Tests for deictic strip builder, self-correction stitching, partial-ASR watch, and chroma capture."""
from __future__ import annotations

import asyncio
import io
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from skydive_agent.api.session_audio import DesktopAudioRouter
from skydive_agent.audio.av_clock import now_mono
from skydive_agent.audio.non_speech import NonSpeechAnalyzer
from skydive_agent.perception.audio_reflex import AudioReflexEngine
from skydive_agent.perception.deictic_strip import build_deictic_strip
from skydive_agent.perception.frame_ring import FrameRingBuffer
from skydive_agent.perception.intent_filter import is_dangling_self_correction
from skydive_agent.types import ScreenFrame


def _make_frame(rgb: tuple[int, int, int], *, width: int = 320, height: int = 180, seq: int = 0) -> ScreenFrame:
    img = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return ScreenFrame(jpeg_bytes=buf.getvalue(), width=width, height=height, seq=seq, ts=time.time())


def _synth_poly_progression(chords: list[list[int]], *, sr: int = 16000, dur_s: float = 0.28, gap_s: float = 0.04) -> np.ndarray:
    parts: list[np.ndarray] = []
    gap = np.zeros(int(sr * gap_s), dtype=np.float32)
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.hanning(n).astype(np.float32)
    for chord in chords:
        wave = np.zeros(n, dtype=np.float32)
        for m in chord:
            freq = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
            wave += np.sin(2.0 * np.pi * freq * t)
        wave = 0.6 * (wave / max(1, len(chord))) * env
        parts.extend([wave.astype(np.float32), gap])
    return np.concatenate(parts)


def _synth_mono_melody(midi_notes: list[int], *, sr: int = 16000, dur_s: float = 0.20, gap_s: float = 0.05) -> np.ndarray:
    return _synth_poly_progression([[m] for m in midi_notes], sr=sr, dur_s=dur_s, gap_s=gap_s)


def _pcm16k_loud(duration_s: float = 0.5, sr: int = 16000, freq_hz: float = 300.0) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    wav = 0.35 * np.sin(2.0 * np.pi * freq_hz * t)
    return np.clip(wav * 32767.0, -32768, 32767).astype("<i2").tobytes()


class _FakeASR:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.calls = 0

    async def transcribe(self, _pcm: bytes, _sr: int) -> SimpleNamespace:
        txt = self._texts[min(self.calls, len(self._texts) - 1)]
        self.calls += 1
        return SimpleNamespace(text=txt)


class _FakeRuntime:
    def __init__(self, *, support_deictic_push: bool = True) -> None:
        self.deictic_calls: list[list[tuple[ScreenFrame, str]]] = []
        self.stream_updates: list[dict[str, object]] = []
        if not support_deictic_push:
            self.push_deictic_frames = None  # type: ignore[assignment]

    def push_deictic_frames(self, items: list[tuple[ScreenFrame, str]]) -> None:
        self.deictic_calls.append(list(items))

    def push_live_stream_update(self, *, speech: str | None = None, frame: ScreenFrame | None = None) -> None:
        self.stream_updates.append({"speech": speech, "frame": frame})


class _LegacyRuntime:
    def __init__(self) -> None:
        self.stream_updates: list[dict[str, object]] = []

    def push_live_stream_update(self, *, speech: str | None = None, frame: ScreenFrame | None = None) -> None:
        self.stream_updates.append({"speech": speech, "frame": frame})


def test_deictic_strip_dedup_prioritizes_onset_and_stamps_badges() -> None:
    ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=10.0, max_frames=200)
    onset = 100.0
    # Populate [onset - 4.0, onset + 0.25] with duplicates + 4 distinct colors
    ring.push(_make_frame((20, 20, 20), seq=1), t_mono=onset - 3.6)
    ring.push(_make_frame((21, 20, 20), seq=2), t_mono=onset - 3.2)  # near-identical dup
    ring.push(_make_frame((220, 30, 30), seq=3), t_mono=onset - 2.4)
    ring.push(_make_frame((221, 30, 30), seq=4), t_mono=onset - 2.0)  # dup
    ring.push(_make_frame((30, 200, 40), seq=5), t_mono=onset - 1.2)
    ring.push(_make_frame((40, 80, 230), seq=6), t_mono=onset - 0.5)
    ring.push(_make_frame((240, 220, 40), seq=7), t_mono=onset + 0.01)  # closest to onset
    ring.push(_make_frame((240, 220, 40), seq=8), t_mono=onset + 0.20)  # dup after onset

    strip = build_deictic_strip(ring, onset)
    assert 1 <= len(strip) <= 4
    assert strip[-1][1] == "ONSET 0.0s"
    assert strip[-1][0].seq == 7
    assert any(lbl.startswith("-") for _, lbl in strip[:-1])

    # Stamped JPEG must differ from original raw JPEG in top-left badge region
    raw_onset = np.asarray(Image.open(io.BytesIO(_make_frame((240, 220, 40)).jpeg_bytes)).convert("RGB"))
    stamped_onset = np.asarray(Image.open(io.BytesIO(strip[-1][0].jpeg_bytes)).convert("RGB"))
    assert float(np.mean(np.abs(stamped_onset[:40, :120].astype(np.float32) - raw_onset[:40, :120].astype(np.float32)))) > 25.0

    # Static window collapses to a single onset frame
    static_ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=10.0, max_frames=50)
    for dt in (-3.0, -2.0, -1.0, 0.0):
        static_ring.push(_make_frame((100, 100, 100)), t_mono=onset + dt)
    static_strip = build_deictic_strip(static_ring, onset)
    assert len(static_strip) == 1
    assert static_strip[0][1] == "ONSET 0.0s"


def test_dangling_self_correction_detection_and_stitching_preserves_onset() -> None:
    assert is_dangling_self_correction("click that, no actually")
    assert is_dangling_self_correction("open chrome — wait no...")
    assert is_dangling_self_correction("never mind")
    assert is_dangling_self_correction("scratch that.")
    assert is_dangling_self_correction("click red, actually,")
    assert not is_dangling_self_correction("no wait, click blue")
    assert not is_dangling_self_correction("that's fine actually")
    assert not is_dangling_self_correction("click the submit button")

    ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=10.0, max_frames=100)
    t_orig = now_mono() - 0.8
    ring.push(_make_frame((220, 20, 20), seq=10), t_mono=t_orig - 2.0)
    ring.push(_make_frame((20, 220, 20), seq=11), t_mono=t_orig)
    ring.push(_make_frame((20, 20, 220), seq=12), t_mono=t_orig + 0.8)

    router = DesktopAudioRouter(non_speech=NonSpeechAnalyzer(use_swift_f0=False, tagger=None))
    asr = _FakeASR(["click that, no actually", "the blue button"])
    rt = _FakeRuntime()
    pcm = _pcm16k_loud(0.35)

    note1 = asyncio.run(router.decode_and_push(pcm, onset_s=1.0, asr=asr, runtime=rt, frame=None, frame_ring=ring, onset_mono=t_orig))
    assert note1 is not None
    assert len(rt.deictic_calls) == 1
    assert rt.deictic_calls[0][-1][0].seq == 11

    # Second utterance within 2.2s merges and retains original onset_mono (seq=11, t=1.00s)
    note2 = asyncio.run(router.decode_and_push(pcm, onset_s=2.0, asr=asr, runtime=rt, frame=None, frame_ring=ring, onset_mono=t_orig + 0.8))
    assert note2 is not None
    assert "t=1.00s" in note2
    assert "intent=self_correction" in note2
    assert 'revised="the blue button"' in note2
    assert len(rt.deictic_calls) == 2
    assert rt.deictic_calls[1][-1][0].seq == 11

    # Legacy runtime without push_deictic_frames falls back to push_live_stream_update(frame=df)
    legacy = _LegacyRuntime()
    asyncio.run(router.decode_and_push(pcm, onset_s=3.0, asr=_FakeASR(["look at that"]), runtime=legacy, frame=None, frame_ring=ring, onset_mono=t_orig))
    assert any(u["frame"] is not None for u in legacy.stream_updates)


def test_audio_watch_safety_cooldown_partial_asr_and_auto_repeat_pause() -> None:
    fired: list[tuple[str, str, str]] = []
    engine = AudioReflexEngine(
        analyzer=NonSpeechAnalyzer(use_swift_f0=False),
        on_audio_watch_fire=lambda rid, act, txt: fired.append((rid, act, txt)),
    )
    engine.register_audio_watch("stop_rule", intent="direct_stop", action="pause_now", addressee="icarus", cooldown_s=1.5)
    assert engine.has_audio_watches()

    # Safety: negation, quote, wrong addressee must NEVER fire
    assert engine.eval_audio_watch("Icarus, don't stop", t_mono=10.0) == []
    assert engine.eval_audio_watch('he said "Icarus, stop"', t_mono=10.5) == []
    assert engine.eval_audio_watch("Sam, stop!", t_mono=11.0) == []
    assert fired == []

    # Start auto-repeat, verify direct_stop fires and pauses auto-repeat + enforces cooldown
    ticks: list[float] = []
    engine.start_auto_repeat(lambda _idx, ts: ticks.append(ts), interval_ms=50.0, pause_s_on_stop=1.0)
    time.sleep(0.14)
    before_pause = len(ticks)
    assert before_pause >= 2

    hits = engine.eval_audio_watch("Icarus, stop!", t_mono=12.0)
    assert hits == [("stop_rule", "pause_now")]
    assert engine.eval_audio_watch("Icarus, stop!", t_mono=12.8) == []  # cooldown prevents double-fire
    time.sleep(0.16)
    assert len(ticks) == before_pause  # paused!
    engine.stop_auto_repeat()
    assert not engine.auto_repeat_active

    # Router partial-ASR watch hook fires after >= 350ms speech and throttles every 240ms
    engine.clear_audio_watches()
    engine.register_audio_watch("any_stop", intent="direct_stop", action="halt", cooldown_s=1.5)
    router = DesktopAudioRouter(
        non_speech=NonSpeechAnalyzer(use_swift_f0=False, tagger=None),
        audio_reflex=engine,
    )
    hook_hits: list[tuple[str, str, str]] = []
    asr = _FakeASR(["stop right now"])
    router.set_partial_watch_hook(asr, lambda rid, act, txt: hook_hits.append((rid, act, txt)))
    # Feed 400ms of 24kHz PCM16 speech
    pcm24 = _pcm16k_loud(0.40, sr=24000)
    router.feed_pcm_24k(pcm24, ts=1.0)
    assert asyncio.run(router.maybe_check_partial_watch()) == [("any_stop", "halt")]
    assert hook_hits == [("any_stop", "halt", "stop right now")]
    assert asr.calls == 1
    # Immediate second check is throttled by 240ms interval
    assert asyncio.run(router.maybe_check_partial_watch()) == []
    assert asr.calls == 1

    engine.clear_all()
    assert not engine.has_audio_watches()


def test_capture_melody_matches_monophonic_and_polyphonic_transposed() -> None:
    sr = 16000
    # Polyphonic chord progression (C major -> F major -> G major -> C major)
    chords = [[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]]
    engine_poly = AudioReflexEngine(analyzer=NonSpeechAnalyzer(sample_rate=sr, use_swift_f0=False))
    ref_poly = _synth_poly_progression(chords, sr=sr)
    engine_poly.feed_audio(ref_poly, sr=sr, t_mono=0.0)
    cap = engine_poly.capture_melody("prog", seconds=2.0, threshold=0.78, cooldown_s=0.5)
    assert cap["chroma_frames"] >= 6

    # Transposed up by +3 semitones should still match via chroma matrix
    trans_poly = _synth_poly_progression([[n + 3 for n in ch] for ch in chords], sr=sr)
    events = engine_poly.feed_audio(trans_poly, sr=sr, t_mono=10.0)
    assert events and events[0].name == "prog" and events[0].similarity >= 0.78

    # Monophonic melody capture also matches transposed query
    notes = [60, 62, 64, 67, 64]
    engine_mono = AudioReflexEngine(analyzer=NonSpeechAnalyzer(sample_rate=sr, use_swift_f0=False))
    engine_mono.feed_audio(_synth_mono_melody(notes, sr=sr), sr=sr, t_mono=0.0)
    cap_mono = engine_mono.capture_melody("lead", seconds=2.0, threshold=0.78, cooldown_s=0.5)
    assert len(cap_mono["notes"]) >= 4
    mono_events = engine_mono.feed_audio(_synth_mono_melody([n + 5 for n in notes], sr=sr), sr=sr, t_mono=10.0)
    assert mono_events and mono_events[0].name == "lead" and mono_events[0].similarity >= 0.78
