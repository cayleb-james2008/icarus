"""Wave 6 tests: monotonic deictic alignment, SelectiveSpeechFilter, streaming reflex, direct WS dispatch."""
from __future__ import annotations

import asyncio
import io
import math
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from skydive_agent.actions.reflex_parser import contains_deictic_cue, parse_reflex_command_line
from skydive_agent.agent.reflex_bridge import ReflexBridge
from skydive_agent.api.session_audio import (
    DesktopAudioRouter,
    format_desktop_sound_note,
    is_asr_filler_hallucination,
)
from skydive_agent.api.session_frames import FrameIngestionBuffer
from skydive_agent.audio.av_clock import now_mono
from skydive_agent.audio.non_speech import AudioTag, NonSpeechSnapshot
from skydive_agent.perception.frame_ring import FrameRingBuffer
from skydive_agent.perception.object_tracker import TrackedObject, VisualTracker
from skydive_agent.perception.visual_trigger import VisualTriggerEngine
from skydive_agent.types import ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int] = (20, 40, 60), size: tuple[int, int] = (160, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _sine_pcm16(freq_hz: float, duration_s: float = 0.02, sr: int = 24000, amp: float = 0.6) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    return np.clip(sig * 32767.0, -32768, 32767).astype("<i2").tobytes()


def test_deictic_cue_expansion_and_monotonic_onset_window() -> None:
    for word in ("that", "this", "previous", "last", "here", "now", "one"):
        assert contains_deictic_cue(f"click the {word} item"), f"missing deictic cue: {word}"
    assert not contains_deictic_cue("open calculator")

    ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=10.0, max_frames=64)
    t_now = now_mono()
    for i, dt in enumerate((-0.70, -0.40, -0.10, +0.05)):
        ring.push(ScreenFrame(jpeg_bytes=_jpeg_bytes(), width=160, height=120, seq=i + 1), t_mono=t_now + dt)

    router = DesktopAudioRouter(sample_rate=16000, speech_dbfs=-45.0, min_speech_bytes=800, silence_flush_chunks=1)
    assert router.feed_pcm_24k(_sine_pcm16(440.0, duration_s=0.30, sr=24000), ts=1_700_000_000.0) == []
    emitted = router.feed_pcm_24k(bytes(24000 * 2 // 20), ts=1_700_000_000.35)
    assert len(emitted) == 1
    pcm16k, rel_onset = emitted[0]
    assert rel_onset is not None and 0.0 <= rel_onset < 1.0
    assert router._last_flushed_onset_mono is not None
    assert abs(router._last_flushed_onset_mono - t_now) < 0.5

    pushed_frames: list[ScreenFrame] = []
    notes: list[str] = []
    rt = SimpleNamespace(
        push_live_stream_update=lambda speech=None, frame=None: (
            notes.append(speech) if speech else None,
            pushed_frames.append(frame) if frame is not None else None,
        )
    )
    fake_asr = SimpleNamespace(_recognizer=None, transcribe=lambda b, sr: asyncio.sleep(0, result=SimpleNamespace(text="pick the previous one")))

    out = asyncio.run(
        router.decode_and_push(pcm16k, onset_s=rel_onset, asr=fake_asr, runtime=rt, frame=None, frame_ring=ring)
    )
    assert out is not None and "[frames=" in out
    assert len(pushed_frames) > 0, "deictic onset window must return aligned frames"


def test_selective_speech_filter_annotates_desktop_speech() -> None:
    router = DesktopAudioRouter(sample_rate=16000, sound_note_interval_s=10.0)
    router._last_sound_note_t = now_mono()
    cases = [
        ("Nova, stop now", "[intent=direct_stop addressee=Nova -> STOP NOW]"),
        ("don't stop the music", "[intent=negated_stop -> KEEP GOING, DO NOT STOP]"),
        ('he said "stop everything"', "[intent=quoted_speech -> IGNORE, DO NOT STOP]"),
        ("Sam, grab the coffee", "[intent=other_addressee addressee=Sam -> IGNORE, DO NOT STOP]"),
        ("go left, no wait go right", '[intent=self_correction revised="go right"]'),
    ]
    for transcript, expected_tag in cases:
        notes: list[str] = []
        rt = SimpleNamespace(push_live_stream_update=lambda speech=None, frame=None: notes.append(speech) if speech else None)
        fake_asr = SimpleNamespace(_recognizer=None, transcribe=lambda b, sr, _t=transcript: asyncio.sleep(0, result=SimpleNamespace(text=_t)))
        out = asyncio.run(router.decode_and_push(_sine_pcm16(220.0, 0.1, sr=16000), onset_s=1.0, asr=fake_asr, runtime=rt, frame=None))
        assert out is not None and expected_tag in out, f"expected {expected_tag!r} in {out!r}"


def test_suppresses_asr_filler_hallucinations_on_music_and_emits_chroma() -> None:
    music_snap = NonSpeechSnapshot(
        t_mono=1.0, f0_hz=523.0, midi=72.0, pitch_confidence=0.92, pitch_backend="test",
        chroma=(0.95, 0.0, 0.0, 0.0, 0.70, 0.0, 0.0, 0.80, 0.0, 0.0, 0.0, 0.0),
        onset=True, spectral_flux=1.0, bpm=128.0, beat_phase=0.2,
        tags=(AudioTag("Music", 137, 0.88), AudioTag("Speech", 0, 0.08)),
    )
    assert is_asr_filler_hallucination("oh.", music_snap) is True
    assert is_asr_filler_hallucination("?", music_snap) is True
    assert is_asr_filler_hallucination("hmm", music_snap) is True
    assert is_asr_filler_hallucination("click the submit button", music_snap) is False

    speech_snap = NonSpeechSnapshot(
        t_mono=1.0, f0_hz=0.0, midi=0.0, pitch_confidence=0.0, pitch_backend="test",
        chroma=tuple([0.0] * 12), onset=False, spectral_flux=0.1, bpm=0.0, beat_phase=0.0,
        tags=(AudioTag("Music", 137, 0.45), AudioTag("Speech", 0, 0.50)),
    )
    assert is_asr_filler_hallucination("oh.", speech_snap) is False

    sound_note = format_desktop_sound_note(music_snap, rel_t=0.5)
    assert sound_note is not None and "pitch=523Hz(C5)" in sound_note and "bpm=128" in sound_note and "chroma=C,G,E" in sound_note

    class _FakeAnalyzer:
        tagger = None

        def analyze_hop(self, pcm, t_mono=0.0, run_tagger=False):
            return music_snap

    router = DesktopAudioRouter(sample_rate=16000, non_speech=_FakeAnalyzer(), sound_note_interval_s=0.1)
    notes: list[str] = []
    rt = SimpleNamespace(push_live_stream_update=lambda speech=None, frame=None: notes.append(speech) if speech else None)
    fake_asr = SimpleNamespace(_recognizer=None, transcribe=lambda b, sr: asyncio.sleep(0, result=SimpleNamespace(text="oh.")))
    out = asyncio.run(router.decode_and_push(_sine_pcm16(523.0, 0.3, sr=16000), onset_s=0.5, asr=fake_asr, runtime=rt, frame=None))
    assert out is not None and out.startswith("Live desktop sound") and "oh." not in out


def test_streaming_20ms_audio_reflex_feeds_without_silence_flush() -> None:
    fed_calls: list[tuple[int, int, float | None]] = []

    class _FakeAudioReflex:
        def feed_audio(self, pcm: bytes, sr: int = 16000, t_mono: float | None = None):
            fed_calls.append((len(pcm), sr, t_mono))
            return []

    router = DesktopAudioRouter(sample_rate=16000, audio_reflex=_FakeAudioReflex(), silence_flush_chunks=10)
    chunk_20ms = _sine_pcm16(440.0, duration_s=0.02, sr=24000, amp=0.6)
    for _ in range(3):
        assert router.feed_pcm_24k(chunk_20ms) == []  # NO silence flush yet!
    assert len(fed_calls) == 3
    assert all(sr == 16000 and t is not None for _, sr, t in fed_calls)


def test_direct_acting_watch_cue_hold_track_and_rhythm_follow() -> None:
    parsed_hold = parse_reflex_command_line("hold_track x=100 y=200 id=t1")
    parsed_stop = parse_reflex_command_line("track_stop id=t1")
    assert parsed_hold is not None and parsed_hold.verb == "hold_track"
    assert parsed_stop is not None and parsed_stop.verb == "track_stop"

    dispatched: list[str] = []
    triggers = VisualTriggerEngine()
    tracker = VisualTracker()

    class _FakeRhythmReflex:
        def __init__(self) -> None:
            self.on_match = None
            self.on_key_trigger = None
            self.rhythm_active = False
            self.registered: dict[str, object] = {}

        def register_melody(self, name, payload, **kw):
            self.registered[name] = payload

        def start_rhythm(self, key_or_cb, bpm=None, phase_offset_ms=0.0):
            self.rhythm_active = True
            if callable(key_or_cb):
                key_or_cb(0, now_mono())
            elif self.on_key_trigger is not None:
                self.on_key_trigger(key_or_cb, 0, now_mono())

        def stop_rhythm(self):
            self.rhythm_active = False

    ar = _FakeRhythmReflex()
    bridge = ReflexBridge(tracker=tracker, triggers=triggers, audio_reflex=ar, fast_action_cb=dispatched.append)

    # 1. watch_cue with action="..."
    rb_cue = bridge.dispatch_line('watch_cue color_flash threshold=20 cooldown_s=0 action="press space"')
    assert rb_cue.ok
    buf = FrameIngestionBuffer()
    rt = SimpleNamespace(push_live_stream_update=lambda speech=None, frame=None: None)
    buf.ingest_jpeg(_jpeg_bytes((10, 10, 10)), seq=1, t_mono=1.0, tracker=tracker, triggers=triggers, runtime=rt, reflex_bridge=bridge)
    buf.ingest_jpeg(_jpeg_bytes((250, 250, 250)), seq=2, t_mono=1.1, tracker=tracker, triggers=triggers, runtime=rt, reflex_bridge=bridge)
    assert "press space" in dispatched

    # 2. hold_track -> mouse_down, throttled move >= 6 px, track_stop -> mouse_up
    rb_hold = bridge.dispatch_line("hold_track x=100 y=200 id=t1")
    assert rb_hold.ok and "mouse_down 100 200" in dispatched
    assert bridge.on_tracked_update([TrackedObject("t1", "", 103.0, 202.0, 40.0, 40.0, 0.0, 0.0, 1.0, False, 1.0)]) == []
    moved = bridge.on_tracked_update([TrackedObject("t1", "", 112.0, 200.0, 40.0, 40.0, 0.0, 0.0, 1.0, False, 1.1)])
    assert moved == ["move 112 200"] and "move 112 200" in dispatched
    rb_stop = bridge.dispatch_line("track_stop id=t1")
    assert rb_stop.ok and "mouse_up 112 200" in dispatched

    # 3. audio_match with action="..."
    rb_mel = bridge.dispatch("audio_match", {"name": "ding", "contour_or_pcm": [60, 64, 67], "action": "press enter"})
    assert rb_mel.ok
    ar.on_match(SimpleNamespace(name="ding"))
    assert "press enter" in dispatched

    # 4. rhythm_follow with action="..."
    rb_rhy = bridge.dispatch_line('rhythm_follow bpm=120 action="press j"')
    assert rb_rhy.ok and "press j" in dispatched
