"""Tests and benchmarks for Tier 0.5 audio reflex coprocessor and selective speech filter."""
from __future__ import annotations

import time
import numpy as np
import pytest

from skydive_agent.audio.av_clock import AVClock, now_mono
from skydive_agent.audio.non_speech import NonSpeechAnalyzer
from skydive_agent.perception.audio_reflex import AudioReflexEngine
from skydive_agent.perception.frame_ring import FrameRingBuffer
from skydive_agent.perception.intent_filter import SelectiveSpeechFilter, SpeechIntent


def _synth_melody(midi_notes: list[int], *, sr: int = 16000, note_dur_s: float = 0.18, gap_s: float = 0.04) -> np.ndarray:
    parts: list[np.ndarray] = []
    gap = np.zeros(int(sr * gap_s), dtype=np.float32)
    n_note = int(sr * note_dur_s)
    t = np.arange(n_note, dtype=np.float32) / float(sr)
    env = np.hanning(n_note).astype(np.float32)
    for m in midi_notes:
        freq = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
        wave = 0.55 * np.sin(2.0 * np.pi * freq * t) * env
        parts.append(wave.astype(np.float32))
        parts.append(gap)
    return np.concatenate(parts)


ADVERSARIAL_CASES: list[tuple[str, SpeechIntent, bool]] = [
    # Direct stops (must cancel)
    ("Icarus, stop!", SpeechIntent.DIRECT_STOP, True),
    ("stop right now", SpeechIntent.DIRECT_STOP, True),
    ("please stop printing", SpeechIntent.DIRECT_STOP, True),
    ("Hey Nova, pause", SpeechIntent.DIRECT_STOP, True),
    ("cancel that", SpeechIntent.DIRECT_STOP, True),
    ("halt immediately", SpeechIntent.DIRECT_STOP, True),
    ("Stop!", SpeechIntent.DIRECT_STOP, True),
    ("skydive abort", SpeechIntent.DIRECT_STOP, True),
    ("hold on, stop", SpeechIntent.DIRECT_STOP, True),
    # Negated stops (must NOT cancel)
    ("don't stop", SpeechIntent.NEGATED_STOP, False),
    ("do not stop, keep going", SpeechIntent.NEGATED_STOP, False),
    ("never stop", SpeechIntent.NEGATED_STOP, False),
    ("Icarus, don't pause yet", SpeechIntent.NEGATED_STOP, False),
    ("no need to cancel", SpeechIntent.NEGATED_STOP, False),
    ("please do not abort", SpeechIntent.NEGATED_STOP, False),
    # Quoted / reported speech (must NOT cancel)
    ("he said stop", SpeechIntent.QUOTED_SPEECH, False),
    ("she told me to say stop", SpeechIntent.QUOTED_SPEECH, False),
    ('the word "stop"', SpeechIntent.QUOTED_SPEECH, False),
    ("they shouted halt in the hallway", SpeechIntent.QUOTED_SPEECH, False),
    ('I just read "cancel everything" on the poster', SpeechIntent.QUOTED_SPEECH, False),
    ("if I say pause during the demo", SpeechIntent.QUOTED_SPEECH, False),
    # Other addressees (must NOT cancel)
    ("Sam, stop!", SpeechIntent.OTHER_ADDRESSEE, False),
    ("Alex, please wait", SpeechIntent.OTHER_ADDRESSEE, False),
    ("Hey Jordan, cancel that", SpeechIntent.OTHER_ADDRESSEE, False),
    ("Stop, Bob!", SpeechIntent.OTHER_ADDRESSEE, False),
    # Self-corrections (must NOT cancel, must inject revised_text)
    ("click red — no, wait, the blue one", SpeechIntent.SELF_CORRECTION, False),
    ("actually, switch to dark mode", SpeechIntent.SELF_CORRECTION, False),
    ("open safari, sorry I mean firefox", SpeechIntent.SELF_CORRECTION, False),
    # New commands (must NOT cancel, must inject)
    ("Nova, open settings", SpeechIntent.NEW_COMMAND, False),
    ("click the submit button", SpeechIntent.NEW_COMMAND, False),
    ("Icarus, scroll down", SpeechIntent.NEW_COMMAND, False),
    # Background chatter (must NOT cancel, must NOT inject)
    ("the weather is really nice today", SpeechIntent.BACKGROUND_CHATTER, False),
    ("the bus stop is on fifth street", SpeechIntent.BACKGROUND_CHATTER, False),
    ("we should grab lunch around noon", SpeechIntent.BACKGROUND_CHATTER, False),
]


def test_selective_speech_filter_adversarial_accuracy_and_latency() -> None:
    filt = SelectiveSpeechFilter()
    correct = 0
    latencies_ms: list[float] = []

    for text, expected_intent, expected_cancel in ADVERSARIAL_CASES:
        t0 = time.perf_counter()
        res = filt.classify(text)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.intent == expected_intent and res.should_cancel == expected_cancel:
            correct += 1
        else:
            pytest.fail(
                f"Misclassified {text!r}: got ({res.intent.value}, cancel={res.should_cancel}, "
                f"addr={res.addressee}, rev={res.revised_text}), expected ({expected_intent.value}, cancel={expected_cancel})"
            )

    acc = 100.0 * correct / len(ADVERSARIAL_CASES)
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    max_ms = max(latencies_ms)
    print(f"\n[intent_filter] accuracy={acc:.1f}% ({correct}/{len(ADVERSARIAL_CASES)}) mean_ms={mean_ms:.4f} max_ms={max_ms:.4f}")
    assert acc == 100.0
    assert mean_ms < 1.0
    assert max_ms < 30.0

    # Check specific extracted fields
    rev1 = filt.classify("click red — no, wait, the blue one")
    assert rev1.revised_text == "the blue one" and rev1.should_inject_stream is True
    rev2 = filt.classify("actually, switch to dark mode")
    assert rev2.revised_text == "switch to dark mode" and rev2.should_inject_stream is True
    other = filt.classify("Sam, stop!")
    assert other.addressee == "sam" and other.should_inject_stream is False
    custom = SelectiveSpeechFilter(agent_names=("atlas",))
    assert custom.classify("Atlas, stop!").intent == SpeechIntent.DIRECT_STOP
    assert custom.classify("Icarus, stop!").intent == SpeechIntent.OTHER_ADDRESSEE


def test_melody_contour_matcher_transposition_and_cooldown() -> None:
    sr = 16000
    base_notes = [60, 62, 64, 67, 64]
    shifts = [-12, -7, -5, 0, 5, 7, 12]
    matched = 0

    for shift in shifts:
        engine = AudioReflexEngine(
            analyzer=NonSpeechAnalyzer(sample_rate=sr, use_swift_f0=False),
            match_threshold=0.82,
            match_cooldown_s=1.5,
        )
        engine.register_melody("motif", base_notes, is_pcm=False)
        pcm = _synth_melody([n + shift for n in base_notes], sr=sr, note_dur_s=0.20, gap_s=0.05)
        t_base = 100.0
        events = engine.feed_audio(pcm, sr=sr, t_mono=t_base)
        if events and events[0].name == "motif" and abs(events[0].semitone_shift - shift) <= 1:
            matched += 1
        # Cooldown check: immediately re-feeding same melody within cooldown window emits nothing
        events_cd = engine.feed_audio(pcm, sr=sr, t_mono=t_base + 0.5)
        assert events_cd == []

    # Registering directly from PCM also works
    engine_pcm = AudioReflexEngine(
        analyzer=NonSpeechAnalyzer(sample_rate=sr, use_swift_f0=False),
        match_threshold=0.82,
        match_cooldown_s=0.5,
    )
    ref_pcm = _synth_melody(base_notes, sr=sr, note_dur_s=0.20, gap_s=0.05)
    contour = engine_pcm.register_melody("from_pcm", ref_pcm, sample_rate=sr)
    assert contour.size >= 4
    query_pcm = _synth_melody([n + 4 for n in base_notes], sr=sr, note_dur_s=0.20, gap_s=0.05)
    q_events = engine_pcm.feed_audio(query_pcm, sr=sr, t_mono=200.0)
    assert q_events and q_events[0].name == "from_pcm" and q_events[0].similarity >= 0.82

    # Unrelated melody stays below threshold
    engine_neg = AudioReflexEngine(
        analyzer=NonSpeechAnalyzer(sample_rate=sr, use_swift_f0=False),
        match_threshold=0.85,
    )
    engine_neg.register_melody("motif", [60, 62, 64, 67, 69], is_pcm=False)
    neg_pcm = _synth_melody([72, 60, 74, 59, 76], sr=sr, note_dur_s=0.20, gap_s=0.05)
    assert engine_neg.feed_audio(neg_pcm, sr=sr, t_mono=300.0) == []

    acc = 100.0 * matched / len(shifts)
    print(f"[audio_match] transposition_accuracy={acc:.1f}% ({matched}/{len(shifts)}) shifts={shifts}")
    assert acc == 100.0


def test_rhythm_follow_live_bpm_and_scheduler_jitter() -> None:
    sr = 16000
    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(sample_rate=sr, window_samples=1024, use_swift_f0=False))

    # Synthesize 120 BPM click track (0.5 s spacing)
    clicks = np.zeros(sr * 4, dtype=np.float32)
    for k in range(8):
        idx = int(k * 0.5 * sr)
        clicks[idx : idx + 200] = 0.9 * np.exp(-np.arange(200) / 30.0)
    engine.feed_audio(clicks, sr=sr, t_mono=0.0)
    detected_bpm = engine.live_bpm
    assert 110.0 <= detected_bpm <= 130.0

    # Measure beat scheduler jitter at 600 BPM (100 ms period) for quick deterministic test
    target_bpm = 600.0
    period_s = 60.0 / target_bpm
    stamps: list[float] = []
    engine.start_rhythm(lambda _idx, ts: stamps.append(ts), bpm=target_bpm, phase_offset_ms=10.0, max_beats=6)
    assert engine.rhythm_active
    deadline = now_mono() + 2.0
    while len(stamps) < 6 and now_mono() < deadline:
        time.sleep(0.01)
    engine.stop_rhythm()
    assert not engine.rhythm_active
    assert len(stamps) == 6

    intervals = np.diff(np.asarray(stamps, dtype=np.float64))
    jitters_ms = np.abs(intervals - period_s) * 1000.0
    max_jitter_ms = float(np.max(jitters_ms))
    mean_jitter_ms = float(np.mean(jitters_ms))
    print(f"[rhythm_follow] detected_bpm={detected_bpm:.1f} mean_jitter_ms={mean_jitter_ms:.3f} max_jitter_ms={max_jitter_ms:.3f}")
    assert max_jitter_ms < 15.0

    # String key binding invokes on_key_trigger
    triggered: list[tuple[str, int]] = []
    engine_key = AudioReflexEngine(on_key_trigger=lambda key, idx, _ts: triggered.append((key, idx)))
    engine_key.start_rhythm("space", bpm=600.0, max_beats=2)
    time.sleep(0.35)
    engine_key.stop_rhythm()
    assert [k for k, _ in triggered] == ["space", "space"]


def test_deictic_onset_frames_av_clock_alignment() -> None:
    ring: FrameRingBuffer[str] = FrameRingBuffer(max_seconds=5.0, max_frames=200)
    clock = AVClock(ema_alpha=1.0, epoch_mono=10.0)
    engine = AudioReflexEngine(frame_ring=ring, av_clock=clock)

    t0 = 100.0
    for i in range(40):
        ts = t0 + i * 0.05  # 20 fps over 2.0 s
        ring.push(f"f{i}", t_mono=ts)

    t_onset = t0 + 1.00  # 101.00 -> window [100.55, 101.15]
    frames = engine.deictic_onset_frames(t_onset)
    assert len(frames) == 5
    assert all((t_onset - 0.45) <= f.t_mono <= (t_onset + 0.15) for f in frames)

    # With AVClock latency offset of 100 ms on "mic", aligned onset shifts earlier by 0.10 s
    clock.record_latency("mic", t0, t0 + 0.10)
    frames_aligned = engine.deictic_onset_frames(t_onset, source="mic")
    assert len(frames_aligned) == 5
    expected_t = t_onset - 0.10
    assert all((expected_t - 0.45) <= f.t_mono <= (expected_t + 0.15) for f in frames_aligned)
    print(
        f"[deictic_onset_frames] count={len(frames)} span=({frames[0].t_mono - t_onset:.2f}s..{frames[-1].t_mono - t_onset:.2f}s) "
        f"aligned_span=({frames_aligned[0].t_mono - expected_t:.2f}s..{frames_aligned[-1].t_mono - expected_t:.2f}s)"
    )
