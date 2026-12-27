"""Unit and integration tests for wave-1 audio perception modules."""
from __future__ import annotations

import numpy as np
import pytest

from skydive_agent.audio.asr import ASREvent, normalize_local_asr_profile
from skydive_agent.audio.asr_timestamps import (
    extract_result_metadata,
    group_token_timestamps,
)
from skydive_agent.audio.av_clock import AVClock, AudioSpan, bytes_to_duration_s, now_mono
from skydive_agent.audio.desktop_audio import (
    DesktopAudioReader,
    build_parec_command,
    normalize_monitor_source,
)
from skydive_agent.audio.non_speech import (
    CEDAudioTagger,
    NonSpeechAnalyzer,
    compute_chroma,
    hz_to_midi,
    match_chroma_transposed,
    match_melody_contour,
)
from skydive_agent.audio.stream_tts import FastKokoroEngine, NeuralTTSPlayer, split_first_clause


def test_av_clock_spans_and_drift() -> None:
    t0 = now_mono()
    clock = AVClock(ema_alpha=0.5, epoch_mono=t0)
    assert bytes_to_duration_s(32000, 16000) == pytest.approx(1.0)
    s1 = clock.span_from_chunk(960, 16000, t_end_mono=t0 + 0.03, source="mic")
    s2 = AudioSpan(t_onset_mono=t0 + 0.01, t_end_mono=t0 + 0.05, source="desktop")
    assert s1.duration_ms == pytest.approx(30.0)
    assert s1.overlaps(s2)
    assert s1.contains(t0 + 0.015)
    assert s1.shift(1.0).t_onset_mono == pytest.approx(s1.t_onset_mono + 1.0)

    ema1 = clock.record_latency("mic", t0, t0 + 0.020)
    ema2 = clock.record_latency("mic", t0, t0 + 0.040)
    assert ema1 == pytest.approx(20.0)
    assert ema2 == pytest.approx(30.0)
    clock.set_offset_ms("mic", 5.0)
    assert clock.align_timestamp(t0 + 0.100, "mic") == pytest.approx(t0 + 0.075)
    drift = clock.record_drift("mic", 16000, 1.005, 16000)
    assert drift == pytest.approx(-5.0)
    snap = clock.snapshot()
    assert "mic" in snap and snap["mic"]["updates"] == 2.0


def test_desktop_audio_command_uses_parec_monitor() -> None:
    assert normalize_monitor_source("alsa_output.pci-0") == "alsa_output.pci-0.monitor"
    assert normalize_monitor_source("alsa_output.pci-0.monitor") == "alsa_output.pci-0.monitor"
    cmd = build_parec_command("alsa_output.pci-0", sample_rate=16000, channels=1, latency_msec=40)
    assert cmd[0] == "parec"
    assert cmd[1:3] == ["-d", "alsa_output.pci-0.monitor"]
    assert "--raw" in cmd
    assert "--format=s16le" in cmd
    assert "--rate=16000" in cmd
    assert "--channels=1" in cmd
    assert "pw-record" not in cmd

    reader = DesktopAudioReader(on_chunk=lambda _b, _t: None, sink="my_sink", sample_rate=16000, chunk_ms=30)
    assert reader.chunk_bytes == 960
    assert reader.build_command()[:3] == ["parec", "-d", "my_sink.monitor"]


def test_non_speech_pitch_yin_and_swift_f0() -> None:
    sr = 16000
    hop_n = 480
    t = np.arange(sr, dtype=np.float32) / sr
    sine_440 = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    an_yin = NonSpeechAnalyzer(sample_rate=sr, window_samples=1024, use_swift_f0=False)
    for i in range(0, len(sine_440) - hop_n, hop_n):
        snap_yin = an_yin.analyze_hop(sine_440[i : i + hop_n], t_mono=i / sr)
    assert snap_yin.pitch_backend == "yin"
    assert abs(snap_yin.f0_hz - 440.0) < 5.0
    assert abs(snap_yin.midi - 69.0) < 0.2
    assert snap_yin.analysis_ms < 5.0

    an_sf = NonSpeechAnalyzer(sample_rate=sr, window_samples=1024, pitch_window_samples=4096, use_swift_f0=True)
    for i in range(0, len(sine_440) - hop_n, hop_n):
        snap_sf = an_sf.analyze_hop(sine_440[i : i + hop_n], t_mono=i / sr)
    assert abs(snap_sf.f0_hz - 440.0) < 5.0
    assert abs(snap_sf.midi - hz_to_midi(440.0)) < 0.2
    assert snap_sf.analysis_ms < 5.0


def test_non_speech_transposition_and_bpm() -> None:
    mel_c = [60, 62, 64, 67, 64, 60]
    mel_f = [m + 5 for m in mel_c]
    sim, shift = match_melody_contour(mel_c, mel_f)
    assert sim > 0.99
    assert shift == 5

    sr = 16000
    t = np.arange(2048, dtype=np.float32) / sr
    c_a4 = compute_chroma(0.5 * np.sin(2.0 * np.pi * 440.0 * t), sr)
    c_c5 = compute_chroma(0.5 * np.sin(2.0 * np.pi * 523.25 * t), sr)
    csim, cshift = match_chroma_transposed(c_a4, c_c5)
    assert csim > 0.95
    assert cshift == 3

    an_bpm = NonSpeechAnalyzer(sample_rate=sr, window_samples=1024, use_swift_f0=False)
    hop_n = 480
    clicks = np.zeros(sr * 5, dtype=np.float32)
    for k in range(10):
        idx = int(k * 0.5 * sr)
        clicks[idx : idx + 200] = 0.9 * np.exp(-np.arange(200) / 30.0)
    snap = None
    for i in range(0, len(clicks) - hop_n, hop_n):
        snap = an_bpm.analyze_hop(clicks[i : i + hop_n], t_mono=i / sr)
    assert snap is not None
    assert 110.0 <= snap.bpm <= 130.0
    assert 0.0 <= snap.beat_phase <= 1.0


def test_ced_tagger_graceful_fallback_and_real_inference(tmp_path) -> None:
    missing = CEDAudioTagger(model_dir=tmp_path / "nope")
    assert missing.available is False
    assert missing.tag(np.zeros(16000, dtype=np.float32), 16000) == []

    real = CEDAudioTagger(top_k=3, num_threads=2)
    if not real.available:
        pytest.skip("CED-Tiny model not installed")
    t = np.arange(16000, dtype=np.float32) / 16000
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    tags = real.tag(tone, 16000)
    assert len(tags) == 3
    assert all(0.0 <= tag.prob <= 1.0 for tag in tags)


def test_asr_timestamps_and_profiles() -> None:
    words = group_token_timestamps(
        tokens=["\u2581No", "va", ",", "\u2581click"],
        timestamps=[0.08, 0.32, 0.48, 0.64],
        durations=[0.08, 0.08, 0.08, 0.16],
    )
    assert [w.word for w in words] == ["Nova,", "click"]
    assert words[0].start_s == pytest.approx(0.08)
    assert words[0].end_s == pytest.approx(0.56)
    assert words[1].duration_s == pytest.approx(0.16)

    class _FakeRes:
        tokens = ["\u2581Hi"]
        timestamps = [0.1]
        durations = [0.2]
        event = "<|Speech|>"
        emotion = "<|HAPPY|>"
        lang = "<|en|>"

    meta = extract_result_metadata(_FakeRes())
    assert meta["event"] == "<|Speech|>"
    assert meta["emotion"] == "<|HAPPY|>"
    assert meta["lang"] == "<|en|>"
    assert meta["words"][0].word == "Hi"

    assert normalize_local_asr_profile("parakeet") == "parakeet-tdt-110m"
    assert normalize_local_asr_profile("parakeet-0.6b") == "parakeet-tdt-0.6b-v2"
    ev = ASREvent(text="ok", tokens=("ok",), timestamps=(0.1,), event="<|Speech|>", emotion="<|NEUTRAL|>")
    assert ev.tokens == ("ok",) and ev.event == "<|Speech|>"


def test_stream_tts_clause_split_and_warm_ttfa() -> None:
    parts = split_first_clause("Sure, I can click that button right now. Anything else?")
    assert parts[0] == "Sure,"
    assert len(parts) == 3

    player = NeuralTTSPlayer(stream_url="http://127.0.0.1:1/unreachable")
    assert player.stop() < 15.0

    eng = FastKokoroEngine()
    if not eng.available:
        pytest.skip("Kokoro model not installed")
    eng.prewarm(voice="af_heart", speed=1.05)
    # One extra warmup call stabilizes CPU frequency scaling and espeak caches.
    list(eng.stream_pcm("Sure, ready.", voice="af_heart", speed=1.05))
    chunks = list(eng.stream_pcm("Sure, I can click that right now.", voice="af_heart", speed=1.05))
    assert len(chunks) >= 2
    assert eng.last_ttfa_ms is not None
    assert eng.last_ttfa_ms < 220.0
