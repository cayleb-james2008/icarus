"""Unit tests for Wave-0 realtime fixes: smart reflect, Tier 1/2 gating, selective audio, frame ring, and WS cancel."""
from __future__ import annotations

import asyncio
from io import BytesIO
import math
import struct
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

from skydive_agent.agent.runtime_reflect import (
    SMART_REFLECT_MAX_TOKENS, effective_reflect_max_tokens, run_cancellable_reflect,
    should_trigger_slow_reflect, smart_reflect_token_guard,
)
from skydive_agent.api.session_audio import DesktopAudioRouter, classify_user_mic_transcript, format_desktop_audio_note
from skydive_agent.api.session_frames import FrameIngestionBuffer, cancel_session_tasks, fast_jpeg_dimensions
from skydive_agent.audio.kokoro_tts import KokoroSynthesizer


def _make_jpeg(width: int = 32, height: int = 24) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(12, 34, 56)).save(buf, format="JPEG")
    return buf.getvalue()


def _make_pcm24k_tone(duration_s: float = 0.35, amp: int = 12000) -> bytes:
    sr = 24000
    n = int(sr * duration_s)
    samples = [int(amp * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _make_pcm24k_silence(duration_s: float = 0.2) -> bytes:
    return b"\x00\x00" * int(24000 * duration_s)


def test_should_trigger_slow_reflect_policy() -> None:
    assert should_trigger_slow_reflect(reflect_mode="smart", fast_stopped=True, in_reflex_burst=True) == (False, "active_reflex_burst")
    assert should_trigger_slow_reflect(reflect_mode="smart", fast_stopped=True, fast_emitted_done=True, verify_ok=True) == (False, "fast_verify_ok")
    assert should_trigger_slow_reflect(reflect_mode="smart", fast_stopped=True, any_overlay_only=True) == (False, "overlay_only")
    assert should_trigger_slow_reflect(reflect_mode="smart", fast_stopped=True, proactive_pure_speech=True) == (False, "proactive_pure_speech")
    assert should_trigger_slow_reflect(reflect_mode="smart", fast_stopped=True, fast_emitted_done=False) == (False, "no_reflect_trigger")
    for kw, expected in [
        ({"fast_escalated": True}, "escalate"),
        ({"had_error": True}, "action_error"),
        ({"cycle_len": 2}, "cycle_or_stuck"),
        ({"repeated_same_action": True}, "cycle_or_stuck"),
        ({"symbolic_constraint_update": True}, "symbolic_constraint_update"),
        ({"fast_gave_up_noop": True}, "fast_noop"),
        ({"empty_stop": True}, "empty_stop"),
        ({"fast_emitted_done": True, "verify_ok": False}, "unverified_completion"),
    ]:
        assert should_trigger_slow_reflect(reflect_mode="smart", fast_stopped=True, **kw) == (True, expected)
    assert should_trigger_slow_reflect(reflect_mode="always", fast_stopped=True) == (True, "reflect_mode_always")


def test_smart_reflect_token_guard_caps_and_restores() -> None:
    assert effective_reflect_max_tokens("smart", 6144) == SMART_REFLECT_MAX_TOKENS
    assert effective_reflect_max_tokens("smart", 256) == 256
    assert effective_reflect_max_tokens("always", 6144) == 6144

    cfg = SimpleNamespace(reflect_max_tokens=6144)
    with smart_reflect_token_guard(cfg, "smart") as capped:
        assert capped == SMART_REFLECT_MAX_TOKENS
        assert cfg.reflect_max_tokens == SMART_REFLECT_MAX_TOKENS
    assert cfg.reflect_max_tokens == 6144


def test_run_cancellable_reflect_aborts_immediately() -> None:
    async def _run() -> None:
        cancel_ev = asyncio.Event()
        cancelled_flag = False

        async def _slow_reflect() -> str:
            nonlocal cancelled_flag
            try:
                await asyncio.sleep(5.0)
                return "done"
            except asyncio.CancelledError:
                cancelled_flag = True
                raise

        async def _trigger_cancel() -> None:
            await asyncio.sleep(0.02)
            cancel_ev.set()

        t0 = time.monotonic()
        trigger = asyncio.create_task(_trigger_cancel())
        with pytest.raises(asyncio.CancelledError):
            await run_cancellable_reflect(_slow_reflect(), cancel_ev)
        await trigger
        elapsed = time.monotonic() - t0
        assert cancelled_flag is True
        assert elapsed < 0.5

        cancel_ev2 = asyncio.Event()
        res = await run_cancellable_reflect(asyncio.sleep(0.0, result="ok"), cancel_ev2)
        assert res == "ok"

    asyncio.run(_run())


def test_classify_user_mic_transcript_selective_filtering() -> None:
    # Inactive task always starts.
    assert classify_user_mic_transcript("nice weather today", task_active=False).action == "start_task"

    # Non-command chatter / negated / quoted / other addressee NEVER cancel an active task.
    assert classify_user_mic_transcript("don't stop", task_active=True).action == "ignore"
    assert classify_user_mic_transcript('he said "stop"', task_active=True).action == "ignore"
    assert classify_user_mic_transcript("hey Sarah, stop the timer", task_active=True).action == "ignore"
    assert classify_user_mic_transcript("this coffee tastes great", task_active=True).action == "ignore"

    # Self-correction injects revised text into the active stream.
    corr = classify_user_mic_transcript("no wait, click the blue button", task_active=True)
    assert corr.action == "inject_stream"
    assert "blue button" in corr.text.lower()

    # Direct stop and clear new commands act.
    assert classify_user_mic_transcript("icarus stop", task_active=True).action == "stop_task"
    assert classify_user_mic_transcript("open settings", task_active=True).action == "start_task"


def test_desktop_audio_router_segments_and_never_cancels() -> None:
    async def _run() -> None:
        router = DesktopAudioRouter(sample_rate=16000, silence_flush_chunks=2, min_speech_bytes=1600)
        tone = _make_pcm24k_tone(0.30)
        sil = _make_pcm24k_silence(0.10)

        assert router.feed_pcm_24k(tone, ts=1.25) == []
        assert router.feed_pcm_24k(sil, ts=1.55) == []
        utters = router.feed_pcm_24k(sil, ts=1.65)
        assert len(utters) == 1
        pcm16k, onset = utters[0]
        assert len(pcm16k) > 0
        assert onset == pytest.approx(1.25, abs=0.01)

        pushed: list[str] = []
        stopped = False

        class FakeASR:
            async def transcribe(self, pcm: bytes, sr: int) -> SimpleNamespace:
                assert sr == 16000
                return SimpleNamespace(text="red cup on left")

        class FakeRuntime:
            def push_live_stream_update(self, *, speech=None, frame=None, change_ratio=0.0) -> None:
                if speech:
                    pushed.append(speech)

            async def stop_current(self, reason: str = "") -> None:
                nonlocal stopped
                stopped = True

        emitted: list[tuple[str, dict]] = []

        async def _emit(kind: str, **kw) -> None:
            emitted.append((kind, kw))

        note = await router.decode_and_push(
            pcm16k, onset_s=onset, asr=FakeASR(), runtime=FakeRuntime(), frame=None, emit_cb=_emit
        )
        assert note is not None and note.startswith("Live desktop audio [t=1.25s]: red cup on left")
        assert pushed == [note]
        assert stopped is False
        assert emitted and emitted[0][0] == "live.desktop_audio"

        meta = {"words": [SimpleNamespace(start_s=2.5)]}
        assert format_desktop_audio_note("go", metadata=meta) == "Live desktop audio [t=2.50s]: go"

    asyncio.run(_run())


def test_frame_ingestion_buffer_and_dimensions() -> None:
    jpg = _make_jpeg(48, 36)
    assert fast_jpeg_dimensions(jpg) == (48, 36)
    assert fast_jpeg_dimensions(b"not-a-jpeg") is None

    buf = FrameIngestionBuffer(max_seconds=5.0, max_frames=10, max_seq_map=8)
    assert buf.ingest_jpeg(b"bad", seq=1) is None

    for seq in range(1, 13):
        fr = buf.ingest_jpeg(jpg, seq=seq, t_mono=float(seq))
        assert fr is not None
        assert (fr.width, fr.height, fr.seq) == (48, 36, seq)

    assert len(buf.by_seq) == 8
    assert buf.latest_seq == 12
    assert buf.latest_frame is not None and buf.latest_frame.seq == 12
    win = buf.recent_window(8.0, 12.0, max_frames=3)
    assert 1 <= len(win) <= 3
    buf.clear()
    assert len(buf) == 0
    assert buf.latest_frame is None


def test_cancel_session_tasks_stops_runtime_and_pending_tasks() -> None:
    async def _run() -> None:
        reasons: list[str] = []

        async def _hang() -> None:
            await asyncio.sleep(10.0)

        t_partial = asyncio.create_task(_hang())
        t_asr = asyncio.create_task(_hang())
        t_early = asyncio.create_task(_hang())
        t_desk = asyncio.create_task(_hang())

        class FakeRuntime:
            async def stop_current(self, reason: str = "") -> None:
                reasons.append(reason)

        reset_called = False

        class FakeDesktop:
            def reset(self) -> None:
                nonlocal reset_called
                reset_called = True

        sess = SimpleNamespace(
            _partial_asr_task=t_partial,
            _asr_tasks={t_asr},
            _early_dispatch_tasks={t_early},
            _desktop_audio_tasks={t_desk},
            _desktop_audio=FakeDesktop(),
            runtime=FakeRuntime(),
        )
        await cancel_session_tasks(sess, reason="client_disconnected")
        assert all(t.cancelled() for t in (t_partial, t_asr, t_early, t_desk))
        assert sess._partial_asr_task is None
        assert not sess._asr_tasks and not sess._early_dispatch_tasks and not sess._desktop_audio_tasks
        assert reset_called is True
        assert reasons == ["client_disconnected"]

    asyncio.run(_run())


def test_kokoro_synthesizer_uses_build_tuned_kokoro(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_engine = MagicMock()
    fake_engine.get_voices.return_value = ["af_heart"]
    called: list[tuple[str, str]] = []

    def _fake_build(model_path, voices_path, *, num_threads=None):
        called.append((str(model_path), str(voices_path)))
        return fake_engine

    monkeypatch.setattr("skydive_agent.audio.stream_tts.build_tuned_kokoro", _fake_build)
    synth = KokoroSynthesizer(model_path="m.onnx", voices_path="v.bin")
    eng = synth._ensure_loaded()
    assert eng is fake_engine
    assert called == [("m.onnx", "v.bin")]
