"""Wave 4 tests: live reflex wiring, desktop audio speech/non-speech, dry-run canvas, n_ctx, reflect."""
from __future__ import annotations

import asyncio
import io
import math
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
from PIL import Image

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.actions.reflex_parser import contains_deictic_cue
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.runtime_reflect import should_trigger_slow_reflect
from skydive_agent.api.session_audio import DesktopAudioRouter, format_desktop_sound_note
from skydive_agent.api.session_frames import FrameIngestionBuffer
from skydive_agent.api.skydive_session import _SkydiveWireExecutor, translate_command_to_skydive
from skydive_agent.audio.non_speech import AudioTag, NonSpeechSnapshot
from skydive_agent.config import AppConfig, LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.perception.object_tracker import VisualTracker
from skydive_agent.perception.visual_trigger import VisualTriggerEngine
from skydive_agent.types import ActionCommand, ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int] = (20, 40, 60), size: tuple[int, int] = (160, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _sine_pcm16(freq_hz: float, duration_s: float = 0.5, sr: int = 16000, amp: float = 0.5) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    return np.clip(sig * 32767.0, -32768, 32767).astype("<i2").tobytes()


def test_reflex_parser_and_click_label() -> None:
    c1 = parse_action_line('click_label "Submit Form"')
    assert c1 is not None and c1.verb == "click_label" and c1.args["label"] == "Submit Form"

    c2 = parse_action_line("track_start x=100 y=200 w=40 h=40 id=ball")
    assert c2 is not None and c2.verb == "track_start" and c2.args["id"] == "ball"

    c3 = parse_action_line('pin_memory name=pair summary="A->1"')
    assert c3 is not None and c3.verb == "pin_memory" and c3.args["name"] == "pair"

    assert contains_deictic_cue("click that button now")
    assert not contains_deictic_cue("open terminal")


def test_desktop_audio_relative_onset_and_non_speech() -> None:
    router = DesktopAudioRouter(sample_rate=16000, speech_dbfs=-45.0, min_speech_bytes=1600, silence_flush_chunks=1)
    tone_24k = _sine_pcm16(440.0, duration_s=0.35, sr=24000, amp=0.6)
    silence_24k = bytes(24000 * 2 // 10)
    t0 = 1_700_000_000.0
    assert router.feed_pcm_24k(tone_24k, ts=t0) == []
    emitted = router.feed_pcm_24k(silence_24k, ts=t0 + 0.4)
    assert len(emitted) == 1
    pcm16k, rel_onset = emitted[0]
    assert rel_onset is not None and 0.0 <= rel_onset < 1.0  # relative, NOT Unix epoch!

    notes: list[str] = []
    fake_rt = SimpleNamespace(push_live_stream_update=lambda speech=None, frame=None: notes.append(speech) if speech else None)
    fake_asr = SimpleNamespace(_recognizer=None, transcribe=lambda b, sr: asyncio.sleep(0, result=SimpleNamespace(text="press that button")))
    emitted_events: list[dict] = []

    async def _emit(kind: str, **kw):
        emitted_events.append({"kind": kind, **kw})

    async def _run():
        return await router.decode_and_push(
            pcm16k, onset_s=rel_onset, asr=fake_asr, runtime=fake_rt, frame=None, emit_cb=_emit
        )

    out = asyncio.run(_run())
    assert out is not None
    assert any("Live desktop audio [t=0.00s]: press that button" in n and "pitch=" in n for n in notes)
    assert any(ev.get("kind") == "live.desktop_audio" for ev in emitted_events)

    snap = NonSpeechSnapshot(
        t_mono=1.0, f0_hz=440.0, midi=69.0, pitch_confidence=0.95, pitch_backend="swift-f0",
        chroma=tuple([0.0] * 12), onset=True, spectral_flux=1.2, bpm=120.0, beat_phase=0.1,
        tags=(AudioTag("Music", 137, 0.85),),
    )
    formatted = format_desktop_sound_note(snap, rel_t=1.25)
    assert formatted is not None and "Music(0.85)" in formatted and "pitch=440Hz(A4)" in formatted and "bpm=120" in formatted


def test_frame_ingestion_idle_noop_and_armed_triggers() -> None:
    buf = FrameIngestionBuffer()
    tracker = VisualTracker()
    triggers = VisualTriggerEngine()
    notes: list[str] = []
    rt = SimpleNamespace(push_live_stream_update=lambda speech=None, frame=None: notes.append(speech) if speech else None)

    # Idle: no targets or cues armed -> zero notes emitted.
    buf.ingest_jpeg(_jpeg_bytes((10, 10, 10)), seq=1, t_mono=1.0, tracker=tracker, triggers=triggers, runtime=rt)
    assert notes == []

    # Arm a color_flash cue and push a bright frame -> fires cue note.
    triggers.watch_cue("color_flash", threshold=20.0, cooldown_s=0.0)
    buf.ingest_jpeg(_jpeg_bytes((10, 10, 10)), seq=2, t_mono=2.0, tracker=tracker, triggers=triggers, runtime=rt)
    buf.ingest_jpeg(_jpeg_bytes((240, 240, 240)), seq=3, t_mono=2.5, tracker=tracker, triggers=triggers, runtime=rt)
    assert any("Live visual cue fired" in n for n in notes)


def test_translate_and_dry_run_forwards_canvas_verbs() -> None:
    frame = ScreenFrame(jpeg_bytes=_jpeg_bytes(), width=1000, height=800, seq=1)
    assert translate_command_to_skydive(
        ActionCommand("mouse_down", {"x": 100, "y": 200}, "mouse_down 100 200"), frame, coord_space="pixel"
    )[0] == "mouse_down 100 200"
    assert translate_command_to_skydive(
        ActionCommand("mouse_up", {"x": 120, "y": 220}, "mouse_up 120 220"), frame, coord_space="pixel"
    )[0] == "mouse_up 120 220"
    assert translate_command_to_skydive(
        ActionCommand("stroke", {"points": [[10, 20], [30, 40]]}, "stroke 10 20 30 40"), frame, coord_space="pixel"
    )[0] == "stroke 10 20 30 40"
    assert translate_command_to_skydive(
        ActionCommand("circle", {"cx": 50, "cy": 60, "r": 15, "segments": 24}, "circle 50 60 15 24"), frame, coord_space="pixel"
    )[0] == "circle 50 60 15 24"

    sent: list[str] = []

    async def _req(cmd_id: str, item: dict, timeout: float = 30.0):
        sent.append(item["line"])
        return {"ok": True, "exec_ms": 1.0}

    async def _emit(*a, **kw):
        return None

    async def _set_label(*a, **kw):
        return None

    agent_cfg = SimpleNamespace(coord_space="pixel", display_target="linux", virtual_cursor=False)
    fake_session = SimpleNamespace(
        mode="dry-run", latest_app_frame=frame, latest_app_seq=1, display_id=0, client_capabilities=set(),
        base_runtime=SimpleNamespace(cfg=SimpleNamespace(agent=agent_cfg)),
        runtime=SimpleNamespace(cfg=SimpleNamespace(agent=agent_cfg), llm=SimpleNamespace(last_ttft_ms=None)),
        _realtime=None, _resolved_target=lambda: "linux", next_cmd_id=lambda: "c1",
        emit=_emit, set_label=_set_label, request_cmd=_req, consume_asr_elapsed_ms=lambda: 0.0,
    )
    we = _SkydiveWireExecutor(fake_session)
    res = asyncio.run(we.execute(ActionCommand("mouse_down", {"x": 100, "y": 200}, "mouse_down 100 200"), frame))
    assert res.ok and sent == ["mouse_down 100 200"]


def test_detect_max_model_len_queries_props() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 65536}})
        return httpx.Response(200, json={"data": [{"id": "default"}]})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            llm = UnifiedDualModeLLM(LLMConfig(base_url="http://127.0.0.1:18494/v1"), http_client=client)
            return await llm.detect_max_model_len()

    assert asyncio.run(_run()) == 65536


def test_reflect_skips_progressing_repeated_action() -> None:
    reflect, reason = should_trigger_slow_reflect(
        reflect_mode="smart", fast_stopped=True, repeated_same_action=True, cycle_len=1, visual_diff_ratio=0.05,
    )
    assert reflect is False and reason == "no_reflect_trigger"

    reflect_stuck, reason_stuck = should_trigger_slow_reflect(
        reflect_mode="smart", fast_stopped=True, repeated_same_action=True, cycle_len=1, visual_diff_ratio=0.002,
    )
    assert reflect_stuck is True and reason_stuck == "cycle_or_stuck"


def test_runtime_wires_wave2_engines_and_prompt_docs() -> None:
    cfg = AppConfig()
    rt = SkyDiveRuntime(cfg, llm=MagicMock(), asr=MagicMock(), executor=MagicMock())
    assert rt.working_memory is not None
    assert rt.visual_tracker is not None
    assert rt.visual_triggers is not None
    assert rt.path_planner is not None
    assert rt.non_speech is not None
    assert rt.audio_reflex is not None
    assert rt.reflex_bridge is not None
    rb = rt.reflex_bridge.dispatch_line('pin_memory name=k1 summary="hello"')
    assert rb.ok and "k1=hello" in rt.working_memory.render_digest()

    prompt = build_system_prompt("linux", coord_space="pixel")
    for tok in ("click_label", "track_start", "watch_cue", "rhythm_follow", "pin_memory", "Live desktop sound:"):
        assert tok in prompt
