"""Wave 10 tests: direct eviction, audio preservation, contact sheet, homophones, forward deictic, runtime & prompts."""
from __future__ import annotations

import asyncio
import io
import json
import time
from types import SimpleNamespace
from typing import Any, AsyncIterator
from unittest.mock import patch

import numpy as np
from PIL import Image

from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime, _FAST_OUTPUT
from skydive_agent.api.session_audio import DesktopAudioRouter, _has_forward_deictic, normalize_asr_homophones
from skydive_agent.audio.non_speech import NonSpeechAnalyzer
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import MemoryTurn, SharedKVCacheMemory32K, _compact_turn_snippet
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.perception.deictic_strip import build_deictic_contact_sheet
from skydive_agent.perception.frame_ring import FrameRingBuffer
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (320, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _frame(seq: int, color: tuple[int, int, int] | None = None, size: tuple[int, int] = (640, 400)) -> ScreenFrame:
    c = color if color is not None else ((seq * 37) % 250, (seq * 73) % 250, (seq * 113) % 250)
    return ScreenFrame(jpeg_bytes=_jpeg_bytes(c, size=size), width=size[0], height=size[1], seq=seq, ts=time.time())


def _pcm16k_loud(duration_s: float = 0.35, sr: int = 16000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    wav = 0.35 * np.sin(2.0 * np.pi * 300.0 * t)
    return np.clip(wav * 32767.0, -32768, 32767).astype("<i2").tobytes()


class _FakeExecutor:
    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None = None) -> ActionResult:
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0, simulated=True)


class _CaptureFastLLM:
    def __init__(self, steps: list[str]) -> None:
        self._steps = list(steps)
        self.seen_user_texts: list[str] = []
        self.last_ttft_ms = 1.0
        self.last_usage: dict[str, Any] = {}

    async def detect_max_model_len(self) -> int | None:
        return None

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        last = messages[-1]["content"]
        txt = "\n".join(p.get("text", "") for p in last if p.get("type") == "text") if isinstance(last, list) else str(last)
        self.seen_user_texts.append(txt)
        idx = len(self.seen_user_texts) - 1
        yield self._steps[idx] if idx < len(self._steps) else 'done "ok"'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            reasoning_content="", elapsed_ms=1.0, usage={},
        )


def _make_runtime(tmp_path, llm, frame_provider) -> SkyDiveRuntime:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.dry_run = True
    return SkyDiveRuntime(cfg, llm=llm, executor=_FakeExecutor(), frame_provider=frame_provider)


def test_memory_direct_eviction_no_step_a_early_return() -> None:
    cfg = ContextConfig(max_tokens=16384, reserve_output_tokens=4096, pin_prefix_tokens=0, image_token_estimate=600)
    mem = SharedKVCacheMemory32K("system prompt", cfg)
    for i in range(18):
        mem.append_user(f"turn {i}", frame=_frame(i + 1), tag=f"u{i}")
        mem.append_assistant(f"ok {i}", tag=f"a{i}")
    mem.record_usage({"prompt_tokens": int(mem.input_budget * 0.90)})
    evicted = mem.append_user("latest user turn", frame=_frame(99), tag="u_new")
    assert evicted is True
    assert mem.stats()["evicted_turns"] > 0
    assert mem.needs_prefill is True
    assert mem.prefix_epoch >= 1


def test_memory_preserves_live_desktop_audio_verbatim_and_4800_floor() -> None:
    audio1 = "Live desktop audio [t=1.20s]: please update row three to forty two"
    audio2 = "Live desktop audio [t=4.50s]: and verify the final column before submitting"
    long_noise = "preamble " * 40
    turn = MemoryTurn(role="user", text=f"{long_noise}\n{audio1}\n{audio2}\nEmit the next action")
    snippet = _compact_turn_snippet(turn)
    assert audio1 in snippet
    assert audio2 in snippet
    assert len(snippet.split(": ", 1)[1]) <= 500

    cfg = ContextConfig(max_tokens=16384, reserve_output_tokens=4096, max_summary_chars=400)
    mem = SharedKVCacheMemory32K("sys", cfg)
    mem._archived_lines = [f"- [00:00:{i:02d}] (user): {'a' * 180}" for i in range(30)]
    summary_text = mem._build_compaction_pair()[0].text
    assert len(summary_text) > 3500
    assert len(summary_text) < 5200


def test_deictic_contact_sheet_2x2_1280x800_and_dedup() -> None:
    ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=15.0, max_frames=200)
    onset = 50.0
    ring.push(_frame(1, color=(20, 20, 20)), t_mono=onset - 3.2)
    ring.push(_frame(2, color=(21, 20, 20)), t_mono=onset - 2.9)  # duplicate
    ring.push(_frame(3, color=(220, 30, 30)), t_mono=onset - 1.5)
    ring.push(_frame(4, color=(30, 210, 40)), t_mono=onset)
    ring.push(_frame(5, color=(40, 80, 230)), t_mono=onset + 1.8)

    result = build_deictic_contact_sheet(ring, onset)
    assert len(result) == 1
    sheet, label = result[0]
    assert (sheet.width, sheet.height) == (1280, 800)
    assert sheet.seq == 4
    assert "AT VOICE ONSET (0.0s)" in label
    assert "-2" in label and "-1" in label and "+1" in label
    with Image.open(io.BytesIO(sheet.jpeg_bytes)) as im:
        assert im.size == (1280, 800)


def test_asr_homophone_normalization_and_forward_deictic_followup() -> None:
    assert normalize_asr_homophones("go back to pictures") == "go back two pictures"
    assert normalize_asr_homophones("look to ahead") == "look two ahead"
    assert normalize_asr_homophones("step back to frames") == "step back two frames"
    assert normalize_asr_homophones("go to the menu") == "go to the menu"

    assert _has_forward_deictic("watch the next one")
    assert _has_forward_deictic("look ahead at this one")
    assert not _has_forward_deictic("scroll up slightly")

    class _FakeASR:
        async def transcribe(self, _pcm: bytes, _sr: int) -> SimpleNamespace:
            return SimpleNamespace(text="watch the next one coming up")

    class _FakeRuntime:
        def __init__(self) -> None:
            self.deictic_calls: list[list[tuple[ScreenFrame, str]]] = []
            self.stream_updates: list[dict[str, object]] = []

        def push_deictic_frames(self, items: list[tuple[ScreenFrame, str]]) -> None:
            self.deictic_calls.append(list(items))

        def push_live_stream_update(self, *, speech: str | None = None, frame: ScreenFrame | None = None) -> None:
            self.stream_updates.append({"speech": speech, "frame": frame})

    ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=15.0, max_frames=50)
    t0 = time.monotonic()
    ring.push(_frame(1, color=(20, 20, 20)), t_mono=t0 - 1.5)
    ring.push(_frame(2, color=(200, 40, 40)), t_mono=t0)
    ring.push(_frame(3, color=(40, 200, 40)), t_mono=t0 + 1.5)

    router = DesktopAudioRouter(non_speech=NonSpeechAnalyzer(use_swift_f0=False, tagger=None))
    rt = _FakeRuntime()
    sleep_args: list[float] = []
    real_sleep = asyncio.sleep

    async def _fast_sleep(delay: float) -> None:
        sleep_args.append(delay)

    async def _run() -> None:
        with patch("skydive_agent.api.session_audio.asyncio.sleep", side_effect=_fast_sleep):
            await router.decode_and_push(_pcm16k_loud(), onset_s=1.0, asr=_FakeASR(), runtime=rt, frame=None, frame_ring=ring, onset_mono=t0)
            await real_sleep(0)

    asyncio.run(_run())
    assert sleep_args == [2.3]
    assert len(rt.deictic_calls) == 2
    assert rt.deictic_calls[0][0][0].width == 1280 and rt.deictic_calls[0][0][0].height == 800
    assert rt.deictic_calls[1][0][0].width == 1280 and rt.deictic_calls[1][0][0].height == 800


def test_runtime_fast_output_and_drag_stroke_no_effect_note(tmp_path) -> None:
    assert "compact deterministic batch" not in _FAST_OUTPUT
    assert "ALL visible blank table/form cells" in _FAST_OUTPUT

    same_color = (40, 80, 120)
    for idx, cmd in enumerate(["drag 100 100 200 200", "stroke 100 100 150 150 200 200"]):
        llm = _CaptureFastLLM([cmd, 'done "ok"'])
        rt = _make_runtime(tmp_path / f"case_{idx}", llm, lambda seq: _frame(seq, color=same_color))
        asyncio.run(rt.submit_text("perform drag or stroke"))
        assert "NOTE: click caused NO visible screen change" in llm.seen_user_texts[1]


def test_prompts_document_hold_track_xy_and_hold_key() -> None:
    prompt = build_system_prompt("linux", coord_space="pixel")
    assert prompt.count("hold_track x=X y=Y [id=NAME]") >= 2
    assert "hold_key KEY MS" in prompt
    assert "50..3000 ms" in prompt
