"""Wave 9 tests: image-first compaction, pre-exec click diff, deferred reflexes, prompts, deictic strip."""
from __future__ import annotations

import asyncio
import io
import json
from typing import Any, AsyncIterator
from unittest.mock import patch

from PIL import Image

from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.perception.deictic_strip import _DEFAULT_MAX_FRAMES, build_deictic_strip
from skydive_agent.perception.frame_ring import FrameRingBuffer
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _frame(seq: int, color: tuple[int, int, int] | None = None, size: tuple[int, int] = (640, 480)) -> ScreenFrame:
    c = color if color is not None else ((seq * 37) % 250, (seq * 73) % 250, (seq * 113) % 250)
    return ScreenFrame(jpeg_bytes=_jpeg_bytes(c, size=size), width=size[0], height=size[1], seq=seq)


class _FakeExecutor:
    def __init__(self, on_execute=None) -> None:
        self.commands: list[str] = []
        self._on_execute = on_execute

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None = None) -> ActionResult:
        self.commands.append(cmd.raw)
        if self._on_execute is not None:
            self._on_execute(cmd)
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0, simulated=True)


class _CaptureFastLLM:
    def __init__(self, steps: list[str], on_call=None) -> None:
        self._steps = list(steps)
        self._on_call = on_call
        self.seen_user_texts: list[str] = []
        self.last_ttft_ms = 1.0
        self.last_usage: dict[str, Any] = {}

    async def detect_max_model_len(self) -> int | None:
        return None

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        last = messages[-1]["content"]
        if isinstance(last, list):
            txt = "\n".join(p.get("text", "") for p in last if p.get("type") == "text")
        else:
            txt = str(last)
        self.seen_user_texts.append(txt)
        idx = len(self.seen_user_texts) - 1
        if self._on_call is not None:
            self._on_call(idx)
        yield self._steps[idx] if idx < len(self._steps) else 'done "ok"'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            reasoning_content="",
            elapsed_ms=1.0,
            usage={},
        )


def _make_runtime(tmp_path, llm, executor, frame_provider) -> SkyDiveRuntime:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.dry_run = True
    return SkyDiveRuntime(cfg, llm=llm, executor=executor, frame_provider=frame_provider)


def test_config_evict_target_ratio_is_015() -> None:
    assert ContextConfig().evict_target_ratio == 0.15


def test_image_first_compaction_prunes_images_without_evicting_text() -> None:
    cfg = ContextConfig(max_tokens=16384, reserve_output_tokens=4096, pin_prefix_tokens=0, image_token_estimate=600)
    mem = SharedKVCacheMemory32K("system prompt", cfg)
    # 16 image-bearing turns: 16 * 600 = 9600 image tokens (~78% of 12288 budget) -> add more to cross 85%
    for i in range(18):
        mem.append_user(f"turn {i}", frame=_frame(i + 1), tag=f"u{i}")
        mem.append_assistant(f"ok {i}", tag=f"a{i}")
    # Push reported tokens just over 85% of input_budget so Step A triggers while text+6 imgs <= 55%.
    assert mem.stats()["evicted_turns"] == 0
    mem.record_usage({"prompt_tokens": int(mem.input_budget * 0.90)})
    evicted = mem.append_user("latest user turn", frame=_frame(99), tag="u_new")

    assert evicted is True
    assert mem.stats()["evicted_turns"] == 0
    assert mem.stats()["attached_images"] == 6
    assert mem.stats()["eviction_events"] >= 1
    assert mem.needs_prefill is True
    assert mem._last_reported_prompt_tokens is None
    assert mem._tokens_added_since_report == 0
    # Verify all text turns are preserved.
    all_text = "\n".join(t.text for t in mem._turns)
    assert "turn 0" in all_text
    assert "latest user turn" in all_text


def test_image_first_compaction_falls_back_to_text_eviction_when_still_over_55pct() -> None:
    cfg = ContextConfig(max_tokens=8192, reserve_output_tokens=4096, pin_prefix_tokens=0, image_token_estimate=200)
    # input_budget = 4096 -> 55% = 2252, 85% = 3481, 15% = 614
    mem = SharedKVCacheMemory32K("system prompt", cfg)
    big_text = "x" * 1000  # ~254 tokens each
    for i in range(12):
        mem.append_user(f"turn {i} {big_text}", frame=_frame(i + 1), tag=f"u{i}")
        mem.append_assistant(f"reply {i}", tag=f"a{i}")

    assert mem.stats()["evicted_turns"] > 0
    assert mem.needs_prefill is True
    assert mem.stats()["eviction_events"] >= 1


def test_pre_exec_frame_used_for_no_effect_click_diff(tmp_path) -> None:
    # attach_frame (seq=1) is color A, live frame right before click (seq=2) is color B,
    # post_frame (seq=3) is also color B -> click had NO effect vs pre_exec_frame!
    color_a = (10, 20, 30)
    color_b = (200, 150, 50)
    rt_holder: list[SkyDiveRuntime] = []

    def _on_llm_call(idx: int) -> None:
        if idx == 0:
            # Simulate a fresher live frame arriving while the LLM is generating the click.
            rt_holder[0]._latest_frame = _frame(99, color=color_b)

    llm = _CaptureFastLLM(["click 120 120", 'done "done"'], on_call=_on_llm_call)
    call_count = {"n": 0}

    def _provider(seq: int) -> ScreenFrame:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _frame(seq, color=color_a)
        return _frame(seq, color=color_b)

    rt = _make_runtime(tmp_path, llm, _FakeExecutor(), _provider)
    rt_holder.append(rt)
    asyncio.run(rt.submit_text("click dead area"))
    assert "NOTE: click caused NO visible screen change" in llm.seen_user_texts[1]


def test_deferred_reflexes_dispatched_after_step1_gui_action(tmp_path, capsys) -> None:
    dispatched: list[str] = []
    llm = _CaptureFastLLM(["click 200 200", 'done "ok"'])
    rt = _make_runtime(tmp_path, llm, _FakeExecutor(), lambda seq: _frame(seq))

    orig_dispatch = rt.reflex_bridge.dispatch_line

    def _spy_dispatch(line: str):
        dispatched.append(line)
        return orig_dispatch(line)

    rt.reflex_bridge.dispatch_line = _spy_dispatch  # type: ignore[method-assign]

    deferred_line = 'watch_cue kind=motion_spike threshold=0.2 action="press space"'
    with patch(
        "skydive_agent.agent.capability_binder.bind_goal_capabilities",
        return_value={"armed": [], "deferred": [deferred_line], "hints": [], "constraints": []},
    ):
        res = asyncio.run(rt.submit_text("start then watch"))

    assert res["status"] == "completed"
    assert dispatched == [deferred_line]
    assert rt._deferred_reflexes == []
    assert f"[REFLEX DEFERRED ARMED] {deferred_line}" in capsys.readouterr().out


def test_prompts_multi_row_table_batching() -> None:
    prompt = build_system_prompt("linux", coord_space="pixel")
    assert "For tables/spreadsheets/forms: batch all visible blank cells in ONE deterministic multi-line turn" in prompt
    assert "press enter down a column" in prompt
    assert "never `press enter`" not in prompt
    assert "verify no required cells remain blank" in prompt


def test_deictic_strip_max_frames_3_and_historical_downscaled() -> None:
    assert _DEFAULT_MAX_FRAMES == 3
    ring: FrameRingBuffer[ScreenFrame] = FrameRingBuffer(max_seconds=10.0, max_frames=100)
    onset = 50.0
    ring.push(_frame(1, color=(20, 20, 20), size=(1280, 720)), t_mono=onset - 3.5)
    ring.push(_frame(2, color=(220, 30, 30), size=(1280, 720)), t_mono=onset - 2.0)
    ring.push(_frame(3, color=(30, 210, 40), size=(1280, 720)), t_mono=onset - 1.0)
    ring.push(_frame(4, color=(240, 220, 40), size=(1280, 720)), t_mono=onset)

    strip = build_deictic_strip(ring, onset)
    assert len(strip) == 3
    assert strip[-1][1] == "ONSET 0.0s"
    # Onset frame stays crisp at original resolution.
    assert max(strip[-1][0].width, strip[-1][0].height) == 1280
    # Historical non-onset frames resized to max edge 640px.
    for fr, _lbl in strip[:-1]:
        assert max(fr.width, fr.height) == 640
