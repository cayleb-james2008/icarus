"""Wave 8 tests: context overflow eviction/recovery, no-effect click note, batch-audio alert, prompts."""
from __future__ import annotations

import asyncio
import io
import json
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def _frame(seq: int, color: tuple[int, int, int] | None = None) -> ScreenFrame:
    c = color if color is not None else ((seq * 37) % 250, (seq * 73) % 250, (seq * 113) % 250)
    return ScreenFrame(jpeg_bytes=_jpeg_bytes(c), width=640, height=480, seq=seq)


def _assert_alternating(mem: SharedKVCacheMemory32K) -> None:
    msgs = mem.messages()
    assert msgs[0]["role"] == "system"
    roles = [m["role"] for m in msgs[1:]]
    for i in range(1, len(roles)):
        assert roles[i] != roles[i - 1], f"broken alternation at index {i}: {roles}"


def _make_runtime(tmp_path, llm, executor, frame_provider) -> SkyDiveRuntime:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.dry_run = True
    return SkyDiveRuntime(cfg, llm=llm, executor=executor, frame_provider=frame_provider)


class _FakeExecutor:
    def __init__(self, on_execute=None) -> None:
        self.commands: list[str] = []
        self._on_execute = on_execute

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None = None) -> ActionResult:
        self.commands.append(cmd.raw)
        if self._on_execute is not None:
            self._on_execute(cmd)
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0, simulated=True)


class _OverflowFastLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self.last_ttft_ms = 1.0
        self.last_usage: dict[str, Any] = {}

    async def detect_max_model_len(self) -> int | None:
        return None

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.calls.append(messages)
        if len(self.calls) == 1:
            raise RuntimeError(
                'HTTP 400 {"error":{"type":"exceed_context_size_error","message":"request exceeds the available context size"}}'
            )
        yield 'say "recovered"\ndone "ok"'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            reasoning_content="",
            elapsed_ms=2.0,
            usage={},
        )


class _OverflowReflectLLM:
    def __init__(self) -> None:
        self.fast_calls = 0
        self.reflect_calls = 0
        self.last_ttft_ms = 1.0
        self.last_usage: dict[str, Any] = {}

    async def detect_max_model_len(self) -> int | None:
        return None

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_calls += 1
        if self.fast_calls == 1:
            yield "click 100 100"
        else:
            yield 'done "finished"'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.reflect_calls += 1
        if self.reflect_calls == 1:
            raise RuntimeError("exceed_context_size_error: exceeds the available context size")
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            reasoning_content="",
            elapsed_ms=2.0,
            usage={},
        )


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
        if isinstance(last, list):
            txt = "\n".join(p.get("text", "") for p in last if p.get("type") == "text")
        else:
            txt = str(last)
        self.seen_user_texts.append(txt)
        idx = len(self.seen_user_texts) - 1
        yield self._steps[idx] if idx < len(self._steps) else 'done "ok"'

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        return LLMCallResult(
            content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
            reasoning_content="",
            elapsed_ms=1.0,
            usage={},
        )


def test_reported_tokens_trigger_eviction_and_reset_counters() -> None:
    cfg = ContextConfig(max_tokens=32768, reserve_output_tokens=4096, pin_prefix_tokens=0)
    mem = SharedKVCacheMemory32K("system prompt", cfg)
    for i in range(10):
        mem.append_user(f"turn {i} short text", tag=f"u{i}")
        mem.append_assistant(f"reply {i}", tag=f"a{i}")
    assert mem._tokens_added_since_report > 0

    mem.record_usage({"prompt_tokens": int(mem.input_budget * 0.84)})
    assert mem._tokens_added_since_report == 0

    # Push reported_est over 0.85 * input_budget while local estimate stays tiny.
    mem.record_usage({"prompt_tokens": int(mem.input_budget * 0.86)})
    before_turns = len(mem._turns)
    evicted = mem.append_user("newest user turn", tag="u_new")

    assert evicted is True
    assert mem._last_reported_prompt_tokens is None
    assert mem._tokens_added_since_report == 0
    assert mem.needs_prefill is True
    assert mem.prefix_epoch >= 1
    assert mem.stats()["evicted_turns"] >= (before_turns // 2)
    assert "newest user turn" in mem.messages()[-1]["content"]
    _assert_alternating(mem)


def test_force_evict_prunes_images_and_preserves_trailing_user() -> None:
    cfg = ContextConfig(max_tokens=32768, reserve_output_tokens=4096, pin_prefix_tokens=0)
    mem = SharedKVCacheMemory32K("system prompt", cfg)
    for i in range(12):
        mem.append_user(f"turn {i}", frame=_frame(i + 1), tag=f"u{i}")
        mem.append_assistant(f"ok {i}", tag=f"a{i}")
    mem.record_usage({"prompt_tokens": 50000})
    mem.append_user("active final request", frame=_frame(99), tag="u_final")

    prev_epoch = mem.prefix_epoch
    changed = mem.force_evict(target_ratio=0.25)

    assert changed is True
    assert mem._last_reported_prompt_tokens is None
    assert mem._tokens_added_since_report == 0
    assert mem.prefix_epoch > prev_epoch
    assert mem.needs_prefill is True
    assert mem.stats()["attached_images"] <= 2
    last_msg = mem.messages()[-1]
    assert last_msg["role"] == "user"
    last_text = (
        last_msg["content"]
        if isinstance(last_msg["content"], str)
        else " ".join(p.get("text", "") for p in last_msg["content"] if p.get("type") == "text")
    )
    assert "active final request" in last_text
    _assert_alternating(mem)


def test_fast_action_context_overflow_retries_with_force_evict(tmp_path, capsys) -> None:
    llm = _OverflowFastLLM()
    rt = _make_runtime(tmp_path, llm, _FakeExecutor(), lambda seq: _frame(seq))
    for i in range(8):
        rt.memory.append_user(f"history {i}", frame=_frame(i + 1), tag=f"h{i}")
        rt.memory.append_assistant(f"reply {i}", tag=f"r{i}")
    rt.memory.record_usage({"prompt_tokens": 65000})

    res = asyncio.run(rt.submit_text("say recovered"))
    captured = capsys.readouterr().out

    assert res["status"] == "completed"
    assert len(llm.calls) == 2
    assert "[CONTEXT] Recovered from context overflow via force_evict; retrying step" in captured
    assert rt.memory.stats()["evicted_turns"] > 0


def test_reflect_context_overflow_retries_with_force_evict(tmp_path, capsys) -> None:
    llm = _OverflowReflectLLM()
    rt = _make_runtime(tmp_path, llm, _FakeExecutor(), lambda seq: _frame(seq))
    rt.cfg.agent.reflect_mode = "always"
    for i in range(8):
        rt.memory.append_user(f"history {i}", frame=_frame(i + 1), tag=f"h{i}")
        rt.memory.append_assistant(f"reply {i}", tag=f"r{i}")

    res = asyncio.run(rt.submit_text("click and verify"))
    captured = capsys.readouterr().out

    assert res["status"] == "completed"
    assert llm.reflect_calls == 2
    assert "[CONTEXT] Recovered from context overflow via force_evict; retrying step" in captured


def test_no_effect_click_note_appended_only_when_screen_unchanged(tmp_path) -> None:
    same_color = (40, 80, 120)
    llm_same = _CaptureFastLLM(["click 120 120", 'done "done"'])
    rt_same = _make_runtime(tmp_path / "same", llm_same, _FakeExecutor(), lambda seq: _frame(seq, color=same_color))
    asyncio.run(rt_same.submit_text("click button"))
    assert "NOTE: click caused NO visible screen change" in llm_same.seen_user_texts[1]

    llm_diff = _CaptureFastLLM(["click 120 120", 'done "done"'])
    rt_diff = _make_runtime(tmp_path / "diff", llm_diff, _FakeExecutor(), lambda seq: _frame(seq))
    asyncio.run(rt_diff.submit_text("click button"))
    assert "NOTE: click caused NO visible screen change" not in llm_diff.seen_user_texts[1]

    llm_typed = _CaptureFastLLM(['click 120 120\ntype "hi"', 'done "done"'])
    rt_typed = _make_runtime(tmp_path / "typed", llm_typed, _FakeExecutor(), lambda seq: _frame(seq, color=same_color))
    asyncio.run(rt_typed.submit_text("click and type"))
    assert "NOTE: click caused NO visible screen change" not in llm_typed.seen_user_texts[1]


def test_mid_batch_live_audio_alert_on_four_plus_commands(tmp_path) -> None:
    batch = "click 10 10\ntype \"a\"\npress tab\ntype \"b\""
    llm = _CaptureFastLLM([batch, 'done "ok"'])
    rt_holder: list[SkyDiveRuntime] = []

    def _push_audio(cmd: ActionCommand) -> None:
        if "tab" in cmd.raw.lower():
            rt_holder[0].push_live_stream_update(speech="Live desktop audio: wait change cell B")

    rt = _make_runtime(tmp_path / "batch4", llm, _FakeExecutor(on_execute=_push_audio), lambda seq: _frame(seq))
    rt_holder.append(rt)
    asyncio.run(rt.submit_text("fill row"))
    assert "[NEW LIVE AUDIO ARRIVED DURING LAST BATCH — READ AND APPLY BEFORE SUBMITTING]" in llm.seen_user_texts[1]
    assert "Live desktop audio: wait change cell B" in llm.seen_user_texts[1]

    small_batch = "click 10 10\ntype \"a\"\npress tab"
    llm_small = _CaptureFastLLM([small_batch, 'done "ok"'])
    rt_small_holder: list[SkyDiveRuntime] = []

    def _push_audio_small(cmd: ActionCommand) -> None:
        if "tab" in cmd.raw.lower():
            rt_small_holder[0].push_live_stream_update(speech="Live desktop audio: minor note")

    rt_small = _make_runtime(tmp_path / "batch3", llm_small, _FakeExecutor(on_execute=_push_audio_small), lambda seq: _frame(seq))
    rt_small_holder.append(rt_small)
    asyncio.run(rt_small.submit_text("fill short row"))
    assert "[NEW LIVE AUDIO ARRIVED DURING LAST BATCH — READ AND APPLY BEFORE SUBMITTING]" not in llm_small.seen_user_texts[1]


def test_prompts_include_spreadsheet_and_short_wait_guidance() -> None:
    prompt = build_system_prompt("linux", coord_space="pixel")
    assert "press tab" in prompt
    assert "press tab across columns or press enter down a column" in prompt
    assert "hotkey ctrl+a" in prompt
    assert "400–1000 ms" in prompt
    assert "never `wait 4000` or `wait 5000`" in prompt
    assert "actual interactive button/control" in prompt
