"""Wave 6 tests: step-12 burst fix, premature-done guard, image pruning, WorkingMemory sync, prompts."""
from __future__ import annotations

import asyncio
import io
import json
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.reflector import (
    PostActionReflector,
    apply_memory_updates,
    parse_memory_updates,
    parse_reflection_json,
)
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.runtime_reflect import is_premature_done, should_trigger_slow_reflect
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.context.working_memory import WorkingMemory
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def _frame(seq: int) -> ScreenFrame:
    c = ((seq * 37) % 250, (seq * 73) % 250, (seq * 113) % 250)
    return ScreenFrame(jpeg_bytes=_jpeg_bytes(c), width=640, height=480, seq=seq)


class _FakeExecutor:
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None = None) -> ActionResult:
        self.commands.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0, simulated=True)


class _ScriptedLLM:
    def __init__(self, fast_steps: list[str], reflect_replies: list[str] | None = None) -> None:
        self._fast_steps = list(fast_steps)
        self._reflect_replies = list(reflect_replies or [])
        self.fast_calls = 0
        self.reflect_calls = 0
        self.last_ttft_ms = 1.0
        self.last_usage: dict[str, Any] = {}

    async def detect_max_model_len(self) -> int | None:
        return None

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        idx = self.fast_calls
        self.fast_calls += 1
        out = self._fast_steps[idx] if idx < len(self._fast_steps) else 'done "finished"'
        yield out

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        idx = self.reflect_calls
        self.reflect_calls += 1
        raw = (
            self._reflect_replies[idx]
            if idx < len(self._reflect_replies)
            else json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""})
        )
        return LLMCallResult(content=raw, reasoning_content="", elapsed_ms=5.0, usage={})


def test_config_defaults_raised() -> None:
    cfg = AppConfig()
    assert cfg.agent.max_steps_per_task == 300
    assert cfg.agent.fast_burst_max_steps == 24
    assert cfg.context.max_retained_images == 6


def test_30_step_burst_past_fast_burst_max_12_does_not_terminate_early(tmp_path) -> None:
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.fast_burst_max_steps = 12
    cfg.agent.max_steps_per_task = 60
    cfg.agent.dry_run = True

    steps = [f"click {100 + i * 5} 120" for i in range(30)] + ['done "all 30 actions complete"']
    llm = _ScriptedLLM(
        fast_steps=steps,
        reflect_replies=[json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""})],
    )
    exe = _FakeExecutor()
    rt = SkyDiveRuntime(cfg, llm=llm, executor=exe, frame_provider=lambda seq: _frame(seq))

    res = asyncio.run(rt.submit_text("Perform 30 sequential clicks and finish"))
    assert res["status"] == "completed"
    assert res["total_steps"] == 31
    assert llm.fast_calls == 31
    assert len(exe.commands) >= 30


def test_premature_done_guard_helpers_and_runtime(tmp_path) -> None:
    assert is_premature_done(1, "all done", "open settings") is True
    assert is_premature_done(2, "done", "play the interactive round") is True
    assert is_premature_done(3, "ok", "anything") is True
    assert is_premature_done(5, "level 1 started", "play until the game is complete") is True
    assert is_premature_done(5, "opened app", "track the moving target until done") is True
    assert is_premature_done(6, "all requested items completed", "play the interactive round") is False

    assert should_trigger_slow_reflect(
        reflect_mode="smart",
        fast_stopped=True,
        fast_emitted_done=True,
        premature_done=True,
        verify_ok=True,
    ) == (True, "premature_done")

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.dry_run = True

    llm = _ScriptedLLM(
        fast_steps=[
            "click 200 200",
            'done "round 1 started"',
            "click 220 220",
            "click 240 240",
            'done "all steps finished"',
        ],
        reflect_replies=[
            json.dumps({
                "task_completed": False,
                "should_continue": True,
                "next_action_plan": "continue interacting until complete",
            }),
            json.dumps({
                "task_completed": True,
                "should_continue": False,
                "next_action_plan": "",
            }),
        ],
    )
    rt = SkyDiveRuntime(cfg, llm=llm, executor=_FakeExecutor(), frame_provider=lambda seq: _frame(seq))
    res = asyncio.run(rt.submit_text("Complete the interactive multi-step task"))
    assert res["status"] == "completed"
    assert res["total_steps"] == 5
    assert llm.reflect_calls >= 1


def test_prune_old_images_keeps_latest_6_turns() -> None:
    cfg = ContextConfig(max_retained_images=6)
    mem = SharedKVCacheMemory32K("system prompt", cfg)
    # Within hysteresis window (<=90 turns), prefix stays immutable for 100% KV cache hits.
    for i in range(1, 11):
        mem.append_user(f"turn {i} note", frame=_frame(i), tag=f"t{i}")
        mem.append_assistant(f"ok {i}", tag=f"a{i}")
    assert mem.stats()["attached_images"] == 10
    # Crossing high-water mark (>90) prunes older turns in one batch down to 6.
    for i in range(11, 92):
        mem.append_user(f"turn {i} note", frame=_frame(i), tag=f"t{i}")
        mem.append_assistant(f"ok {i}", tag=f"a{i}")
    assert mem.stats()["attached_images"] == 6
    msgs = mem.messages()
    user_msgs = [m for m in msgs if m["role"] == "user"]
    assert len(user_msgs) == 91

    for i in range(85):
        m = user_msgs[i]
        assert isinstance(m["content"], str)
        assert f"turn {i + 1} note" in m["content"]
        assert f"[archived frame seq={i + 1}]" in m["content"]

    for i in range(85, 91):
        m = user_msgs[i]
        assert isinstance(m["content"], list)
        assert any(p.get("type") == "image_url" for p in m["content"])


def test_working_memory_sync_from_reflection_json() -> None:
    plain = json.dumps({"task_completed": False, "should_continue": True, "next_action_plan": "click 10 20"})
    assert parse_reflection_json(plain).should_continue is True
    assert parse_memory_updates(plain) == {}

    rich = json.dumps({
        "task_completed": False,
        "should_continue": True,
        "next_action_plan": "click 100 200",
        "memory": {
            "entities": {"slot_a": "blue", "target_xy": [100, 200]},
            "constraints": ["hold until told to release"],
            "pin": "initial layout mapped",
        },
    })
    assert parse_reflection_json(rich).next_action_plan == "click 100 200"
    updates = parse_memory_updates(rich)
    wm = WorkingMemory()
    assert apply_memory_updates(wm, updates, source="system2") == 4
    assert wm.get_entity("slot_a") == "blue"
    assert "hold until told to release" in wm.list_constraints()
    assert wm.get_pinned_frame("reflect_pin") is not None

    llm = _ScriptedLLM(fast_steps=[], reflect_replies=[rich])
    mem = SharedKVCacheMemory32K("sys", ContextConfig())
    reflector = PostActionReflector(llm)
    report = asyncio.run(
        reflector.evaluate(
            goal="remember mapping",
            step=4,
            action_results=[],
            memory=mem,
            post_action_frame=_frame(4),
            history_path="history.txt",
        )
    )
    assert report.memory_updates["entities"]["slot_a"] == "blue"


def test_prompts_have_general_guidance_and_no_task_hardcoding() -> None:
    prompt = build_system_prompt("linux", coord_space="pixel")
    for token in (
        "track_start",
        "track_follow",
        "hold_track",
        "track_stop",
        "watch_cue",
        'action="press KEY"',
        "audio_match",
        "rhythm_follow",
        "intent=direct_stop|negated_stop|quoted_speech|other_addressee|self_correction",
        "mouse_down X Y",
        "mouse_up",
        '"memory"',
    ):
        assert token in prompt, f"missing prompt token: {token}"
