"""Unit tests for inline command splitting, parser guards, memory calibration, and runtime loop fixes."""
from __future__ import annotations

import asyncio
import io
import json
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.actions.inline_splitter import split_chained_commands
from skydive_agent.actions.parser import LineActionParser, parse_action_line
from skydive_agent.agent.prompts import build_system_prompt
from skydive_agent.agent.reflector import PostActionReflector, parse_reflection_json, parse_reflex_commands
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.agent.runtime_reflect import should_trigger_slow_reflect
from skydive_agent.config import AppConfig, ContextConfig
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="JPEG", quality=70)
    return buf.getvalue()


def _frame(seq: int, width: int = 1280, height: int = 720, ts: float = 100.0) -> ScreenFrame:
    c = ((seq * 41) % 250, (seq * 79) % 250, (seq * 113) % 250)
    return ScreenFrame(jpeg_bytes=_jpeg_bytes(c), width=width, height=height, seq=seq, ts=ts)


def test_split_chained_click_type_press() -> None:
    line = 'click 860 540 type "91" press tab click 860 580 type "92"'
    assert split_chained_commands(line) == [
        "click 860 540",
        'type "91"',
        "press tab",
        "click 860 580",
        'type "92"',
    ]

    line2 = 'type "3495" press tab type "86" press tab click 660 580'
    assert split_chained_commands(line2) == [
        'type "3495"',
        "press tab",
        'type "86"',
        "press tab",
        "click 660 580",
    ]


def test_split_preserves_quotes_escapes_and_unquoted_prose() -> None:
    assert split_chained_commands('say "Don\'t click now, press enter later"') == [
        'say "Don\'t click now, press enter later"'
    ]
    assert split_chained_commands('type "hello world"') == ['type "hello world"']
    assert split_chained_commands("say Don't click now press enter later") == [
        "say Don't click now press enter later"
    ]
    assert split_chained_commands('type "escaped \\" quote click 1 2" press enter') == [
        'type "escaped \\" quote click 1 2"',
        "press enter",
    ]
    assert split_chained_commands('say "All set!" click 10 20') == [
        'say "All set!"',
        "click 10 20",
    ]
    assert split_chained_commands('click 10 20 watch_cue kind=color_flash action="press space"') == [
        "click 10 20",
        'watch_cue kind=color_flash action="press space"',
    ]
    assert split_chained_commands("# comment click 1 2") == ["# comment click 1 2"]


def test_parser_button_validation_and_line_action_parser_splitting() -> None:
    bad_btn = parse_action_line("click 860 540 type")
    assert bad_btn is not None
    assert "button" not in bad_btn.args

    for btn in ("left", "right", "middle"):
        ok_btn = parse_action_line(f"click 860 540 {btn}")
        assert ok_btn is not None
        assert ok_btn.args["button"] == btn

    parser = LineActionParser()
    cmds = parser.feed('click 860 540 type "91" press tab click 860 580 type "92"\n')
    assert [c.verb for c in cmds] == ["click", "type", "press", "click", "type"]
    assert cmds[0].args == {"x": 860, "y": 540}
    assert cmds[1].args == {"text": "91"}
    assert cmds[2].args == {"keys": ["tab"]}
    assert cmds[3].args == {"x": 860, "y": 580}
    assert cmds[4].args == {"text": "92"}


def test_visual_diff_threshold_lowered_to_004() -> None:
    assert should_trigger_slow_reflect(
        reflect_mode="smart",
        fast_stopped=True,
        repeated_same_action=True,
        cycle_len=1,
        visual_diff_ratio=0.004,
    ) == (False, "no_reflect_trigger")

    assert should_trigger_slow_reflect(
        reflect_mode="smart",
        fast_stopped=True,
        repeated_same_action=True,
        cycle_len=1,
        visual_diff_ratio=0.003,
    ) == (True, "cycle_or_stuck")


def test_reflector_parses_optional_reflexes() -> None:
    raw = json.dumps(
        {
            "task_completed": False,
            "should_continue": True,
            "next_action_plan": "wait for trigger",
            "reflexes": ['watch_cue kind=color_flash action="press space"', "  ", 123],
        }
    )
    decision = parse_reflection_json(raw)
    assert decision.should_continue is True
    assert parse_reflex_commands(raw) == ['watch_cue kind=color_flash action="press space"']

    class _ReflectLLM:
        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            return LLMCallResult(content=raw, reasoning_content="", elapsed_ms=3.0, usage={})

    mem = SharedKVCacheMemory32K("sys", ContextConfig())
    reflector = PostActionReflector(_ReflectLLM())
    report = asyncio.run(
        reflector.evaluate(
            goal="arm cue",
            step=2,
            action_results=[],
            memory=mem,
            post_action_frame=_frame(2),
            history_path="history.txt",
        )
    )
    assert report.reflexes == ['watch_cue kind=color_flash action="press space"']


def test_image_token_calibration_and_maybe_block_evict_uses_reported_prompt_tokens() -> None:
    cfg = ContextConfig()
    assert cfg.evict_target_ratio == 0.15
    assert cfg.image_token_estimate == 480

    fr = _frame(1, width=1920, height=1080)
    assert fr.estimate_image_tokens() <= 480
    assert fr.estimate_image_tokens(900) <= 512

    mem_cfg = ContextConfig(
        max_tokens=16000,
        reserve_output_tokens=2000,
        evict_high_ratio=0.90,
        evict_target_ratio=0.25,
        max_retained_images=0,
    )
    mem = SharedKVCacheMemory32K("system prompt", mem_cfg)
    # Report real prompt tokens well below 85% of input_budget (14000 * 0.85 = 11900)
    mem.record_usage({"prompt_tokens": 5000})

    # After reporting prompt_tokens=5000, appending 40 large image turns MUST trigger eviction
    # once reported_est = last_reported + tokens_added_since_report crosses 85% of input_budget.
    evicted_any = False
    for i in range(40):
        evicted_any |= mem.append_user("x" * 1600, frame=_frame(i + 1), tag=f"u{i}")
        mem.append_assistant("ok", tag=f"a{i}")
    assert evicted_any is True

    # Reporting real prompt_tokens above 85% of input_budget also triggers eviction immediately.
    mem.record_usage({"prompt_tokens": 13000})
    assert mem.append_user("x" * 1600, frame=_frame(99), tag="u_final") is True


def test_prompts_document_one_cmd_per_line_reflexes_and_schema() -> None:
    prompt = build_system_prompt("linux", coord_space="normalized")
    for token in (
        "strictly ONE command per line",
        "hotkey ctrl+a",
        "watch_audio",
        "auto_repeat",
        "audio_capture",
        "multi_track_auto",
        "hold_track",
        "track_stop",
        "watch_cue",
        "draw_path",
        "rhythm_follow",
        "reflex_clear",
        '"reflexes"',
    ):
        assert token in prompt, f"missing prompt token: {token}"


def test_runtime_live_audio_done_guard_and_deictic_frames(tmp_path) -> None:
    class _FakeExecutor:
        async def execute(self, cmd: ActionCommand, frame: ScreenFrame | None = None) -> ActionResult:
            return ActionResult(command=cmd, ok=True, elapsed_ms=1.0, simulated=True)

    class _ScriptedLLM:
        def __init__(self) -> None:
            self.fast_calls = 0
            self.reflect_calls = 0
            self.seen_prompts: list[str] = []
            self.last_ttft_ms = 1.0
            self.last_usage: dict[str, Any] = {}

        async def detect_max_model_len(self) -> int | None:
            return None

        async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
            self.fast_calls += 1
            last_content = messages[-1]["content"]
            txt = (
                " ".join(p.get("text", "") for p in last_content if isinstance(p, dict) and p.get("type") == "text")
                if isinstance(last_content, list)
                else str(last_content)
            )
            self.seen_prompts.append(txt)
            if self.fast_calls == 1:
                yield "click 100 100"
            elif self.fast_calls == 2:
                yield 'done "finished early"'
            else:
                yield 'done "handled update"'

        async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
            self.reflect_calls += 1
            if self.reflect_calls == 1:
                # Simulate new live audio arriving right before done is accepted.
                rt.push_live_stream_update(speech="Hold on, also check that button")
            return LLMCallResult(
                content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}),
                reasoning_content="",
                elapsed_ms=2.0,
                usage={},
            )

    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    cfg.agent.reflect_mode = "smart"
    cfg.agent.dry_run = True

    llm = _ScriptedLLM()
    rt = SkyDiveRuntime(cfg, llm=llm, executor=_FakeExecutor(), frame_provider=lambda seq: _frame(seq, ts=100.0 + seq))
    # Queue an older deictic frame with ts=1.0 (must NOT be filtered out by min_ts).
    old_df = _frame(900, ts=1.0)
    rt.push_deictic_frames([(old_df, "-2.0s")])

    orig_submit = rt.submit_text

    async def _run() -> dict[str, Any]:
        # Push deictic frame right after submit_text clears old state by hooking step 1 via live update
        async def _inject() -> None:
            await asyncio.sleep(0.0)
            rt.push_deictic_frames([(old_df, "-2.0s")])

        t = asyncio.create_task(_inject())
        res = await orig_submit("Perform the task and finish")
        await t
        return res

    res = asyncio.run(_run())
    assert res["status"] == "completed"
    # Reflect ran twice because live-audio done guard blocked the first task_completed=True.
    assert llm.reflect_calls >= 2
    assert any("Deictic context frames attached" in p and "-2.0s" in p for p in llm.seen_prompts)
