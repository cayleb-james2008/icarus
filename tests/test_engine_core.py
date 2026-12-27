"""Tests for Wave 3 engine core: priority GPU arbiter, router, blackboard, reflex bridge, CDP."""
from __future__ import annotations

import asyncio
import json
import threading

import httpx
import numpy as np
import pytest

from skydive_agent.actions.browser_cdp import BrowserCDPHelper
from skydive_agent.agent.reflex_bridge import ReflexBridge
from skydive_agent.context.working_memory import WorkingMemory
from skydive_agent.decision.fast_router import SkydiveDecisionRouter, should_skip_slow_reflect
from skydive_agent.decision.gpu_arbiter import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_NORMAL,
    gpu_slot,
)
from skydive_agent.decision.grounder_client import (
    GroundGUIClient,
    GroundResult,
    parse_groundgui_output,
    resolve_prompt_schema,
)
from skydive_agent.decision.systemone_client import SYSTEMONE_ROUTES, TriageDecision
from skydive_agent.perception.audio_reflex import AudioReflexEngine
from skydive_agent.perception.object_tracker import VisualTracker
from skydive_agent.perception.path_planner import VisualPathPlanner
from skydive_agent.perception.visual_trigger import VisualTriggerEngine
from skydive_agent.types import ScreenFrame


def _frame() -> ScreenFrame:
    return ScreenFrame(seq=1, ts=0.0, width=1000, height=1000, jpeg_bytes=b"\xff\xd8\xff\xd9", display_bounds=(0, 0, 1000, 1000))


def test_gpu_arbiter_strict_priority_and_fifo() -> None:
    async def run() -> None:
        order: list[str] = []
        gate = asyncio.Event()

        async def holder() -> None:
            async with gpu_slot(PRIORITY_NORMAL):
                order.append("holder")
                await gate.wait()

        async def waiter(name: str, prio: int) -> None:
            async with gpu_slot(prio):
                order.append(name)

        t_hold = asyncio.create_task(holder())
        await asyncio.sleep(0.01)
        tasks = [
            asyncio.create_task(waiter("low1", PRIORITY_LOW)),
            asyncio.create_task(waiter("norm1", PRIORITY_NORMAL)),
            asyncio.create_task(waiter("high1", PRIORITY_HIGH)),
            asyncio.create_task(waiter("low2", PRIORITY_LOW)),
            asyncio.create_task(waiter("high2", PRIORITY_HIGH)),
        ]
        await asyncio.sleep(0.02)
        gate.set()
        await asyncio.gather(t_hold, *tasks)
        assert order == ["holder", "high1", "high2", "norm1", "low1", "low2"]

    asyncio.run(run())


def test_systemone_routes_and_grounder_schemas() -> None:
    expected = {
        "gui_click", "gui_type", "gui_press", "gui_drag", "gui_scroll",
        "overlay_point", "reflex_track", "reflex_cue", "selective_stop",
        "cli_task", "visual_qa", "multi_step", "noop",
    }
    assert expected.issubset(set(SYSTEMONE_ROUTES))

    assert resolve_prompt_schema("auto", "GroundGUI-8B") == "groundgui"
    assert resolve_prompt_schema("auto", "MAI-UI-8B") == "mai_ui"
    assert resolve_prompt_schema("mai_ui", "anything") == "mai_ui"
    with pytest.raises(ValueError):
        resolve_prompt_schema("invalid", "x")

    assert parse_groundgui_output("<point>420 680</point>", "click") == ("click", 420, 680)
    assert parse_groundgui_output(
        '<tool_call>{"name": "mobile_use", "arguments": {"action": "click", "coordinate": [250, 750]}}</tool_call>'
    ) == ("click", 250, 750)
    client = GroundGUIClient(prompt_schema="mai_ui")
    assert client._effective_schema() == "mai_ui"


def test_fast_router_multistep_and_skip_reflect() -> None:
    class _FakeS1:
        base_url = "http://127.0.0.1:18495"
        last_elapsed_ms = 120.0

        def __init__(self, decision: TriageDecision) -> None:
            self.decision = decision
            self.seen_priority: int | None = None

        async def is_ready(self, *, max_age_s: float = 3.0) -> bool:
            return True

        async def triage_turn(self, *args, **kwargs):
            self.seen_priority = kwargs.get("priority")
            return self.decision

        async def aclose(self) -> None:
            pass

    class _FakeG:
        base_url = "http://127.0.0.1:18496"
        last_elapsed_ms = 300.0
        prompt_schema = "auto"
        model_name = "skydive-grounder"

        async def is_ready(self, *, max_age_s: float = 3.0) -> bool:
            return True

        async def ground_action(self, *args, **kwargs):
            return GroundResult(500, 500, "left_click", "", 300.0)

        async def aclose(self) -> None:
            pass

    async def run() -> None:
        s1 = _FakeS1(TriageDecision("gui_click", 0.95, "safe", 0.99, True, 1.0, 320, 480, 0.95, 120.0))
        router = SkydiveDecisionRouter(systemone=s1, grounder=_FakeG())
        plan = await router.try_fast_turn("click Next", _frame(), step_index=3)
        assert plan.handled and plan.step_index == 3 and plan.command_lines == ["click 320 480"]
        assert s1.seen_priority == PRIORITY_HIGH
        assert router.stats["multistep_fast_hits"] == 1

        s2 = _FakeS1(TriageDecision("reflex_track", 0.90, "safe", 0.99, True, 1.0, None, None, 0.0, 110.0))
        r2 = SkydiveDecisionRouter(systemone=s2, grounder=_FakeG())
        p2 = await r2.try_fast_turn("track the moving icon", _frame(), step_index=2)
        assert not p2.handled and "track_start" in p2.router_hint

    asyncio.run(run())
    assert should_skip_slow_reflect([{"ok": True, "summary": "clicked"}], 0, "click") is True
    assert should_skip_slow_reflect([], 2, "follow target") is True
    assert should_skip_slow_reflect([{"ok": False, "summary": "timeout"}], 2, "follow") is False
    assert should_skip_slow_reflect([{"ok": True, "summary": "escalate to bash"}], 0, "ls") is False
    assert should_skip_slow_reflect([], 0, "unknown") is False


def test_working_memory_thread_safe_and_digest_bounds() -> None:
    wm = WorkingMemory(max_partner_edits=3)
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for j in range(25):
                wm.set_entity(f"e_{idx}_{j}", j, source="t")
                wm.record_partner_edit(f"edit {idx}-{j}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(wm.partner_edits) == 3

    wm.add_constraint("stay read-only")
    wm.push_goal("finish check")
    wm.pin_frame("before_click", summary="modal closed", timestamp=12.5)
    digest = wm.render_digest(max_chars=180)
    assert len(digest) <= 180
    assert "Constraints: stay read-only" in digest
    assert "Pending goals: finish check" in digest


def test_reflex_bridge_all_commands() -> None:
    wm = WorkingMemory()
    tracker = VisualTracker()
    triggers = VisualTriggerEngine()
    planner = VisualPathPlanner()
    audio = AudioReflexEngine()
    bridge = ReflexBridge(
        tracker=tracker, triggers=triggers, planner=planner,
        audio_reflex=audio, working_memory=wm,
    )

    h, ok, summary, actions = bridge.dispatch("track_start", {"x": 50, "y": 60, "target_id": "t1", "label": "ball"})
    assert h and ok and "t1" in summary and actions == []

    h, ok, _, actions = bridge.dispatch_line("track_follow target_id=t1 action=click")
    assert h and ok and actions == ["click 50 60"]

    h, ok, _, _ = bridge.dispatch("watch_cue", {"kind": "motion_spike", "threshold": 12.0, "rule_id": "r1"})
    assert h and ok and bridge.active_reflex_count() >= 2

    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[15:25, 18:22] = 1
    h, ok, _, actions = bridge.dispatch("draw_path", {"obstacle_mask": mask, "start": (5, 20), "goal": (35, 20)})
    assert h and ok and len(actions) >= 1 and actions[0].startswith(("stroke ", "drag "))

    h, ok, _, _ = bridge.dispatch("audio_match", {"name": "motif", "contour_or_pcm": [60, 64, 67]})
    assert h and ok

    h, ok, _, _ = bridge.dispatch("rhythm_follow", {"key_or_cb": lambda *_: None, "bpm": 120.0})
    assert h and ok and audio.rhythm_active
    h, ok, _, _ = bridge.dispatch("rhythm_follow", {"stop": True})
    assert h and ok and not audio.rhythm_active

    h, ok, _, _ = bridge.dispatch_line('pin_memory name=ref1 summary="start state"')
    assert h and ok and wm.get_pinned_frame("ref1") is not None

    h, ok, _, _ = bridge.dispatch("not_a_cmd", {})
    assert not h and not ok


def test_browser_cdp_opt_in_and_loopback_only() -> None:
    with pytest.raises(ValueError):
        BrowserCDPHelper(enabled=True, host="example.com")

    async def run() -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                content=json.dumps([
                    {"id": "1", "type": "page", "title": "Docs", "url": "https://example.org", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1"},
                    {"id": "2", "type": "background_page", "title": "BG", "url": "chrome-extension://abc"},
                ]),
                headers={"content-type": "application/json"},
            )

        disabled = BrowserCDPHelper(enabled=False, transport=httpx.MockTransport(handler))
        assert await disabled.list_tabs() == []
        assert await disabled.get_active_tab_url() is None
        assert await disabled.inspect_dom_summary() is None
        assert calls == 0

        enabled = BrowserCDPHelper(enabled=True, host="127.0.0.1", port=9222, transport=httpx.MockTransport(handler))
        tabs = await enabled.list_tabs()
        assert len(tabs) == 1 and tabs[0].url == "https://example.org"
        assert await enabled.get_active_tab_url() == "https://example.org"
        dom = await enabled.inspect_dom_summary("1")
        assert dom is not None and dom.has_debugger_ws is True and dom.title == "Docs"
        await enabled.aclose()

    asyncio.run(run())
