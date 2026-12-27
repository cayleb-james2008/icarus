"""Wave 9 tests for deferred auto_repeat binding and race-free direct_stop pause."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from skydive_agent.agent.capability_binder import _extract_repeat_key, bind_goal_capabilities
from skydive_agent.agent.reflex_bridge import ReflexBridge
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.non_speech import NonSpeechAnalyzer
from skydive_agent.context.working_memory import WorkingMemory
from skydive_agent.perception.audio_reflex import AudioReflexEngine
from skydive_agent.perception.intent_filter import SelectiveSpeechFilter


def test_extract_repeat_key_patterns() -> None:
    assert _extract_repeat_key("Press Return repeatedly to score.") == "enter"
    assert _extract_repeat_key("Keep pressing Enter until done.") == "enter"
    assert _extract_repeat_key("Tap the space repeatedly.") == "space"
    assert _extract_repeat_key("Repeatedly press a to advance.") == "a"
    assert _extract_repeat_key("Hit Tab repeatedly.") == "tab"
    assert _extract_repeat_key("Just wait and click Start.") is None


def test_bind_defers_auto_repeat_when_distinct_from_stop_key() -> None:
    sf = SelectiveSpeechFilter(agent_names=("icarus",))
    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(use_swift_f0=False), speech_filter=sf)
    wm = WorkingMemory()
    bridge = ReflexBridge(audio_reflex=engine, working_memory=wm)

    goal = "You are Nova. Press Enter repeatedly to charge. When Nova is told to stop, press Space."
    out = bind_goal_capabilities(goal, reflex_bridge=bridge, working_memory=wm)

    assert out["deferred"] == ['auto_repeat action="press enter" interval_ms=340']
    assert not engine.auto_repeat_active
    assert len(out["armed"]) == 1
    assert 'action="press space"' in out["armed"][0]
    expected_note = (
        "Tier 0.5 auto_repeat presses enter automatically and watch_audio stops automatically; "
        "emit wait 800 to observe and let reflexes run unless clicking a button."
    )
    assert expected_note in out["constraints"]
    assert expected_note in wm.constraints


def test_bind_does_not_defer_when_repeat_key_equals_stop_key() -> None:
    out = bind_goal_capabilities("Keep pressing space. Press space when Nova is told to stop.")
    assert out["deferred"] == []


def test_bind_empty_goal_includes_deferred_key() -> None:
    assert bind_goal_capabilities("") == {"armed": [], "deferred": [], "hints": [], "constraints": []}


def test_eval_audio_watch_pauses_before_fire_even_when_inactive() -> None:
    events: list[tuple[str, float]] = []
    sf = SelectiveSpeechFilter(agent_names=("nova",))
    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(use_swift_f0=False), speech_filter=sf)
    orig_pause = engine.pause_auto_repeat

    def _spy_pause(seconds: float) -> None:
        events.append(("pause", seconds))
        orig_pause(seconds)

    def _spy_fire(_rid: str, _act: str, _txt: str) -> None:
        events.append(("fire", 0.0))

    engine.pause_auto_repeat = _spy_pause  # type: ignore[method-assign]
    engine.on_audio_watch_fire = _spy_fire
    engine.register_audio_watch("w0", intent="direct_stop", action="press space", addressee="nova", cooldown_s=1.0)

    assert not engine.auto_repeat_active
    hits = engine.eval_audio_watch("Nova, stop!", t_mono=5.0)
    assert hits == [("w0", "press space")]
    assert len(events) == 2
    assert events[0][0] == "pause" and events[0][1] >= 3.5
    assert events[1][0] == "fire"


def test_reflex_bridge_auto_repeat_uses_3_5s_stop_pause() -> None:
    captured: dict[str, object] = {}

    class _FakeAudioReflex:
        def start_auto_repeat(self, cb, *, interval_ms: float = 350.0, pause_s_on_stop: float = 2.0) -> None:
            captured["interval_ms"] = interval_ms
            captured["pause_s_on_stop"] = pause_s_on_stop

        def stop_auto_repeat(self) -> None:
            pass

    bridge = ReflexBridge(audio_reflex=_FakeAudioReflex())
    res = bridge.dispatch_line('auto_repeat action="press enter" interval_ms=340')
    assert res.ok
    assert captured == {"interval_ms": 340, "pause_s_on_stop": 3.5}


def test_session_stop_guard_pauses_first_and_blocks_stray_fast_actions() -> None:
    order: list[str] = []
    sent: list[str] = []

    class _FakeAudioReflex:
        def pause_auto_repeat(self, seconds: float) -> None:
            order.append(f"pause:{seconds}")

    class _FakeRT:
        def push_live_stream_update(self, *, speech: str | None = None, frame=None) -> None:
            order.append("note")

    sess = object.__new__(SkydiveAppSession)
    sess.runtime = SimpleNamespace(audio_reflex=_FakeAudioReflex(), push_live_stream_update=_FakeRT().push_live_stream_update)
    sess.mode = "drive"
    sess.latest_app_seq = 1
    sess._cmd_serial = 0
    sess._audio_stop_guard_until = 0.0
    sess._audio_stop_action = ""

    async def _run() -> None:
        sess._loop = asyncio.get_running_loop()

        async def _capture_cmd(item: dict[str, object]) -> None:
            line = str(item.get("line", ""))
            order.append(f"send:{line}")
            sent.append(line)

        sess._send_fast_cmd = _capture_cmd  # type: ignore[method-assign]
        sess._handle_audio_watch_fire("watch_0", "press space", "Nova, stop!")
        sess.dispatch_fast_action("press enter")
        sess.dispatch_fast_action("press space")
        await asyncio.sleep(0)

    asyncio.run(_run())
    assert order[0] == "pause:3.5"
    assert order[1] == "note"
    assert sent == ["press space", "press space"]
    assert "press enter" not in sent
    assert sess._audio_stop_guard_until > time.monotonic() + 1.5
