"""Wave 10 tests: reflex recursion fix, capability binder cleanup, click stop guard, and hold_key."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.arena_browser import ArenaBrowser
from skydive_agent.actions.inline_splitter import split_chained_commands
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.capability_binder import _extract_repeat_key, bind_goal_capabilities
from skydive_agent.agent.reflex_bridge import ReflexBridge
from skydive_agent.api.skydive_session import (
    SkydiveAppSession,
    _SkydiveWireExecutor,
    translate_command_to_skydive,
)
from skydive_agent.types import ActionCommand, ScreenFrame


class _FakeAudioReflex:
    def __init__(self) -> None:
        self.on_match = None
        self.on_key_trigger = None
        self.rhythm_bpm: float | None = None
        self.cleared = False

    def register_melody(self, *_args, **_kwargs) -> None:
        pass

    def start_rhythm(self, _cb, *, bpm: float | None = None, phase_offset_ms: float = 0.0) -> None:
        self.rhythm_bpm = bpm

    def stop_rhythm(self) -> None:
        pass

    def clear_all(self) -> None:
        self.cleared = True


def test_ensure_audio_callbacks_no_self_recursion() -> None:
    prev_hits: list[str] = []
    emitted: list[str] = []
    audio = _FakeAudioReflex()
    audio.on_match = lambda ev: prev_hits.append(f"match:{ev.name}")
    audio.on_key_trigger = lambda key, idx, _t: prev_hits.append(f"key:{key}:{idx}")

    bridge = ReflexBridge(audio_reflex=audio, fast_action_cb=emitted.append)
    bridge._melody_actions["REF"] = "press a"

    # Calling repeatedly must NOT re-wrap bound methods (previously `is not` caused infinite recursion).
    for _ in range(5):
        bridge._ensure_audio_callbacks()

    assert bridge._prev_on_match != bridge._handle_audio_match
    assert bridge._prev_on_key != bridge._handle_rhythm_key

    audio.on_match(SimpleNamespace(name="REF"))
    audio.on_key_trigger("z", 1, 0.0)

    assert emitted == ["press a", "press z"]
    assert prev_hits == ["match:REF", "key:z:1"]


def test_dispatch_line_strips_brackets() -> None:
    audio = _FakeAudioReflex()
    bridge = ReflexBridge(audio_reflex=audio)
    res = bridge.dispatch_line("rhythm_follow key=x [bpm=84]")
    assert res.handled and res.ok
    assert audio.rhythm_bpm == 84.0


def test_emit_fast_reentrancy_guard() -> None:
    calls: list[str] = []
    bridge = ReflexBridge()

    def _reentrant_cb(line: str) -> None:
        calls.append(line)
        bridge._emit_fast("nested")

    bridge.set_fast_action_cb(_reentrant_cb)
    bridge._emit_fast("outer")
    assert calls == ["outer"]

    # Guard must reset after callback returns so subsequent calls still fire.
    bridge._emit_fast("after")
    assert calls == ["outer", "after"]


def test_clear_all_resets_prev_audio_callbacks() -> None:
    audio = _FakeAudioReflex()
    audio.on_match = lambda _ev: None
    audio.on_key_trigger = lambda _k, _i, _t: None
    bridge = ReflexBridge(audio_reflex=audio)
    bridge._ensure_audio_callbacks()
    assert bridge._prev_on_match is not None
    assert bridge._prev_on_key is not None

    bridge.clear_all()
    assert bridge._prev_on_match is None
    assert bridge._prev_on_key is None
    assert audio.cleared is True


def test_capability_binder_hints_have_no_hardcoded_space_or_enter() -> None:
    goal = (
        "When the light flashes, react to the melody and follow the rhythm bpm "
        "by repeatedly tapping the button."
    )
    out = bind_goal_capabilities(goal)
    joined = "\n".join(out["hints"])
    assert "<HUD_KEY>" in joined
    assert "<BPM>" in joined
    assert "press space" not in joined.lower()
    assert "press enter" not in joined.lower()
    assert "key=space" not in joined.lower()


def test_extract_repeat_key_expanded_patterns_and_selective_stop() -> None:
    assert _extract_repeat_key("Press A or click Go whenever it turns green.") == "a"
    assert _extract_repeat_key("Start charging, then press E.") == "e"
    assert _extract_repeat_key("Press F whenever it lights up.") == "f"

    out_distinct = bind_goal_capabilities(
        "You are Nova. Press A or click Go whenever it turns green. "
        "When Nova is told to stop, press Space."
    )
    assert out_distinct["deferred"] == ['auto_repeat action="press a" interval_ms=340']

    out_same = bind_goal_capabilities(
        "You are Nova. Press Space or click Stop whenever you are told to stop."
    )
    assert out_same["deferred"] == []


def test_audio_stop_guard_suppresses_click_and_double_click() -> None:
    sess = object.__new__(SkydiveAppSession)
    sess.runtime = SimpleNamespace()
    sess.mode = "drive"
    sess._audio_stop_guard_until = time.monotonic() + 2.0
    sess._audio_stop_action = "press space"
    sess._resolved_target = lambda: "macos"  # type: ignore[method-assign]
    sess.latest_app_frame = None
    sess.base_runtime = SimpleNamespace(
        cfg=SimpleNamespace(agent=SimpleNamespace(coord_space="normalized", display_target="primary"))
    )
    ex = _SkydiveWireExecutor(sess)

    for verb, args in (
        ("click", {"x": 500, "y": 500}),
        ("double_click", {"x": 500, "y": 500}),
        ("press", {"keys": ["enter"]}),
        ("hotkey", {"keys": ["ctrl", "a"]}),
        ("hold_key", {"key": "a", "ms": 400}),
    ):
        res = asyncio.run(ex.execute(ActionCommand(verb=verb, args=args, raw=verb), None))
        assert res.ok and res.simulated and res.error == "suppressed_post_audio_stop"


def test_hold_key_parse_split_clamp_translate_and_execute() -> None:
    cmd = parse_action_line("hold_key Space 650")
    assert cmd is not None and cmd.verb == "hold_key"
    assert cmd.args == {"key": "space", "ms": 650}

    assert parse_action_line("hold_key a 10").args["ms"] == 50  # type: ignore[union-attr]
    assert parse_action_line("hold_key a 9999").args["ms"] == 3000  # type: ignore[union-attr]
    assert parse_action_line("hold_key arrowup").args == {"key": "arrowup", "ms": 300}  # type: ignore[union-attr]

    segs = split_chained_commands("hold_key space 250 wait 100 click 50 60")
    assert segs == ["hold_key space 250", "wait 100", "click 50 60"]

    frame = ScreenFrame(jpeg_bytes=b"", width=1280, height=800, ts=0.0)
    wire, target = translate_command_to_skydive(cmd, frame)
    assert wire == "hold_key space 650"
    assert target is None

    wire_clamped, _ = translate_command_to_skydive(
        ActionCommand(verb="hold_key", args={"key": "d", "ms": 5}, raw="hold_key d 5"),
        frame,
    )
    assert wire_clamped == "hold_key d 50"

    events: list[tuple[str, object]] = []

    class _FakeKeyboard:
        def down(self, key: str) -> None:
            events.append(("down", key))

        def up(self, key: str) -> None:
            events.append(("up", key))

    browser = ArenaBrowser()
    browser.page = SimpleNamespace(mouse=SimpleNamespace(), keyboard=_FakeKeyboard())

    with patch("benchmarks.arena_browser.time.sleep", side_effect=lambda s: events.append(("sleep", round(s, 3)))):
        ok, err = browser.execute_command("hold_key space 250")
        assert ok and err is None
        ok2, err2 = browser.execute_command("hold_key left 9999")
        assert ok2 and err2 is None
        ok3, err3 = browser.execute_command("hold_key a 1")
        assert ok3 and err3 is None
        ok4, err4 = browser.execute_command("hold_key")
        assert not ok4 and err4 == "missing_key"

    assert events == [
        ("down", "Space"), ("sleep", 0.25), ("up", "Space"),
        ("down", "ArrowLeft"), ("sleep", 3.0), ("up", "ArrowLeft"),
        ("down", "a"), ("sleep", 0.05), ("up", "a"),
    ]
