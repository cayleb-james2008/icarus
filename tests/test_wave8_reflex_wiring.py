"""Wave 8 tests for ReflexBridge <-> AudioReflexEngine wiring, cross-sentence binding, and exact-once stop guard."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from skydive_agent.agent.capability_binder import bind_goal_capabilities
from skydive_agent.agent.reflex_bridge import ReflexBridge
from skydive_agent.api.session_audio import DesktopAudioRouter
from skydive_agent.api.skydive_session import SkydiveAppSession, _SkydiveWireExecutor
from skydive_agent.audio.non_speech import NonSpeechAnalyzer
from skydive_agent.context.working_memory import WorkingMemory
from skydive_agent.perception.audio_reflex import AudioReflexEngine
from skydive_agent.perception.intent_filter import SelectiveSpeechFilter, SpeechIntent
from skydive_agent.types import ActionCommand


class _FakeASR:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.calls = 0

    async def transcribe(self, _pcm: bytes, _sr: int) -> SimpleNamespace:
        txt = self._texts[min(self.calls, len(self._texts) - 1)]
        self.calls += 1
        return SimpleNamespace(text=txt)


def _pcm16k_loud(duration_s: float = 0.45, sr: int = 16000, freq_hz: float = 330.0) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    wav = 0.4 * np.sin(2.0 * np.pi * freq_hz * t)
    return np.clip(wav * 32767.0, -32768, 32767).astype("<i2").tobytes()


def test_add_agent_name_and_cross_sentence_auto_arm() -> None:
    sf = SelectiveSpeechFilter(agent_names=("icarus",))
    assert sf.classify("Zephyr, stop!").intent == SpeechIntent.OTHER_ADDRESSEE
    sf.add_agent_name("Zephyr")
    assert sf.classify("Zephyr, stop!").intent == SpeechIntent.DIRECT_STOP

    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(use_swift_f0=False), speech_filter=sf)
    wm = WorkingMemory()
    bridge = ReflexBridge(audio_reflex=engine, working_memory=wm)
    goal = (
        "You are Nova. Keep pressing Enter. "
        "Press Space or click Stop immediately when told to stop. "
        "Press and hold to cover the box, then let go."
    )
    out = bind_goal_capabilities(goal, reflex_bridge=bridge, working_memory=wm)
    assert len(out["armed"]) == 1
    assert "addressee=Nova" in out["armed"][0]
    assert 'action="press space"' in out["armed"][0]
    assert any("hold_track" in h for h in out["hints"])
    assert "nova" in sf.agent_names
    assert engine.has_audio_watches()


def test_persona_ignored_non_names() -> None:
    sf = SelectiveSpeechFilter(agent_names=("icarus",))
    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(use_swift_f0=False), speech_filter=sf)
    bridge = ReflexBridge(audio_reflex=engine)
    out = bind_goal_capabilities("You are Playing a game. Press Space when told to stop.", reflex_bridge=bridge)
    assert "playing" not in sf.agent_names
    assert len(out["armed"]) == 1
    assert "addressee=" not in out["armed"][0]


def test_audio_capture_uses_capture_melody_and_handles_value_error() -> None:
    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(use_swift_f0=False))
    bridge = ReflexBridge(audio_reflex=engine)

    # Insufficient buffer -> ValueError -> ok=False
    bad = bridge.dispatch_line("audio_capture name=REF seconds=1.0 threshold=0.78")
    assert bad.handled and bad.ok is False
    assert "audio_capture_error" in bad.summary

    # Feed synthetic melody into ring buffer -> ok=True
    sr = 16000
    parts = []
    for midi in (60, 64, 67, 72):
        t = np.arange(int(sr * 0.22), dtype=np.float32) / float(sr)
        freq = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        parts.append(0.5 * np.sin(2.0 * np.pi * freq * t))
    engine.feed_audio(np.concatenate(parts), sr=sr, t_mono=1.0)
    good = bridge.dispatch_line('audio_capture name=REF seconds=2.0 action="press space" threshold=0.78')
    assert good.handled and good.ok is True
    assert "REF" in bridge._melody_actions


def test_auto_repeat_delegates_and_pauses_on_direct_stop() -> None:
    emitted: list[str] = []
    engine = AudioReflexEngine(analyzer=NonSpeechAnalyzer(use_swift_f0=False))
    bridge = ReflexBridge(audio_reflex=engine, fast_action_cb=emitted.append)

    assert bridge.dispatch_line('watch_audio intent=direct_stop addressee=Nova action="press space" cooldown_s=1.5').ok
    assert bridge.dispatch_line('auto_repeat action="press enter" interval_ms=40').ok
    assert engine.auto_repeat_active
    assert bridge.active_reflex_count() >= 2

    time.sleep(0.11)
    before = emitted.count("press enter")
    assert before >= 2

    # Direct stop fires watch and auto-pauses auto_repeat on engine
    hits = engine.eval_audio_watch("Nova, stop!", t_mono=10.0)
    assert hits == [("watch_0", "press space")]
    time.sleep(0.14)
    assert emitted.count("press enter") == before

    # clear_all invokes engine.clear_all()
    bridge.clear_all()
    assert not engine.auto_repeat_active
    assert not engine.has_audio_watches()


def test_exact_once_audio_watch_and_post_stop_suppression() -> None:
    fired: list[tuple[str, str, str]] = []
    sf = SelectiveSpeechFilter()
    def _on_fire(rid: str, act: str, txt: str) -> None:
        fired.append((rid, act, txt))

    engine = AudioReflexEngine(
        analyzer=NonSpeechAnalyzer(use_swift_f0=False),
        speech_filter=sf,
        on_audio_watch_fire=_on_fire,
    )
    engine.register_audio_watch("watch_0", intent="direct_stop", action="press space", addressee="nova", cooldown_s=1.5)
    router = DesktopAudioRouter(
        non_speech=NonSpeechAnalyzer(use_swift_f0=False, tagger=None),
        audio_reflex=engine,
        speech_filter=sf,
    )
    asr = _FakeASR(["Nova, stop!"])
    router.set_partial_watch_hook(asr, _on_fire)

    # Partial check fires ONCE (use_cb skipped because on_audio_watch_fire is set)
    router.feed_pcm_24k(_pcm16k_loud(0.45, sr=24000), ts=1.0)
    hits = asyncio.run(router.maybe_check_partial_watch())
    assert hits == [("watch_0", "press space")]
    assert len(fired) == 1

    # Final-flush decode_and_push invokes eval_audio_watch, suppressed by cooldown
    class _RT:
        def __init__(self) -> None:
            self.notes: list[str] = []

        def push_live_stream_update(self, *, speech: str | None = None, frame=None) -> None:
            if speech:
                self.notes.append(speech)

    rt = _RT()
    asyncio.run(router.decode_and_push(_pcm16k_loud(0.45, sr=16000), onset_s=1.0, asr=_FakeASR(["Nova, stop!"]), runtime=rt, frame=None))
    assert len(fired) == 1

    # SkydiveAppSession._handle_audio_watch_fire + _SkydiveWireExecutor suppression
    dispatched: list[str] = []
    sess = object.__new__(SkydiveAppSession)
    sess.runtime = rt
    sess.mode = "drive"
    sess._audio_stop_guard_until = 0.0
    sess._audio_stop_action = ""
    sess.dispatch_fast_action = dispatched.append  # type: ignore[method-assign]
    sess._resolved_target = lambda: "macos"  # type: ignore[method-assign]
    sess.latest_app_frame = None
    sess.base_runtime = SimpleNamespace(cfg=SimpleNamespace(agent=SimpleNamespace(coord_space="normalized", display_target="primary")))

    sess._handle_audio_watch_fire("watch_0", "press space", "Nova, stop!")
    assert dispatched == ["press space"]
    assert any("ALREADY FIRED `press space`" in n for n in rt.notes)

    ex = _SkydiveWireExecutor(sess)
    res = asyncio.run(ex.execute(ActionCommand(verb="press", args={"keys": ["enter"]}, raw="press enter"), None))
    assert res.ok and res.simulated and res.error == "suppressed_post_audio_stop"


def test_no_arena_task_strings_in_src() -> None:
    forbidden = ("arena_task", "skydive_arena", "task_id ==", "red_light_green_light", "simon_says")
    src_root = Path(__file__).resolve().parent.parent / "src"
    hits = []
    for path in src_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for tok in forbidden:
            if tok in text:
                hits.append((str(path), tok))
    assert hits == [], f"Found forbidden task-specific strings in src/: {hits}"
