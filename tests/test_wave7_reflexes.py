"""Tests for Wave 7 ReflexBridge coordinate scaling, scene_mask, blob_tracker, and capability_binder."""
from __future__ import annotations

import time
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from skydive_agent.actions.reflex_parser import REFLEX_VERBS, parse_reflex_command_line
from skydive_agent.agent.capability_binder import bind_goal_capabilities
from skydive_agent.agent.reflex_bridge import SUPPORTED_REFLEX_COMMANDS, ReflexBridge
from skydive_agent.api.session_frames import FrameIngestionBuffer
from skydive_agent.context.working_memory import WorkingMemory
from skydive_agent.perception.blob_tracker import MultiBlobTracker
from skydive_agent.perception.object_tracker import VisualTracker
from skydive_agent.perception.path_planner import VisualPathPlanner
from skydive_agent.perception.scene_mask import extract_obstacle_mask
from skydive_agent.perception.visual_trigger import VisualTriggerEngine
from skydive_agent.types import ScreenFrame


def _bgr_to_jpeg(bgr: np.ndarray) -> bytes:
    rgb = bgr[:, :, ::-1]
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_frame(bgr: np.ndarray, seq: int = 1) -> ScreenFrame:
    h, w = bgr.shape[:2]
    return ScreenFrame(jpeg_bytes=_bgr_to_jpeg(bgr), width=w, height=h, seq=seq)


def test_reflex_parser_has_wave7_verbs() -> None:
    expected = {"watch_audio", "auto_repeat", "audio_capture", "multi_track_auto", "reflex_clear"}
    assert expected.issubset(REFLEX_VERBS)
    assert expected.issubset(SUPPORTED_REFLEX_COMMANDS)
    cmd = parse_reflex_command_line('watch_audio intent=direct_stop addressee=Nova action="press space" cooldown_s=1.5')
    assert cmd is not None and cmd.verb == "watch_audio"
    assert cmd.args["addressee"] == "Nova"
    assert cmd.args["action"] == "press space"
    assert parse_reflex_command_line("reflex_clear") is not None


def test_scene_mask_clears_endpoints_and_blocks_barrier() -> None:
    bgr = np.full((200, 300, 3), 240, dtype=np.uint8)
    # Dark vertical wall between start (40, 120) and goal (260, 120) with gap at top.
    cv2.rectangle(bgr, (140, 50), (160, 195), (25, 25, 30), -1)
    start, goal = (40.0, 120.0), (260.0, 120.0)
    mask = extract_obstacle_mask(bgr, start, goal, dilate_px=2)
    assert mask.shape == (200, 300)
    assert mask[120, 40] == 0
    assert mask[120, 260] == 0
    assert mask[120, 150] == 255
    plan = VisualPathPlanner().plan(mask, start, goal, clearance_px=4.0, step_px=8.0)
    assert plan.collision_free and len(plan.waypoints) >= 3
    assert min(y for _, y in plan.waypoints) < 55.0


def test_blob_tracker_crossing_identical_blobs_and_settled() -> None:
    fw, fh = 320, 200
    tracker = MultiBlobTracker(min_area=80.0, color_thresh=24.0, settle_px=2.5, settle_frames=4)
    # Two identical white discs crossing horizontally with slight vertical offset or straight crossing.
    for i in range(40):
        bgr = np.full((fh, fw, 3), 20, dtype=np.uint8)
        x_a = 40.0 + i * 5.0
        x_b = 240.0 - i * 5.0
        cv2.circle(bgr, (int(round(x_a)), 96), 16, (235, 235, 235), -1)
        cv2.circle(bgr, (int(round(x_b)), 104), 16, (235, 235, 235), -1)
        t = i / 30.0
        if i == 0:
            bid = tracker.seed_and_mark(bgr, (40.0, 96.0), t_mono=t)
            assert bid is not None
        else:
            tracker.update(bgr, t_mono=t)

    marked = tracker.get_marked()
    assert marked is not None
    # After 39 steps, blob A should be near x=235 (not swapped back to x=45).
    assert abs(marked.x - (40.0 + 39 * 5.0)) < 18.0
    assert marked.settled is False
    assert 0.0 <= marked.nx <= 1000.0 and 0.0 <= marked.ny <= 1000.0

    # Hold both blobs stationary for 6 frames -> settled=True.
    still = np.full((fh, fw, 3), 20, dtype=np.uint8)
    cv2.circle(still, (235, 96), 16, (235, 235, 235), -1)
    cv2.circle(still, (45, 104), 16, (235, 235, 235), -1)
    for k in range(6):
        tracker.update(still, t_mono=2.0 + k / 30.0)
    marked_still = tracker.get_marked()
    assert marked_still is not None and marked_still.settled is True


def test_reflex_bridge_coord_scaling_draw_path_and_clear() -> None:
    bgr = np.full((200, 400, 3), 245, dtype=np.uint8)
    cv2.rectangle(bgr, (190, 60), (210, 195), (20, 20, 20), -1)
    frame = _make_frame(bgr, seq=7)
    emitted: list[str] = []
    bridge = ReflexBridge(
        tracker=VisualTracker(),
        triggers=VisualTriggerEngine(),
        planner=VisualPathPlanner(),
        fast_action_cb=emitted.append,
    )
    bridge.set_frame_context(lambda: frame, "normalized")

    # Normalized (500, 500) on 400x200 should emit ~ (200, 100) pixels.
    res_hold = bridge.dispatch_line("hold_track x=500 y=500")
    assert res_hold.ok and res_hold.emitted_actions == ["mouse_down 200 100"]

    # Normalized ROI on watch_cue scales to pixel ROI.
    res_cue = bridge.dispatch_line("watch_cue kind=motion_spike roi=250,250,500,500")
    assert res_cue.ok
    assert res_cue.data["roi"] == (100, 50, 200, 100)

    # draw_path with normalized start/goal and NO explicit obstacle_mask emits pixel stroke.
    res_path = bridge.dispatch_line("draw_path start=100,600 goal=900,600 clearance=4")
    assert res_path.ok and res_path.data["collision_free"] is True
    assert res_path.emitted_actions and res_path.emitted_actions[0].startswith("stroke ")

    # clear_all releases held mouse and clears tracker/triggers/watches.
    bridge.dispatch_line('watch_audio intent=direct_stop addressee=Nova action="press space" cooldown_s=1.0')
    assert bridge.active_reflex_count() >= 2
    released = bridge.clear_all()
    assert "mouse_up 200 100" in released
    assert bridge.active_reflex_count() == 0


def test_watch_audio_auto_repeat_and_multi_track_auto() -> None:
    emitted: list[str] = []
    bgr = np.full((200, 300, 3), 20, dtype=np.uint8)
    cv2.circle(bgr, (90, 100), 18, (240, 240, 240), -1)
    cv2.circle(bgr, (210, 100), 18, (240, 240, 240), -1)
    frame = _make_frame(bgr, seq=3)

    bridge = ReflexBridge(fast_action_cb=emitted.append)
    bridge.set_frame_context(lambda: frame, "normalized")

    assert bridge.dispatch_line('watch_audio intent=direct_stop addressee=Nova action="press space" cooldown_s=1.0').ok
    assert bridge.evaluate_audio_watch("direct_stop", addressee="Other", now_t=10.0) == []
    assert bridge.evaluate_audio_watch("direct_stop", addressee="Nova", now_t=10.0) == ["press space"]
    assert bridge.evaluate_audio_watch("direct_stop", addressee="Nova", now_t=10.5) == []
    assert bridge.evaluate_audio_watch("direct_stop", addressee="Nova", now_t=11.2) == ["press space"]

    # auto_repeat starts & stops cleanly.
    res_rep = bridge.dispatch_line('auto_repeat action="press enter" interval_ms=50')
    assert res_rep.ok
    time.sleep(0.14)
    assert bridge.dispatch_line("auto_repeat stop=true").ok
    assert emitted.count("press enter") >= 2

    # multi_track_auto seeds and marks via normalized coords (300, 500) -> ~ (90, 100).
    res_mt = bridge.dispatch_line("multi_track_auto mark=300,500")
    assert res_mt.ok and res_mt.data["blob_id"]

    # FrameIngestionBuffer ticks blob_tracker and pushes live normalized coords + settled note.
    notes: list[str] = []

    class _FakeRuntime:
        def push_live_stream_update(self, *, speech: str = "", frame=None) -> None:
            if speech:
                notes.append(speech)

    buf = FrameIngestionBuffer()
    for i in range(6):
        buf.ingest_jpeg(frame.jpeg_bytes, seq=10 + i, t_mono=10.0 + i * 0.05, runtime=_FakeRuntime(), reflex_bridge=bridge)
    assert any("Live blob track" in n and "settled=" in n for n in notes)


def test_capability_binder_general_patterns() -> None:
    wm = WorkingMemory()
    bridge = ReflexBridge(working_memory=wm)
    out = bind_goal_capabilities(
        "Press space when Nova is told to stop; ignore negated stops or other addressees. "
        "Also avoid the obstacles when drawing from start to goal.",
        reflex_bridge=bridge,
        working_memory=wm,
    )
    assert len(out["armed"]) == 1
    assert "watch_audio" in out["armed"][0]
    assert any("draw_path" in h for h in out["hints"])
    assert any("Nova" in c for c in wm.constraints)
    assert len(bridge.audio_watches) == 1
    assert bridge.audio_watches[0]["addressee"] == "nova"
