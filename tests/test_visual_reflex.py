"""Tests and synthetic benchmarks for the Tier 0.5 Visual Reflex Coprocessor."""
from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from skydive_agent.perception.object_tracker import VisualTracker
from skydive_agent.perception.path_planner import VisualPathPlanner
from skydive_agent.perception.scene_diff import SceneDiff
from skydive_agent.perception.visual_trigger import TriggerEvent, TriggerRule, VisualTriggerEngine


def _draw_textured_disc(img: np.ndarray, cx: float, cy: float, r: int, bgr: tuple[int, int, int]) -> None:
    icx, icy = int(round(cx)), int(round(cy))
    cv2.circle(img, (icx, icy), r, bgr, -1)
    cv2.rectangle(img, (icx - r // 2, icy - r // 2), (icx + r // 2, icy + r // 2), (255, 255, 255), 2)
    cv2.circle(img, (icx, icy), max(3, r // 4), (15, 15, 15), -1)


def test_tracker_moving_and_occlusion_recovery() -> None:
    fw, fh = 320, 240
    tracker = VisualTracker(max_targets=16, color_order="BGR")
    n_frames = 100
    occ_start, occ_end = 40, 48
    errors: list[float] = []
    retained = 0
    post_occ_errors: list[float] = []

    for i in range(n_frames):
        frame = np.full((fh, fw, 3), 24, dtype=np.uint8)
        gt_x = 40.0 + i * 2.2
        gt_y = 120.0 + 30.0 * np.sin(i * 0.08)
        occluded_now = occ_start <= i <= occ_end
        if not occluded_now:
            _draw_textured_disc(frame, gt_x, gt_y, 18, (40, 80, 240))
        else:
            cv2.rectangle(frame, (int(gt_x) - 28, int(gt_y) - 28), (int(gt_x) + 28, int(gt_y) + 28), (90, 90, 90), -1)

        t = i / 60.0
        if i == 0:
            tracker.add_target(gt_x, gt_y, w=40, h=40, target_id="obj1", label="disc")
        objs = tracker.update(frame, t_mono=t)
        assert len(objs) == 1
        obj = objs[0]
        err = float(np.hypot(obj.x - gt_x, obj.y - gt_y))
        errors.append(err)
        if err <= 14.0:
            retained += 1
        if occ_end < i <= occ_end + 5:
            post_occ_errors.append(err)

    retention_pct = (retained / n_frames) * 100.0
    occ_err = float(np.mean(post_occ_errors))
    follow_norm = tracker.follow_target("obj1", normalized=True)
    assert follow_norm is not None and 0.0 <= follow_norm[0] <= 1.0 and 0.0 <= follow_norm[1] <= 1.0
    print(f"\n[tracker] retention={retention_pct:.1f}% mean_err={np.mean(errors):.2f}px occ_recovery_err={occ_err:.2f}px")
    assert retention_pct >= 98.0
    assert occ_err <= 8.0


def test_tracker_crossing_swap_resistance() -> None:
    fw, fh = 320, 200
    tracker = VisualTracker(max_targets=16, color_order="BGR")
    for i in range(60):
        frame = np.full((fh, fw, 3), 20, dtype=np.uint8)
        x_red, y_red = 40.0 + i * 3.8, 100.0
        x_blue, y_blue = 268.0 - i * 3.8, 100.0
        _draw_textured_disc(frame, x_red, y_red, 16, (30, 40, 240))
        _draw_textured_disc(frame, x_blue, y_blue, 16, (240, 120, 30))
        if i == 0:
            tracker.add_target(x_red, y_red, w=36, h=36, target_id="red", label="red")
            tracker.add_target(x_blue, y_blue, w=36, h=36, target_id="blue", label="blue")
        tracker.update(frame, t_mono=i / 60.0)

    r_obj = tracker.get("red")
    b_obj = tracker.get("blue")
    assert r_obj is not None and b_obj is not None
    assert abs(r_obj.x - (40.0 + 59 * 3.8)) < 16.0
    assert abs(b_obj.x - (268.0 - 59 * 3.8)) < 16.0


def test_tracker_16_targets_capacity_and_speed() -> None:
    fw, fh = 320, 240
    tracker = VisualTracker(max_targets=16)
    base = np.full((fh, fw, 3), 18, dtype=np.uint8)
    for k in range(16):
        cx = 30 + (k % 4) * 75
        cy = 30 + (k // 4) * 55
        _draw_textured_disc(base, cx, cy, 14, ((k * 37) % 200 + 40, (k * 61) % 200 + 40, 210))
        tracker.add_target(cx, cy, w=32, h=32, target_id=f"t{k}")

    with pytest.raises(ValueError):
        tracker.add_target(10, 10, target_id="overflow")

    tracker.update(base, t_mono=0.0)
    t0 = time.perf_counter()
    for i in range(1, 21):
        tracker.update(base, t_mono=i / 60.0)
    avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    print(f"\n[tracker16] avg_frame_ms={avg_ms:.2f}ms ({1000.0 / max(avg_ms, 1e-3):.1f} FPS)")
    assert avg_ms < 33.3
    assert tracker.remove("t0") is True
    assert tracker.get("t0") is None
    tracker.clear()
    assert tracker.get("t1") is None


def test_trigger_engine_rules_cooldown_oneshot_and_latency() -> None:
    fired: list[tuple[str, TriggerEvent]] = []

    def cb(rule: TriggerRule, event: TriggerEvent) -> None:
        fired.append((rule.rule_id, event))

    eng = VisualTriggerEngine(color_order="BGR", on_trigger=cb)
    eng.watch_cue("motion_spike", roi=(10, 10, 60, 60), threshold=15.0, cooldown_s=0.2, rule_id="m1")
    eng.watch_cue(
        "color_flash",
        roi=(100, 10, 50, 50),
        target_color=(250.0, 20.0, 20.0),
        color_space="rgb",
        threshold=25.0,
        one_shot=True,
        rule_id="c1",
    )
    tpl = np.full((24, 24, 3), 20, dtype=np.uint8)
    cv2.rectangle(tpl, (4, 4), (20, 20), (255, 255, 255), 3)
    eng.watch_cue("region_appear", roi=(170, 10, 60, 60), template=tpl, threshold=0.8, rule_id="r1")
    eng.watch_cue("boundary_cross", target_id="p1", axis="x", threshold=100.0, direction="pos", rule_id="b1")

    f0 = np.zeros((180, 260, 3), dtype=np.uint8)
    eng.evaluate(f0, t_mono=0.0)

    f1 = f0.copy()
    f1[10:70, 10:70] = 220  # motion spike
    f1[10:60, 100:150] = (20, 20, 250)  # BGR -> RGB (250, 20, 20)
    f1[20:44, 180:204] = tpl  # template appear

    from skydive_agent.perception.object_tracker import TrackedObject

    p_before = TrackedObject("p1", "", 85.0, 50.0, 20.0, 20.0, 10.0, 0.0, 1.0, False, 0.0)
    p_after = TrackedObject("p1", "", 115.0, 50.0, 20.0, 20.0, 10.0, 0.0, 1.0, False, 0.1)

    eng.evaluate(f0, t_mono=0.05, tracked=[p_before])
    ev1 = eng.evaluate(f1, t_mono=0.10, tracked=[p_after])
    ids1 = {e.rule_id for e in ev1}
    assert ids1 == {"m1", "c1", "r1", "b1"}

    # Cooldown + one-shot check
    ev2 = eng.evaluate(f0, t_mono=0.15)
    assert "c1" not in {e.rule_id for e in ev2}
    ev3 = eng.evaluate(f1, t_mono=0.20)
    assert "c1" not in {e.rule_id for e in ev3}
    assert "m1" not in {e.rule_id for e in ev3}  # still in cooldown (0.10 -> 0.20 < 0.2)

    # Latency benchmark across 40 frames
    t0 = time.perf_counter()
    for i in range(40):
        eng.evaluate(f1 if i % 2 else f0, t_mono=1.0 + i * 0.02)
    avg_ms = ((time.perf_counter() - t0) / 40.0) * 1000.0
    print(f"\n[trigger] avg_eval_ms={avg_ms:.3f}ms")
    assert avg_ms < 15.0
    assert len(fired) >= 4


def test_path_planner_collision_free_and_budget() -> None:
    planner = VisualPathPlanner()
    cases = []
    # Case 1: vertical barrier with top gap
    m1 = np.zeros((160, 200), dtype=np.uint8)
    m1[40:160, 95:110] = 255
    cases.append((m1, (20.0, 130.0), (180.0, 130.0)))
    # Case 2: S-curve double wall
    m2 = np.zeros((160, 220), dtype=np.uint8)
    m2[0:115, 70:85] = 255
    m2[45:160, 140:155] = 255
    cases.append((m2, (20.0, 30.0), (195.0, 130.0)))
    # Case 3: random circles field
    rng = np.random.default_rng(7)
    m3 = np.zeros((180, 240), dtype=np.uint8)
    for _ in range(12):
        cx, cy = int(rng.integers(45, 195)), int(rng.integers(30, 150))
        cv2.circle(m3, (cx, cy), int(rng.integers(10, 18)), 255, -1)
    cases.append((m3, (15.0, 90.0), (225.0, 90.0)))

    free_count = 0
    latencies: list[float] = []
    for mask, start, goal in cases:
        res = planner.plan(mask, start, goal, clearance_px=4.0, step_px=6.0)
        latencies.append(res.latency_ms)
        if res.collision_free and len(res.waypoints) >= 2:
            free_count += 1
        assert np.hypot(res.waypoints[-1][0] - goal[0], res.waypoints[-1][1] - goal[1]) < 4.0

    # Ink budget truncation
    budgeted = planner.plan(m1, (20.0, 130.0), (180.0, 130.0), max_length=120.0, clearance_px=4.0)
    assert budgeted.collision_free
    assert budgeted.truncated is True
    assert budgeted.length_px <= 120.5

    rate = (free_count / len(cases)) * 100.0
    print(f"\n[planner] collision_free={rate:.1f}% avg_latency_ms={np.mean(latencies):.2f}ms")
    assert rate == 100.0


def test_scene_diff_accuracy() -> None:
    diff = SceneDiff()
    before = np.full((200, 300, 3), 30, dtype=np.uint8)
    after = before.copy()
    cv2.rectangle(after, (180, 110), (240, 160), (20, 220, 240), -1)  # 61x51 = 3111 px

    same = diff.compare(before, before)
    assert same.changed_boxes == []
    assert same.changed_ratio == 0.0
    assert same.dominant_centroid is None

    res = diff.compare(before, after, threshold=18, min_area=64)
    assert len(res.changed_boxes) == 1
    assert res.dominant_centroid is not None
    c_err = float(np.hypot(res.dominant_centroid[0] - 210.0, res.dominant_centroid[1] - 135.0))
    expected_ratio = (61 * 51) / (200 * 300)
    ratio_err = abs(res.changed_ratio - expected_ratio)
    print(f"\n[scenediff] centroid_err={c_err:.2f}px ratio_err={ratio_err:.5f} summary={res.summary!r}")
    assert c_err <= 2.0
    assert ratio_err <= 0.005
    assert "bottom-right" in res.summary
