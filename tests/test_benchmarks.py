"""Unit and smoke tests for the black-box Icarus benchmark harness."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks import ALL_TASKS, SKYDIVE_AVG, SKYDIVE_SCORES
from benchmarks.arena_browser import parse_score_text
from benchmarks.arena_runner import build_parser, compute_deltas, parse_tasks_arg
from benchmarks.desktop_bench import bench_safety_guardrails
from benchmarks.virtual_audio import VirtualAudioSink, list_sink_module_ids, source_exists


def test_skydive_baseline_constants() -> None:
    assert len(ALL_TASKS) == 13
    assert set(ALL_TASKS) == set(SKYDIVE_SCORES.keys())
    computed_avg = round(sum(SKYDIVE_SCORES.values()) / len(SKYDIVE_SCORES), 1)
    assert computed_avg == SKYDIVE_AVG


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("768 / 1000", 768),
        ("Score: 1000/1000!", 1000),
        ("0 / 1000", 0),
        ("  453  ", 453),
        ("1001 / 1000", None),
        ("no digits here", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_score_text(raw: str | None, expected: int | None) -> None:
    assert parse_score_text(raw) == expected


def test_parse_tasks_arg() -> None:
    assert parse_tasks_arg("all") == list(ALL_TASKS)
    assert parse_tasks_arg("cups, stop") == ["cups", "stop"]
    with pytest.raises(ValueError, match="Unknown task"):
        parse_tasks_arg("cups,nonexistent_task")


def test_compute_deltas() -> None:
    out = compute_deltas({"cups": 800, "stop": 900, "robot": None})
    assert out["completed"] == 2
    assert out["total_tasks"] == 3
    assert out["beats"] == 1
    assert out["losses"] == 1
    assert out["ties"] == 0
    assert out["tasks"]["cups"]["delta"] == 800 - 768
    assert out["tasks"]["stop"]["delta"] == 900 - 972
    assert out["tasks"]["robot"]["delta"] is None
    assert out["avg"] == 850.0
    assert out["avg_delta"] == round(850.0 - SKYDIVE_AVG, 2)


def test_dry_check_cli_args() -> None:
    args = build_parser().parse_args(["--tasks", "cups,stop", "--quick", "--dry-check"])
    assert args.tasks == "cups,stop"
    assert args.quick is True
    assert args.dry_check is True


def test_safety_guardrails_matrix() -> None:
    res = bench_safety_guardrails()
    assert res["total"] >= 16
    assert res["status"] == "ok", res["failures"]


def test_virtual_audio_lifecycle_mocked_teardown_on_error() -> None:
    calls: list[list[str]] = []

    def fake_run_pactl(args: list[str], *, timeout: float = 5.0):
        calls.append(args)
        if args == ["list", "short", "modules"]:
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[0] == "load-module":
            return subprocess.CompletedProcess(args, 0, stdout="42\n", stderr="")
        if args[0] == "unload-module":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    with (
        patch("benchmarks.virtual_audio.shutil.which", return_value="/usr/bin/pactl"),
        patch("benchmarks.virtual_audio._run_pactl", side_effect=fake_run_pactl),
        patch("benchmarks.virtual_audio.source_exists", return_value=True),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            with VirtualAudioSink("test_icarus_sink") as sink:
                assert sink.module_id == 42
                raise RuntimeError("boom")

    assert any(c == ["unload-module", "42"] for c in calls)


@pytest.mark.skipif(not shutil.which("pactl"), reason="pactl not installed")
def test_virtual_audio_real_sink_smoke() -> None:
    sink_name = "icarus_bench_sink"
    with VirtualAudioSink(sink_name) as sink:
        assert source_exists(sink.monitor_source)
    assert list_sink_module_ids(sink_name) == []
