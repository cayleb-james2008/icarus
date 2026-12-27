"""Black-box Skydive-Arena benchmark runner streaming viewport JPEG + monitor PCM to Icarus."""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks import ALL_TASKS, SKYDIVE_AVG, SKYDIVE_SCORES
from benchmarks.arena_browser import ArenaBrowser
from benchmarks.virtual_audio import DEFAULT_SAMPLE_RATE, VIRTUAL_SINK_NAME, VirtualAudioSink, source_exists

MEDIA_HEADER = struct.Struct(">BdI")
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_WS_URL = "ws://127.0.0.1:8790/v1/session"


def parse_tasks_arg(raw: str) -> list[str]:
    text = (raw or "").strip().lower()
    if not text or text == "all":
        return list(ALL_TASKS)
    tasks = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in SKYDIVE_SCORES]
    if unknown:
        raise ValueError(f"Unknown task(s): {', '.join(unknown)}. Valid: {', '.join(ALL_TASKS)}")
    return tasks


def compute_deltas(scores: dict[str, int | None]) -> dict[str, Any]:
    """Compare obtained task scores against ChatGPT Skydive's published leaderboard."""
    per_task: dict[str, dict[str, Any]] = {}
    valid_scores: list[int] = []
    beats = 0
    ties = 0
    losses = 0
    for task, score in scores.items():
        ref = SKYDIVE_SCORES.get(task)
        delta = (score - ref) if (score is not None and ref is not None) else None
        if score is not None:
            valid_scores.append(score)
        if delta is not None:
            if delta > 0:
                beats += 1
            elif delta == 0:
                ties += 1
            else:
                losses += 1
        per_task[task] = {"score": score, "skydive": ref, "delta": delta}
    avg = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
    avg_delta = round(avg - SKYDIVE_AVG, 2) if avg is not None else None
    return {
        "tasks": per_task,
        "completed": len(valid_scores),
        "total_tasks": len(scores),
        "avg": avg,
        "skydive_avg": SKYDIVE_AVG,
        "avg_delta": avg_delta,
        "beats": beats,
        "ties": ties,
        "losses": losses,
    }


def _pack_media(kind: int, seq: int, payload: bytes) -> bytes:
    return MEDIA_HEADER.pack(kind, time.time(), seq) + payload


async def _run_live_task(
    browser: ArenaBrowser,
    sink: VirtualAudioSink,
    task_id: str,
    ws_url: str,
    *,
    lang: str,
    max_seconds: float,
    fps: float,
) -> dict[str, Any]:
    import websockets

    t0 = time.monotonic()
    prompt = browser.open_task(task_id, lang=lang)
    browser.start_task(task_id)
    stop_audio = threading.Event()
    audio_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)
    loop = asyncio.get_running_loop()

    def _audio_reader() -> None:
        try:
            for chunk in sink.stream_pcm_24k(stop_event=stop_audio):
                if stop_audio.is_set():
                    break
                try:
                    loop.call_soon_threadsafe(audio_q.put_nowait, chunk)
                except asyncio.QueueFull:
                    pass
        except Exception:
            pass

    audio_thread = threading.Thread(target=_audio_reader, daemon=True)
    audio_thread.start()
    seq = 0
    cmds_executed = 0
    score: int | None = None
    error: str | None = None

    try:
        async with websockets.connect(ws_url, max_size=8 * 1024 * 1024) as ws:
            await ws.send(json.dumps({"type": "live.start"}))
            await ws.send(json.dumps({"type": "input.text.append", "text": prompt}))
            next_frame = 0.0
            interval = 1.0 / max(0.5, fps)

            while (time.monotonic() - t0) < max_seconds:
                now = time.monotonic()
                if now >= next_frame:
                    jpeg = browser.capture_jpeg(quality=75)
                    seq += 1
                    await ws.send(_pack_media(1, seq, jpeg))
                    next_frame = now + interval

                while not audio_q.empty():
                    pcm = audio_q.get_nowait()
                    seq += 1
                    await ws.send(_pack_media(2, seq, pcm))

                try:
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=0.05)
                except asyncio.TimeoutError:
                    raw_msg = None

                if isinstance(raw_msg, str):
                    msg = json.loads(raw_msg)
                    if msg.get("type") == "computer.commands":
                        results = []
                        for item in msg.get("commands") or []:
                            c0 = time.perf_counter()
                            ok, err = browser.execute_command(str(item.get("line") or ""), item.get("target"))
                            cmds_executed += 1
                            results.append({
                                "cmd_id": item.get("cmd_id"),
                                "ok": ok,
                                "error": err,
                                "exec_ms": round((time.perf_counter() - c0) * 1000.0, 1),
                            })
                        await ws.send(json.dumps({"type": "computer.command.results", "results": results}))

                score = browser.poll_result_score(task_id)
                if score is not None:
                    break
            await ws.send(json.dumps({"type": "live.stop"}))
    except Exception as exc:
        error = str(exc)
    finally:
        stop_audio.set()
        audio_thread.join(timeout=2.0)

    return {
        "task": task_id,
        "prompt_chars": len(prompt),
        "score": score,
        "commands_executed": cmds_executed,
        "frames_sent": seq,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "error": error,
    }


def _run_dry_check(browser: ArenaBrowser, sink: VirtualAudioSink, tasks: list[str], lang: str) -> list[dict[str, Any]]:
    monitor_ok = source_exists(sink.monitor_source)
    rows: list[dict[str, Any]] = []
    for task_id in tasks:
        t0 = time.monotonic()
        prompt = browser.open_task(task_id, lang=lang)
        browser.start_task(task_id)
        jpeg = browser.capture_jpeg(quality=75)
        rows.append({
            "task": task_id,
            "prompt_chars": len(prompt),
            "prompt_preview": prompt[:120],
            "frame_bytes": len(jpeg),
            "monitor_ok": monitor_ok,
            "score": None,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "ok": len(prompt) > 0 and len(jpeg) > 1024 and monitor_ok,
        })
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Black-box Skydive-Arena runner for Icarus")
    p.add_argument("--tasks", default="all", help="Comma-separated task IDs or 'all'")
    p.add_argument("--quick", action="store_true", help="Short timeout / quick mode")
    p.add_argument("--dry-check", action="store_true", help="Verify browser + prompt + virtual audio without WS")
    p.add_argument("--ws-url", default=DEFAULT_WS_URL)
    p.add_argument("--lang", default="en", choices=("en", "zh"))
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--out", help="Output JSON path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = parse_tasks_arg(args.tasks)
    max_s = args.max_seconds if args.max_seconds > 0 else (30.0 if args.quick else 120.0)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"arena_{run_id}.json"

    with VirtualAudioSink(VIRTUAL_SINK_NAME, sample_rate=DEFAULT_SAMPLE_RATE) as sink:
        with ArenaBrowser(sink_name=sink.sink_name, headless=True) as browser:
            if args.dry_check:
                results = _run_dry_check(browser, sink, tasks, args.lang)
                ok = all(r["ok"] for r in results)
            else:
                results = [
                    asyncio.run(
                        _run_live_task(
                            browser, sink, t, args.ws_url, lang=args.lang, max_seconds=max_s, fps=args.fps
                        )
                    )
                    for t in tasks
                ]
                ok = all(r.get("error") is None for r in results)

    scores = {r["task"]: r.get("score") for r in results}
    payload = {
        "run_id": run_id,
        "mode": "dry-check" if args.dry_check else "live",
        "ws_url": None if args.dry_check else args.ws_url,
        "lang": args.lang,
        "quick": args.quick,
        "results": results,
        "comparison": compute_deltas(scores),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[arena_runner] mode={payload['mode']} ok={ok} out={out_path}")
    for r in results:
        print(f"  - {r['task']}: score={r.get('score')} prompt_chars={r['prompt_chars']} elapsed={r['elapsed_s']}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
