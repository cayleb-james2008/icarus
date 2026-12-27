"""Black-box Skydive-Arena benchmark runner streaming viewport JPEG + monitor PCM to Icarus."""
from __future__ import annotations

import argparse
import io
import json
import queue
import struct
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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
    per_task: dict[str, dict[str, Any]] = {}
    valid_scores: list[int] = []
    beats = ties = losses = 0
    for task, score in scores.items():
        ref = SKYDIVE_SCORES.get(task)
        delta = (score - ref) if (score is not None and ref is not None) else None
        if score is not None:
            valid_scores.append(score)
        if delta is not None:
            beats += delta > 0
            ties += delta == 0
            losses += delta < 0
        per_task[task] = {"score": score, "skydive": ref, "delta": delta}
    avg = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None
    return {
        "tasks": per_task, "completed": len(valid_scores), "total_tasks": len(scores),
        "avg": avg, "skydive_avg": SKYDIVE_AVG,
        "avg_delta": round(avg - SKYDIVE_AVG, 2) if avg is not None else None,
        "beats": beats, "ties": ties, "losses": losses,
    }


def _pack_media(kind: int, seq: int, payload: bytes) -> bytes:
    return MEDIA_HEADER.pack(kind, time.time(), seq) + payload


def _jpeg_thumb(jpeg: bytes, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    with Image.open(io.BytesIO(jpeg)) as img:
        return np.asarray(img.convert("L").resize(size, Image.BILINEAR), dtype=np.float32)


def _thumb_mad(prev: np.ndarray | None, curr: np.ndarray) -> float:
    if prev is None or prev.shape != curr.shape:
        return 255.0
    return float(np.mean(np.abs(curr - prev)))


def _run_live_task(
    browser: ArenaBrowser,
    sink: VirtualAudioSink,
    task_id: str,
    ws_url: str,
    *,
    lang: str,
    max_seconds: float,
    fps: float,
    auto_start: bool,
    audio_kind: int,
    diff_threshold: float = 0.8,
) -> dict[str, Any]:
    from websockets.sync.client import connect as ws_connect

    t0 = time.monotonic()
    prompt = browser.open_task(task_id, lang=lang)
    if auto_start:
        browser.start_task(task_id)
    stop_audio = threading.Event()
    audio_q: queue.Queue[bytes] = queue.Queue(maxsize=64)

    def _audio_reader() -> None:
        try:
            for chunk in sink.stream_pcm_24k(stop_event=stop_audio):
                if stop_audio.is_set():
                    break
                try:
                    audio_q.put_nowait(chunk)
                except queue.Full:
                    pass
        except Exception:
            pass

    audio_thread = threading.Thread(target=_audio_reader, daemon=True)
    audio_thread.start()
    seq = frames_sent = frames_skipped = audio_chunks = cmds_executed = 0
    last_thumb: np.ndarray | None = None
    last_push_t = 0.0
    score: int | None = None
    error: str | None = None
    vp_w, vp_h = browser.viewport["width"], browser.viewport["height"]

    def _push_frame(ws: Any, *, meta_type: str = "media.frame.meta", extra: dict[str, Any] | None = None, force: bool = True) -> float:
        nonlocal seq, frames_sent, frames_skipped, last_thumb, last_push_t
        jpeg = browser.capture_jpeg(quality=75)
        thumb = _jpeg_thumb(jpeg)
        mad, now = _thumb_mad(last_thumb, thumb), time.monotonic()
        if not force and mad < diff_threshold and (now - last_push_t) < 1.0:
            frames_skipped += 1
            return mad
        last_thumb, last_push_t = thumb, now
        seq += 1
        frames_sent += 1
        ws.send(_pack_media(1, seq, jpeg))
        data: dict[str, Any] = {"seq": seq, "width": vp_w, "height": vp_h, "change_ratio": round(min(1.0, mad / 128.0), 4)}
        if extra:
            data.update(extra)
        ws.send(json.dumps({"type": meta_type, "data": data}))
        return mad

    try:
        with ws_connect(ws_url, max_size=16 * 1024 * 1024) as ws:
            ws.send(json.dumps({
                "type": "session.create", "id": f"arena_{task_id}", "ts": 0.0,
                "data": {
                    "platform": "linux", "mode": "dry-run", "modes": ["dry-run"],
                    "capabilities": ["fresh_frame"], "live": True,
                    "displays": [{"id": 1, "width_pt": vp_w, "height_pt": vp_h, "scale": 1.0, "origin": [0, 0]}],
                },
            }))
            ws.send(json.dumps({"type": "live.start", "data": {}}))
            _push_frame(ws, extra={"change_ratio": 1.0}, force=True)
            ws.send(json.dumps({"type": "input.text.append", "data": {"text": prompt}}))
            base_interval = 1.0 / max(0.5, min(20.0, fps))
            motion_interval = 1.0 / min(20.0, max(fps, 20.0))
            next_frame = time.monotonic() + base_interval

            while (time.monotonic() - t0) < max_seconds:
                now = time.monotonic()
                if now >= next_frame:
                    mad = _push_frame(ws, force=False)
                    next_frame = time.monotonic() + (motion_interval if mad >= 2.5 else base_interval)

                while not audio_q.empty():
                    try:
                        pcm = audio_q.get_nowait()
                    except queue.Empty:
                        break
                    seq += 1
                    audio_chunks += 1
                    ws.send(_pack_media(audio_kind, seq, pcm))

                while True:
                    try:
                        raw_msg = ws.recv(timeout=0.025)
                    except TimeoutError:
                        break
                    if not isinstance(raw_msg, str):
                        continue
                    msg = json.loads(raw_msg)
                    mtype = msg.get("type")
                    d = msg.get("data") if isinstance(msg.get("data"), dict) else {}
                    if mtype == "media.frame.request":
                        req_id = str(d.get("request_id") or "")
                        _push_frame(ws, meta_type="media.frame.result", extra={"request_id": req_id, "ok": True}, force=True)
                    elif mtype == "computer.commands":
                        items = d.get("cmds") or msg.get("commands") or []
                        results = []
                        for item in items:
                            c0 = time.perf_counter()
                            ok, err = browser.execute_command(str(item.get("line") or ""), item.get("target"))
                            cmds_executed += 1
                            results.append({
                                "cmd_id": item.get("cmd_id"),
                                "ok": ok,
                                "error": err,
                                "exec_ms": round((time.perf_counter() - c0) * 1000.0, 1),
                            })
                        _push_frame(ws, extra={"change_ratio": 0.15}, force=True)
                        ws.send(json.dumps({"type": "computer.command.results", "data": {"results": results}}))

                score = browser.poll_result_score(task_id)
                if score is not None:
                    break
            ws.send(json.dumps({"type": "live.stop", "data": {}}))
    except Exception as exc:
        error = str(exc)
    finally:
        stop_audio.set()
        audio_thread.join(timeout=2.0)

    res = {
        "task": task_id, "prompt_chars": len(prompt), "score": score,
        "commands_executed": cmds_executed, "frames_sent": frames_sent,
        "frames_skipped": frames_skipped, "audio_chunks": audio_chunks,
        "audio_kind": audio_kind, "auto_start": auto_start,
        "elapsed_s": round(time.monotonic() - t0, 2), "error": error,
    }
    print(f"[arena_live] {task_id}: score={score} cmds={cmds_executed} frames={frames_sent} (skip={frames_skipped}) audio={audio_chunks} elapsed={res['elapsed_s']}s err={error}", flush=True)
    return res


def _run_dry_check(browser: ArenaBrowser, sink: VirtualAudioSink, tasks: list[str], lang: str) -> list[dict[str, Any]]:
    monitor_ok = source_exists(sink.monitor_source)
    rows: list[dict[str, Any]] = []
    for task_id in tasks:
        t0 = time.monotonic()
        prompt = browser.open_task(task_id, lang=lang)
        browser.start_task(task_id)
        jpeg = browser.capture_jpeg(quality=75)
        rows.append({
            "task": task_id, "prompt_chars": len(prompt), "prompt_preview": prompt[:120],
            "frame_bytes": len(jpeg), "monitor_ok": monitor_ok, "score": None,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "ok": len(prompt) > 0 and len(jpeg) > 1024 and monitor_ok,
        })
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Black-box Skydive-Arena runner for Icarus")
    p.add_argument("--tasks", default="all", help="Comma-separated task IDs or 'all'")
    p.add_argument("--quick", action="store_true", help="Short timeout / quick mode")
    p.add_argument("--dry-check", action="store_true", help="Verify browser + prompt + virtual audio without WS")
    p.add_argument("--auto-start", action="store_true", default=False, help="Auto-click task Start button before handing control to Icarus")
    p.add_argument("--audio-kind", type=int, choices=(2, 3), default=3, help="Binary media kind for monitor PCM (3=desktop/env, 2=legacy mic)")
    p.add_argument("--ws-url", default=DEFAULT_WS_URL)
    p.add_argument("--lang", default="en", choices=("en", "zh"))
    p.add_argument("--fps", type=float, default=10.0, help="Base change-gated live frame cadence (bursts up to 20 FPS on motion)")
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
                    _run_live_task(browser, sink, t, args.ws_url, lang=args.lang, max_seconds=max_s, fps=args.fps, auto_start=args.auto_start, audio_kind=args.audio_kind)
                    for t in tasks
                ]
                ok = all(r.get("error") is None for r in results)

    scores = {r["task"]: r.get("score") for r in results}
    payload = {
        "run_id": run_id, "mode": "dry-check" if args.dry_check else "live",
        "ws_url": None if args.dry_check else args.ws_url, "lang": args.lang,
        "quick": args.quick, "auto_start": args.auto_start,
        "audio_kind": args.audio_kind, "fps": args.fps,
        "results": results, "comparison": compute_deltas(scores),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[arena_runner] mode={payload['mode']} ok={ok} out={out_path}")
    for r in results:
        print(f"  - {r['task']}: score={r.get('score')} prompt_chars={r['prompt_chars']} elapsed={r['elapsed_s']}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
