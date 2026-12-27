"""Fast Hyprland/Wayland screen capture via `grim -t ppm -` with perceptual diffing."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from ..types import ScreenFrame


@dataclass(frozen=True)
class MonitorInfo:
    name: str
    x: int
    y: int
    width: int
    height: int
    scale: float
    focused: bool


def query_hypr_monitors() -> list[MonitorInfo]:
    if not shutil.which("hyprctl"):
        return []
    try:
        out = subprocess.check_output(
            ["hyprctl", "monitors", "-j"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.5,
        )
        raw = json.loads(out)
        mons: list[MonitorInfo] = []
        for m in raw:
            scale = float(m.get("scale") or 1.0)
            mons.append(
                MonitorInfo(
                    name=str(m["name"]),
                    x=int(m.get("x") or 0),
                    y=int(m.get("y") or 0),
                    width=max(1, int(round(float(m["width"]) / scale))),
                    height=max(1, int(round(float(m["height"]) / scale))),
                    scale=scale,
                    focused=bool(m.get("focused", False)),
                )
            )
        return mons
    except Exception:
        return []


def query_active_window() -> dict[str, Any]:
    if not shutil.which("hyprctl"):
        return {}
    try:
        out = subprocess.check_output(
            ["hyprctl", "activewindow", "-j"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.5,
        )
        data = json.loads(out)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def query_cursor_pos() -> tuple[int, int] | None:
    if not shutil.which("hyprctl"):
        return None
    try:
        out = subprocess.check_output(
            ["hyprctl", "cursorpos"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.2,
        ).strip()
        if "," in out:
            x, y = out.split(",", 1)
            return (int(float(x.strip())), int(float(y.strip())))
    except Exception:
        pass
    return None


def compute_thumb_gray(img: Image.Image, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    small = img.convert("L").resize(size, Image.BILINEAR)
    return np.asarray(small, dtype=np.float32)


def frame_diff_mad(prev: np.ndarray | None, curr: np.ndarray) -> float:
    if prev is None or prev.shape != curr.shape:
        return 255.0
    return float(np.mean(np.abs(curr - prev)))


class HyprCapture:
    """Sub-60ms grim PPM capture + downscale + JPEG encoder with change gating."""

    def __init__(self, *, max_edge: int = 960, jpeg_quality: int = 82, monitor: str = "auto") -> None:
        self.max_edge = max(480, min(3840, int(max_edge)))
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self.monitor = monitor
        self._last_thumb: np.ndarray | None = None
        self._seq = 0

    def _pick_monitor(self) -> MonitorInfo | None:
        mons = query_hypr_monitors()
        if not mons:
            return None
        if self.monitor and self.monitor != "auto":
            for m in mons:
                if m.name.lower() == self.monitor.lower():
                    return m
        return next((m for m in mons if m.focused), mons[0])

    def capture_pil(self) -> tuple[Image.Image, MonitorInfo | None, float]:
        t0 = time.perf_counter()
        mon = self._pick_monitor()
        cmd = ["grim", "-t", "ppm"]
        if mon is not None:
            cmd.extend(["-o", mon.name])
        cmd.append("-")
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=3.0)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img, mon, (time.perf_counter() - t0) * 1000.0

    def capture(self, *, force: bool = True, diff_threshold: float = 1.2) -> ScreenFrame | None:
        img, mon, _cap_ms = self.capture_pil()
        thumb = compute_thumb_gray(img)
        if not force and frame_diff_mad(self._last_thumb, thumb) < diff_threshold:
            return None
        self._last_thumb = thumb

        w, h = img.size
        long_edge = max(w, h)
        if long_edge > self.max_edge:
            ratio = self.max_edge / float(long_edge)
            nw = max(1, int(round(w * ratio)))
            nh = max(1, int(round(h * ratio)))
            img = img.resize((nw, nh), Image.BILINEAR)
        else:
            nw, nh = w, h

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=self.jpeg_quality)
        self._seq += 1
        bounds = (mon.x, mon.y, mon.width, mon.height) if mon else (0, 0, w, h)
        return ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=nw,
            height=nh,
            seq=self._seq,
            display_bounds=bounds,
            display_id=mon.name if mon else "DP-1",
        )
