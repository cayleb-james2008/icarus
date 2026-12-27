"""Low-level Wayland Unix-socket wire-protocol helpers for virtual input."""
from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess


def wl_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    pad = (4 - (len(raw) % 4)) % 4
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def wl_msg(oid: int, op: int, payload: bytes = b"") -> bytes:
    size = 8 + len(payload)
    return struct.pack("<II", oid, (size << 16) | (op & 0xFFFF)) + payload


def wl_fixed(val: float) -> int:
    return int(round(val * 256.0))


def resolve_wayland_socket_path() -> str:
    wl = (os.environ.get("WAYLAND_DISPLAY") or "").strip()
    if not wl:
        raise RuntimeError("WAYLAND_DISPLAY is unset")
    if os.path.isabs(wl):
        return wl
    rt = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    if not rt:
        raise RuntimeError("XDG_RUNTIME_DIR is unset")
    return os.path.join(rt, wl)


def send_fd_msg(sock: socket.socket, msg: bytes, fd: int) -> None:
    anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", fd))]
    sock.sendmsg([msg], anc)


def active_window_xwayland() -> bool:
    if not shutil.which("hyprctl"):
        return False
    try:
        out = subprocess.check_output(
            ["hyprctl", "activewindow", "-j"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.5,
        )
        return bool(json.loads(out).get("xwayland", False))
    except Exception:
        return False


def query_monitor_size(default: tuple[int, int] = (3440, 1440)) -> tuple[int, int]:
    if not shutil.which("hyprctl"):
        return default
    try:
        out = subprocess.check_output(
            ["hyprctl", "monitors", "-j"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.5,
        )
        mons = json.loads(out)
        if mons:
            m = next((x for x in mons if x.get("focused")), mons[0])
            scale = float(m.get("scale") or 1.0)
            w = max(1, int(round(float(m["width"]) / scale)))
            h = max(1, int(round(float(m["height"]) / scale)))
            return (w, h)
    except Exception:
        pass
    return default
