"""Pure-Python Wayland virtual pointer & keyboard client for Hyprland/wlroots."""
from __future__ import annotations

import math, os, shutil, socket, struct, subprocess, threading, time
from typing import Callable, Sequence

from .wayland_keymap import KEY_NAMES, MOD_BITS, build_us_xkb_keymap
from .wayland_wire import (
    active_window_xwayland as _active_window_xwayland, query_monitor_size as _query_monitor_size,
    resolve_wayland_socket_path as _resolve_socket_path, send_fd_msg as _send_fd_msg,
    wl_fixed as _wl_fixed, wl_msg as _wl_msg, wl_str as _wl_str,
)

_BTN_CODES = {"left": 0x110, "right": 0x111, "middle": 0x112}
_MOD_KEYCODES = {"shift": 42, "ctrl": 29, "alt": 56, "super": 125}
_SHIFTED_US = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
    "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\", ":": ";", '"': "'", "~": "`", "<": ",", ">": ".", "?": "/",
}


def ascii_char_to_key(ch: str) -> tuple[int, bool] | None:
    """Map a printable US ASCII character (or tab) to `(evdev_keycode, needs_shift)`."""
    if ch == " ": return (KEY_NAMES["space"], False)
    if ch == "\t": return (KEY_NAMES["tab"], False)
    if "a" <= ch <= "z": return (KEY_NAMES[ch], False)
    if "A" <= ch <= "Z": return (KEY_NAMES[ch.lower()], True)
    if ch in _SHIFTED_US: return (KEY_NAMES[_SHIFTED_US[ch]], True)
    kc = KEY_NAMES.get(ch)
    return (kc, False) if kc is not None else None


class WaylandVirtualInput:
    """Thread-safe virtual pointer & keyboard over wlroots Wayland protocols."""

    def __init__(self, *, sock_path: str | None = None, screen_size: tuple[int, int] | None = None) -> None:
        self._sock_path = sock_path or _resolve_socket_path()
        self._sock: socket.socket | None = None
        self._lock = threading.RLock()
        self._next_id, self._seat_id, self._vptr_id, self._vkbd_id, self._mod_mask = 2, 0, 0, 0, 0
        self._globals: dict[str, tuple[int, int]] = {}
        self._keymap_loaded = False
        self._pressed_btns: set[int] = set()
        self._pressed_keys: set[int] = set()
        self._start, self._last_xy = time.monotonic(), (0, 0)
        self._screen_w, self._screen_h = screen_size or _query_monitor_size()
        self._on_synthetic_move: Callable[[int, int], None] | None = None

    @property
    def last_xy(self) -> tuple[int, int]: return self._last_xy
    def set_move_callback(self, cb: Callable[[int, int], None] | None) -> None: self._on_synthetic_move = cb
    def _alloc(self) -> int: oid = self._next_id; self._next_id += 1; return oid
    def _ts(self) -> int: return int((time.monotonic() - self._start) * 1000.0) & 0xFFFFFFFF
    def _recv_until_sync(self, sync_id: int) -> None:
        assert self._sock is not None
        buf = b""; self._sock.settimeout(2.0)
        while True:
            chunk = self._sock.recv(65536)
            if not chunk: raise RuntimeError("Wayland socket closed during sync")
            buf += chunk
            while len(buf) >= 8:
                oid, sz_op = struct.unpack("<II", buf[:8])
                sz, op = sz_op >> 16, sz_op & 0xFFFF
                if sz < 8 or len(buf) < sz: break
                payload, buf = buf[8:sz], buf[sz:]
                if oid == 1 and op == 0:
                    err_oid, code, slen = struct.unpack("<III", payload[:12])
                    raise RuntimeError(f"Wayland error obj={err_oid} code={code}: {payload[12:12+max(0,slen-1)].decode('utf-8','replace')}")
                if oid == 2 and op == 0:
                    name, slen = struct.unpack("<II", payload[:8])
                    pad = (4 - (slen % 4)) % 4
                    self._globals[payload[8:8+slen-1].decode("utf-8", "replace")] = (name, struct.unpack("<I", payload[8+slen+pad:12+slen+pad])[0])
                elif oid == sync_id and op == 0: return

    def _bind(self, reg_id: int, iface: str, max_ver: int) -> int:
        assert self._sock is not None
        name, ver = self._globals[iface]; oid = self._alloc()
        self._sock.sendall(_wl_msg(reg_id, 0, struct.pack("<I", name) + _wl_str(iface) + struct.pack("<II", min(ver, max_ver), oid)))
        return oid

    def connect(self) -> None:
        with self._lock:
            if self._sock is not None: return
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(self._sock_path); self._sock = s
            reg_id, sync_id = self._alloc(), self._alloc()
            s.sendall(_wl_msg(1, 1, struct.pack("<I", reg_id)) + _wl_msg(1, 0, struct.pack("<I", sync_id)))
            self._recv_until_sync(sync_id)
            for req in ("wl_seat", "zwlr_virtual_pointer_manager_v1", "zwp_virtual_keyboard_manager_v1"):
                if req not in self._globals: raise RuntimeError(f"Wayland compositor missing global: {req}")
            self._seat_id = self._bind(reg_id, "wl_seat", 7)
            vptr_mgr, vkbd_mgr = self._bind(reg_id, "zwlr_virtual_pointer_manager_v1", 2), self._bind(reg_id, "zwp_virtual_keyboard_manager_v1", 1)
            self._vptr_id, self._vkbd_id = self._alloc(), self._alloc()
            s.sendall(_wl_msg(vptr_mgr, 0, struct.pack("<II", self._seat_id, self._vptr_id)) + _wl_msg(vkbd_mgr, 0, struct.pack("<II", self._seat_id, self._vkbd_id)))
            self._load_keymap(); self.roundtrip()

    def _load_keymap(self) -> None:
        assert self._sock is not None
        if self._keymap_loaded: return
        km, fd = build_us_xkb_keymap(), os.memfd_create("skydive-xkb", os.MFD_CLOEXEC)
        try:
            os.write(fd, km); os.lseek(fd, 0, os.SEEK_SET)
            _send_fd_msg(self._sock, _wl_msg(self._vkbd_id, 0, struct.pack("<II", 1, len(km))), fd)
            self._keymap_loaded = True
        finally: os.close(fd)

    def roundtrip(self) -> None:
        with self._lock:
            self.connect(); assert self._sock is not None
            sync_id = self._alloc()
            self._sock.sendall(_wl_msg(1, 0, struct.pack("<I", sync_id)))
            self._recv_until_sync(sync_id)

    def _emit_motion_abs(self, x: float, y: float) -> None:
        assert self._sock is not None
        cx, cy = max(0, min(self._screen_w - 1, int(round(x)))), max(0, min(self._screen_h - 1, int(round(y))))
        self._sock.sendall(_wl_msg(self._vptr_id, 1, struct.pack("<IIIII", self._ts(), cx, cy, self._screen_w, self._screen_h)) + _wl_msg(self._vptr_id, 4))
        self._last_xy = (cx, cy)
        if self._on_synthetic_move is not None: self._on_synthetic_move(cx, cy)

    def move_abs(self, x: int, y: int, *, smooth: bool = True) -> None:
        with self._lock:
            self.connect()
            x0, y0 = self._last_xy
            dist = math.hypot(x - x0, y - y0)
            if smooth and dist > 24.0:
                steps = max(4, min(14, int(dist // 90)))
                for i in range(1, steps + 1):
                    e = 1.0 - (1.0 - i / float(steps)) ** 3
                    self._emit_motion_abs(x0 + (x - x0) * e, y0 + (y - y0) * e)
                    time.sleep(0.004)
            else:
                self._emit_motion_abs(x, y)
            self.roundtrip()

    def move_stream(self, points: Sequence[tuple[float, float]], *, duration_s: float = 0.0, roundtrip_each: bool = False) -> None:
        if not points: return
        with self._lock:
            self.connect()
            n, t0 = len(points), time.monotonic()
            for i, (px, py) in enumerate(points):
                self._emit_motion_abs(px, py)
                if roundtrip_each: self.roundtrip()
                if duration_s > 0.0 and n > 1 and i + 1 < n:
                    wait = (t0 + duration_s * ((i + 1) / float(n))) - time.monotonic()
                    if wait > 0.0: time.sleep(wait)
            if not roundtrip_each: self.roundtrip()

    def _emit_button(self, name: str, pressed: bool) -> None:
        assert self._sock is not None
        code = _BTN_CODES.get(name.lower(), 0x110)
        self._sock.sendall(_wl_msg(self._vptr_id, 2, struct.pack("<III", self._ts(), code, 1 if pressed else 0)) + _wl_msg(self._vptr_id, 4))
        (self._pressed_btns.add if pressed else self._pressed_btns.discard)(code)

    def button(self, name: str, pressed: bool) -> None:
        with self._lock: self.connect(); self._emit_button(name, pressed); self.roundtrip()

    def _mouse_at(self, x: int, y: int, button: str, pressed: bool, *, smooth: bool = False) -> None:
        with self._lock:
            self.connect()
            self.move_abs(x, y, smooth=True) if smooth else self._emit_motion_abs(x, y)
            self._emit_button(button, pressed); self.roundtrip()

    def mouse_down(self, x: int, y: int, button: str = "left", *, smooth: bool = False) -> None:
        self._mouse_at(x, y, button, True, smooth=smooth)

    def mouse_up(self, x: int, y: int, button: str = "left", *, smooth: bool = False) -> None:
        self._mouse_at(x, y, button, False, smooth=smooth)

    def click(self, x: int, y: int, *, button: str = "left", count: int = 1, smooth: bool = True) -> None:
        n = max(1, count)
        if not smooth:
            with self._lock:
                self.connect(); self._emit_motion_abs(x, y)
                for _ in range(n): self._emit_button(button, True); self._emit_button(button, False)
                self.roundtrip()
            return
        self.move_abs(x, y, smooth=True)
        for i in range(n):
            self.button(button, True); time.sleep(0.02); self.button(button, False)
            if i + 1 < n: time.sleep(0.04)

    def drag(self, x1: int, y1: int, x2: int, y2: int, *, steps: int = 12) -> None:
        self.move_abs(x1, y1, smooth=True); self.button("left", True); time.sleep(0.02)
        s = max(2, steps)
        self.move_stream([(x1 + (x2 - x1) * (i / float(s)), y1 + (y2 - y1) * (i / float(s))) for i in range(1, s + 1)], duration_s=0.008 * s)
        self.button("left", False)

    def scroll(self, dx: float = 0.0, dy: float = 0.0) -> None:
        with self._lock:
            self.connect(); assert self._sock is not None
            for axis, val in ((0, dy), (1, dx)):
                if val:
                    amt = max(-120.0, min(120.0, val * (15.0 if abs(val) <= 10 else 0.25)))
                    self._sock.sendall(_wl_msg(self._vptr_id, 3, struct.pack("<IIi", self._ts(), axis, _wl_fixed(amt))))
            self._sock.sendall(_wl_msg(self._vptr_id, 4)); self.roundtrip()

    def _emit_key(self, keycode: int, pressed: bool) -> None:
        assert self._sock is not None
        self._sock.sendall(_wl_msg(self._vkbd_id, 1, struct.pack("<III", self._ts(), keycode, 1 if pressed else 0)))
        (self._pressed_keys.add if pressed else self._pressed_keys.discard)(keycode)

    def _emit_mods(self, depressed: int) -> None:
        assert self._sock is not None; self._mod_mask = depressed
        self._sock.sendall(_wl_msg(self._vkbd_id, 2, struct.pack("<IIII", depressed, 0, 0, 0)))

    def _norm_key(self, key: str) -> tuple[str, int]:
        k = key.strip().lower()
        k = "ctrl" if k in ("cmd", "command") else ("alt" if k in ("opt", "option") else k)
        kc = KEY_NAMES.get(k)
        if kc is None: raise ValueError(f"Unknown Wayland key name: {key!r}")
        return k, kc

    def _set_key_state(self, key: str, pressed: bool) -> None:
        with self._lock:
            self.connect(); k, kc = self._norm_key(key); self._emit_key(kc, pressed)
            if k in MOD_BITS: self._emit_mods((self._mod_mask | MOD_BITS[k]) if pressed else (self._mod_mask & ~MOD_BITS[k]))
            self.roundtrip()

    def key_down(self, key: str) -> None: self._set_key_state(key, True)
    def key_up(self, key: str) -> None: self._set_key_state(key, False)

    def key_combo(self, keys: list[str]) -> None:
        with self._lock:
            self.connect()
            norm = [k.strip().lower() for k in keys if k.strip()]
            if not norm: return
            mods = ["ctrl" if m in ("cmd", "command") else ("alt" if m in ("opt", "option") else m) for m in norm[:-1] if m in MOD_BITS]
            _, kc = self._norm_key(norm[-1])
            mask = 0
            for m in mods: mask |= MOD_BITS[m]; self._emit_key(_MOD_KEYCODES[m], True)
            if mask: self._emit_mods(mask)
            self._emit_key(kc, True); time.sleep(0.015); self._emit_key(kc, False)
            for m in reversed(mods): self._emit_key(_MOD_KEYCODES[m], False)
            if mask: self._emit_mods(0)
            self.roundtrip()

    def _type_ascii_direct(self, text: str) -> bool:
        mapped = [ascii_char_to_key(ch) for ch in text]
        if any(m is None for m in mapped): return False
        shift_bit, shift_kc = MOD_BITS["shift"], _MOD_KEYCODES["shift"]
        with self._lock:
            self.connect()
            shift_on = False
            for kc, need_shift in mapped:  # type: ignore[misc]
                if need_shift != shift_on:
                    self._emit_key(shift_kc, need_shift)
                    self._emit_mods((self._mod_mask | shift_bit) if need_shift else (self._mod_mask & ~shift_bit))
                    shift_on = need_shift
                self._emit_key(kc, True); self._emit_key(kc, False)
            if shift_on:
                self._emit_key(shift_kc, False); self._emit_mods(self._mod_mask & ~shift_bit)
            self.roundtrip()
        return True

    def type_text(self, text: str) -> None:
        if not text: return
        use_paste = _active_window_xwayland() or any(ord(c) > 127 for c in text) or ("\n" in text) or len(text) > 160
        if not use_paste:
            try:
                if self._type_ascii_direct(text): return
            except Exception: pass
            if shutil.which("wtype") and subprocess.run(["wtype", "--", text], capture_output=True, timeout=5.0).returncode == 0:
                return
        self._type_via_clipboard(text)

    def _type_via_clipboard(self, text: str) -> None:
        if not (shutil.which("wl-copy") and shutil.which("wl-paste")):
            raise RuntimeError("wl-copy/wl-paste required for clipboard text entry on Wayland")
        try:
            r = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, timeout=0.6)
            prev: bytes | None = r.stdout if r.returncode == 0 else None
        except Exception: prev = None
        subprocess.run(["wl-copy", "--"], input=text.encode("utf-8"), timeout=1.5, check=True)
        time.sleep(0.03); self.key_combo(["ctrl", "v"]); time.sleep(0.08)
        if prev is not None:
            try: subprocess.run(["wl-copy", "--"], input=prev, timeout=1.0)
            except Exception: pass

    def release_all(self) -> None:
        with self._lock:
            if self._sock is None: return
            try:
                for btn in list(self._pressed_btns):
                    self._sock.sendall(_wl_msg(self._vptr_id, 2, struct.pack("<III", self._ts(), btn, 0)))
                self._pressed_btns.clear(); self._sock.sendall(_wl_msg(self._vptr_id, 4))
                for kc in list(self._pressed_keys):
                    self._sock.sendall(_wl_msg(self._vkbd_id, 1, struct.pack("<III", self._ts(), kc, 0)))
                self._pressed_keys.clear()
                if self._mod_mask: self._emit_mods(0)
                self.roundtrip()
            except Exception: pass

    def close(self) -> None:
        with self._lock:
            self.release_all()
            if self._sock is not None:
                try: self._sock.close()
                except Exception: pass
                self._sock = None
