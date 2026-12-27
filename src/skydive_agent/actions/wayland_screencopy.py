"""Direct Wayland `zwlr_screencopy_manager_v1` capture with double-buffered memfd SHM."""
from __future__ import annotations

import io
import mmap
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .wayland_wire import resolve_wayland_socket_path, send_fd_msg, wl_msg, wl_str

try:
    import cv2  # type: ignore[import-untyped]
except Exception:
    cv2 = None  # type: ignore[assignment]
try:
    from turbojpeg import TJPF_BGR, TJPF_BGRX, TJPF_RGBX, TurboJPEG  # type: ignore[import-untyped]
    _TJ: Any = TurboJPEG()
except Exception:
    TJPF_BGR = TJPF_BGRX = TJPF_RGBX = None  # type: ignore[assignment]
    _TJ = None
WL_SHM_ARGB8888, WL_SHM_XRGB8888 = 0, 1
DRM_ABGR8888, DRM_XBGR8888 = 0x34324241, 0x34324258
DRM_ARGB2101010, DRM_XRGB2101010 = 0x30335241, 0x30335258
DRM_ABGR2101010, DRM_XBGR2101010 = 0x30334241, 0x30334258
_FORMAT_RANK = {f: i for i, f in enumerate((
    WL_SHM_XRGB8888, WL_SHM_ARGB8888, DRM_XBGR8888, DRM_ABGR8888,
    DRM_XRGB2101010, DRM_ARGB2101010, DRM_XBGR2101010, DRM_ABGR2101010,
))}
_Y_INVERT_FLAG = 1


@dataclass
class _ShmSlot:
    fd: int; mm: mmap.mmap; pool_id: int; buf_id: int
    width: int; height: int; stride: int; fmt: int; size: int


@dataclass(frozen=True)
class RawFrame:
    bgr: np.ndarray; width: int; height: int; fmt: int; output_name: str; t_mono: float


def _target_size(w: int, h: int, max_edge: int) -> tuple[int, int]:
    long_edge = max(w, h)
    if long_edge <= max_edge:
        return w, h
    r = max_edge / float(long_edge)
    return max(1, int(round(w * r))), max(1, int(round(h * r)))


def decode_shm_to_bgr(
    raw_buf: memoryview | bytes | np.ndarray, width: int, height: int, stride: int, fmt: int, *, y_invert: bool = False
) -> np.ndarray:
    """Convert a wl_shm buffer into a contiguous HxWx3 uint8 BGR ndarray."""
    pix = np.frombuffer(raw_buf, dtype=np.uint8, count=stride * height).reshape((height, stride))[:, : width * 4]
    if fmt in (WL_SHM_ARGB8888, WL_SHM_XRGB8888):
        bgr = np.ascontiguousarray(pix.reshape((height, width, 4))[:, :, :3])
    elif fmt in (DRM_ABGR8888, DRM_XBGR8888):
        bgr = np.ascontiguousarray(pix.reshape((height, width, 4))[:, :, 2::-1])
    elif fmt in (DRM_ARGB2101010, DRM_XRGB2101010, DRM_ABGR2101010, DRM_XBGR2101010):
        u32 = np.ascontiguousarray(pix).view(np.uint32).reshape((height, width))
        bgr = np.empty((height, width, 3), dtype=np.uint8)
        b_sh, r_sh = (2, 22) if fmt in (DRM_ARGB2101010, DRM_XRGB2101010) else (22, 2)
        bgr[:, :, 0] = ((u32 >> b_sh) & 0xFF).astype(np.uint8)
        bgr[:, :, 1] = ((u32 >> 12) & 0xFF).astype(np.uint8)
        bgr[:, :, 2] = ((u32 >> r_sh) & 0xFF).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported wl_shm format: 0x{fmt:08x}")
    return np.ascontiguousarray(bgr[::-1]) if y_invert else bgr


def resize_and_encode_bgr(bgr: np.ndarray, *, max_edge: int = 960, jpeg_quality: int = 82) -> tuple[bytes, int, int]:
    """Resize BGR image to fit max_edge and JPEG-encode via PyTurboJPEG (PIL fallback)."""
    h, w = bgr.shape[:2]
    nw, nh = _target_size(w, h, max_edge)
    if (nw, nh) != (w, h):
        if cv2 is not None:
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            from PIL import Image
            bgr = np.asarray(Image.fromarray(bgr[:, :, ::-1]).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)[:, :, ::-1].copy()
    q = max(30, min(95, int(jpeg_quality)))
    if _TJ is not None and TJPF_BGR is not None:
        return _TJ.encode(np.ascontiguousarray(bgr), quality=q, pixel_format=TJPF_BGR), nw, nh
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(bgr[:, :, ::-1]).save(buf, format="JPEG", quality=q)
    return buf.getvalue(), nw, nh


def encode_shm_frame(
    raw_buf: memoryview | bytes | np.ndarray, width: int, height: int, stride: int, fmt: int,
    *, max_edge: int = 960, jpeg_quality: int = 82, y_invert: bool = False, thumb_size: tuple[int, int] = (64, 36),
) -> tuple[bytes, int, int, np.ndarray]:
    """Zero-copy fast path: resize SHM view before format conversion and TurboJPEG encode."""
    nw, nh = _target_size(width, height, max_edge)
    q = max(30, min(95, int(jpeg_quality)))
    if cv2 is not None and fmt in (WL_SHM_ARGB8888, WL_SHM_XRGB8888, DRM_ABGR8888, DRM_XBGR8888):
        pix4 = np.frombuffer(raw_buf, dtype=np.uint8, count=stride * height).reshape((height, stride))[:, : width * 4].reshape((height, width, 4))
        small4 = cv2.resize(pix4, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (width, height) else pix4
        if y_invert:
            small4 = np.ascontiguousarray(small4[::-1])
        is_bgrx = fmt in (WL_SHM_ARGB8888, WL_SHM_XRGB8888)
        thumb = cv2.resize(cv2.cvtColor(small4, cv2.COLOR_BGRA2GRAY if is_bgrx else cv2.COLOR_RGBA2GRAY), thumb_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        if _TJ is not None and TJPF_BGRX is not None and TJPF_RGBX is not None:
            return _TJ.encode(np.ascontiguousarray(small4), quality=q, pixel_format=TJPF_BGRX if is_bgrx else TJPF_RGBX), nw, nh, thumb
        bgr = np.ascontiguousarray(small4[:, :, :3] if is_bgrx else small4[:, :, 2::-1])
        return (*resize_and_encode_bgr(bgr, max_edge=max_edge, jpeg_quality=q), thumb)
    bgr = decode_shm_to_bgr(raw_buf, width, height, stride, fmt, y_invert=y_invert)
    if cv2 is not None:
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (width, height) else bgr
        thumb = cv2.resize(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), thumb_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        if _TJ is not None and TJPF_BGR is not None:
            return _TJ.encode(np.ascontiguousarray(small), quality=q, pixel_format=TJPF_BGR), nw, nh, thumb
        return (*resize_and_encode_bgr(small, max_edge=max_edge, jpeg_quality=q), thumb)
    from PIL import Image
    thumb = np.asarray(Image.fromarray(bgr[:, :, ::-1]).convert("L").resize(thumb_size, Image.BILINEAR), dtype=np.float32)
    return (*resize_and_encode_bgr(bgr, max_edge=max_edge, jpeg_quality=q), thumb)


class WaylandScreencopy:
    """Persistent double-buffered `zwlr_screencopy_manager_v1` client."""

    def __init__(self, *, sock_path: str | None = None, overlay_cursor: bool = False) -> None:
        self._sock_path, self._overlay_cursor = sock_path or resolve_wayland_socket_path(), int(bool(overlay_cursor))
        self._sock: socket.socket | None = None
        self._lock, self._next_id, self._recv_buf = threading.RLock(), 2, b""
        self._globals: dict[str, list[tuple[int, int]]] = {}
        self._reg_id = self._shm_id = self._mgr_id = self._slot_idx = 0
        self._outputs: dict[int, dict[str, Any]] = {}
        self._slots: list[_ShmSlot | None] = [None, None]

    def _alloc(self) -> int:
        oid, self._next_id = self._next_id, self._next_id + 1
        return oid

    def _read_events(self, timeout: float = 2.0) -> list[tuple[int, int, bytes]]:
        assert self._sock is not None
        self._sock.settimeout(timeout)
        chunk = self._sock.recv(65536)
        if not chunk: raise RuntimeError("Wayland socket closed")
        buf, events = self._recv_buf + chunk, []
        while len(buf) >= 8:
            oid, sz_op = struct.unpack_from("<II", buf, 0)
            sz, op = sz_op >> 16, sz_op & 0xFFFF
            if sz < 8 or len(buf) < sz: break
            events.append((oid, op, buf[8:sz])); buf = buf[sz:]
        self._recv_buf = buf
        return events

    def _handle_common(self, oid: int, op: int, payload: bytes) -> None:
        if oid == 1 and op == 0:
            err_oid, code, slen = struct.unpack_from("<III", payload, 0)
            raise RuntimeError(f"Wayland error obj={err_oid} code={code}: {payload[12:12 + max(0, slen - 1)].decode('utf-8', 'replace')}")
        if oid == self._reg_id and op == 0:
            name, slen = struct.unpack_from("<II", payload, 0)
            iface = payload[8 : 8 + slen - 1].decode("utf-8", "replace")
            (ver,) = struct.unpack_from("<I", payload, 8 + slen + ((4 - (slen % 4)) % 4))
            self._globals.setdefault(iface, []).append((name, ver))
        elif oid in self._outputs and op == 4 and len(payload) >= 4:
            (slen,) = struct.unpack_from("<I", payload, 0)
            self._outputs[oid]["name"] = payload[4 : 4 + max(0, slen - 1)].decode("utf-8", "replace")

    def _bind(self, name: int, ver: int, iface: str, max_ver: int) -> int:
        assert self._sock is not None
        oid = self._alloc()
        self._sock.sendall(wl_msg(self._reg_id, 0, struct.pack("<I", name) + wl_str(iface) + struct.pack("<II", min(ver, max_ver), oid)))
        return oid

    def _roundtrip(self) -> None:
        assert self._sock is not None
        sync_id = self._alloc()
        self._sock.sendall(wl_msg(1, 0, struct.pack("<I", sync_id)))
        while True:
            for oid, op, payload in self._read_events():
                self._handle_common(oid, op, payload)
                if oid == sync_id and op == 0:
                    return

    def connect(self) -> None:
        with self._lock:
            if self._sock is not None:
                return
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(self._sock_path)
            self._sock, self._reg_id = s, self._alloc()
            s.sendall(wl_msg(1, 1, struct.pack("<I", self._reg_id)))
            self._roundtrip()
            for req in ("wl_shm", "wl_output", "zwlr_screencopy_manager_v1"):
                if req not in self._globals:
                    self.close()
                    raise RuntimeError(f"Compositor missing required global: {req}")
            self._shm_id = self._bind(*self._globals["wl_shm"][0], "wl_shm", 1)
            self._mgr_id = self._bind(*self._globals["zwlr_screencopy_manager_v1"][0], "zwlr_screencopy_manager_v1", 3)
            for out_name, out_ver in self._globals["wl_output"]:
                self._outputs[self._bind(out_name, out_ver, "wl_output", 4)] = {"name": "", "ver": out_ver}
            self._roundtrip()

    def _pick_output(self, output_name: str | None) -> tuple[int, str]:
        if output_name and output_name != "auto":
            for oid, info in self._outputs.items():
                if str(info.get("name", "")).lower() == output_name.lower():
                    return oid, str(info["name"])
        oid = next(iter(self._outputs))
        return oid, str(self._outputs[oid].get("name") or "DP-1")

    def _destroy_slot(self, slot: _ShmSlot) -> None:
        if self._sock is not None:
            try: self._sock.sendall(wl_msg(slot.buf_id, 0) + wl_msg(slot.pool_id, 1))
            except OSError: pass
        for fn in (slot.mm.close, lambda: os.close(slot.fd)):
            try: fn()
            except Exception: pass

    def _ensure_slot(self, idx: int, w: int, h: int, stride: int, fmt: int) -> _ShmSlot:
        assert self._sock is not None
        cur, size = self._slots[idx], stride * h
        if cur and (cur.width, cur.height, cur.stride, cur.fmt) == (w, h, stride, fmt):
            return cur
        if cur is not None:
            self._destroy_slot(cur)
        fd = os.memfd_create(f"icarus_sc_{idx}", os.MFD_CLOEXEC)
        os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        pool_id, buf_id = self._alloc(), self._alloc()
        send_fd_msg(self._sock, wl_msg(self._shm_id, 0, struct.pack("<Ii", pool_id, size)), fd)
        self._sock.sendall(wl_msg(pool_id, 0, struct.pack("<IiiiiI", buf_id, 0, w, h, stride, fmt)))
        slot = _ShmSlot(fd, mm, pool_id, buf_id, w, h, stride, fmt, size)
        self._slots[idx] = slot
        return slot

    def capture_slot(self, *, output_name: str | None = None, timeout: float = 1.5) -> tuple[_ShmSlot, bool, str]:
        with self._lock:
            self.connect()
            assert self._sock is not None
            out_id, out_label = self._pick_output(output_name)
            fid = self._alloc()
            self._sock.sendall(wl_msg(self._mgr_id, 0, struct.pack("<IiI", fid, self._overlay_cursor, out_id)))
            try:
                offers: list[tuple[int, int, int, int]] = []
                flags, copied, slot, deadline = 0, False, None, time.monotonic() + timeout
                mgr_ver = self._globals["zwlr_screencopy_manager_v1"][0][1]
                while True:
                    for oid, op, payload in self._read_events(timeout=max(0.05, deadline - time.monotonic())):
                        self._handle_common(oid, op, payload)
                        if oid != fid:
                            continue
                        if op == 0 and len(payload) >= 16:
                            offers.append(struct.unpack_from("<IIII", payload, 0))
                        elif op == 1 and len(payload) >= 4:
                            (flags,) = struct.unpack_from("<I", payload, 0)
                        elif (op == 6 or (op == 0 and mgr_ver < 3)) and not copied:
                            supported = [o for o in offers if o[0] in _FORMAT_RANK]
                            if not supported:
                                raise RuntimeError(f"No supported wl_shm format: {[hex(o[0]) for o in offers]}")
                            fmt, w, h, stride = min(supported, key=lambda o: _FORMAT_RANK[o[0]])
                            idx, self._slot_idx = self._slot_idx, self._slot_idx ^ 1
                            slot = self._ensure_slot(idx, w, h, stride, fmt)
                            self._sock.sendall(wl_msg(fid, 0, struct.pack("<I", slot.buf_id)))
                            copied = True
                        elif op == 2 and slot is not None:
                            return slot, bool(flags & _Y_INVERT_FLAG), out_label
                        elif op == 3:
                            raise RuntimeError("zwlr_screencopy_frame_v1 failed")
            finally:
                try: self._sock.sendall(wl_msg(fid, 1))
                except OSError: pass

    def capture_raw(self, *, output_name: str | None = None, timeout: float = 1.5) -> RawFrame:
        with self._lock:
            slot, y_inv, out_label = self.capture_slot(output_name=output_name, timeout=timeout)
            return RawFrame(decode_shm_to_bgr(slot.mm, slot.width, slot.height, slot.stride, slot.fmt, y_invert=y_inv), slot.width, slot.height, slot.fmt, out_label, time.monotonic())

    def capture_jpeg(self, *, output_name: str | None = None, max_edge: int = 960, jpeg_quality: int = 82, timeout: float = 1.5) -> tuple[bytes, int, int, np.ndarray, int, int, str]:
        with self._lock:
            slot, y_inv, out_label = self.capture_slot(output_name=output_name, timeout=timeout)
            jpg, nw, nh, thumb = encode_shm_frame(slot.mm, slot.width, slot.height, slot.stride, slot.fmt, max_edge=max_edge, jpeg_quality=jpeg_quality, y_invert=y_inv)
            return jpg, nw, nh, thumb, slot.width, slot.height, out_label

    def close(self) -> None:
        with self._lock:
            for i, slot in enumerate(self._slots):
                if slot is not None:
                    self._destroy_slot(slot)
                    self._slots[i] = None
            if self._sock is not None:
                try: self._sock.close()
                except OSError: pass
                self._sock = None
            self._outputs.clear(); self._globals.clear(); self._recv_buf = b""
