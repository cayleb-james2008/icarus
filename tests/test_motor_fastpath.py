"""Deterministic unit & loopback-socket benchmarks for motor fastpath (zero live desktop input)."""
from __future__ import annotations

import io, os, socket, struct, threading, time
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from skydive_agent.actions.hypr_executor import HyprlandExecutor
from skydive_agent.actions.takeover_guard import TakeoverGuard, TakeoverSnapshot, compute_frame_diff_bbox
from skydive_agent.actions.wayland_input import WaylandVirtualInput, ascii_char_to_key
from skydive_agent.actions.wayland_keymap import KEY_NAMES, MOD_BITS
from skydive_agent.actions.wayland_servo import CatmullRomStroke, PointerServo
from skydive_agent.actions.wayland_wire import wl_msg, wl_str
from skydive_agent.types import ScreenFrame


class FakeWaylandServer:
    """Minimal loopback Wayland compositor implementing virtual pointer & keyboard globals."""
    GLOBALS = ((1, "wl_seat", 7), (2, "zwlr_virtual_pointer_manager_v1", 2), (3, "zwp_virtual_keyboard_manager_v1", 1))

    def __init__(self, sock_path: Path) -> None:
        self.sock_path = sock_path
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists(): sock_path.unlink()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path)); self._srv.listen(1); self._srv.settimeout(0.2)
        self._stop, self._lock = threading.Event(), threading.Lock()
        self.events: list[tuple] = []
        self._vptr_id = self._vkbd_id = self._vptr_mgr = self._vkbd_mgr = self._reg_id = 0
        self._thread = threading.Thread(target=self._serve, name="fake-wayland", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        conn: socket.socket | None = None
        while not self._stop.is_set() and conn is None:
            try: conn, _ = self._srv.accept()
            except socket.timeout: continue
            except OSError: return
        if conn is None: return
        conn.settimeout(0.2); buf = b""
        try:
            while not self._stop.is_set():
                try: data, anc, _, _ = conn.recvmsg(65536, 1024)
                except socket.timeout: continue
                for level, ctype, cdata in anc:
                    if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                        for (fd,) in struct.iter_unpack("i", cdata[: (len(cdata) // 4) * 4]):
                            try: os.close(fd)
                            except OSError: pass
                if not data: break
                buf += data
                while len(buf) >= 8:
                    oid, sz_op = struct.unpack("<II", buf[:8])
                    sz, op = sz_op >> 16, sz_op & 0xFFFF
                    if sz < 8 or len(buf) < sz: break
                    payload, buf = buf[8:sz], buf[sz:]
                    self._handle(conn, oid, op, payload)
        finally: conn.close()

    def _handle(self, conn: socket.socket, oid: int, op: int, payload: bytes) -> None:
        if oid == 1 and op == 1:
            (self._reg_id,) = struct.unpack("<I", payload[:4])
            for gname, iface, ver in self.GLOBALS:
                conn.sendall(wl_msg(self._reg_id, 0, struct.pack("<I", gname) + wl_str(iface) + struct.pack("<I", ver)))
        elif oid == 1 and op == 0:
            conn.sendall(wl_msg(struct.unpack("<I", payload[:4])[0], 0, struct.pack("<I", 0)))
        elif oid == self._reg_id and op == 0:
            (slen,) = struct.unpack("<I", payload[4:8])
            iface, pad = payload[8:8+slen-1].decode("utf-8", "replace"), (4 - (slen % 4)) % 4
            _, new_id = struct.unpack("<II", payload[8+slen+pad:16+slen+pad])
            if iface == "zwlr_virtual_pointer_manager_v1": self._vptr_mgr = new_id
            elif iface == "zwp_virtual_keyboard_manager_v1": self._vkbd_mgr = new_id
        elif oid == self._vptr_mgr and op == 0: _, self._vptr_id = struct.unpack("<II", payload[:8])
        elif oid == self._vkbd_mgr and op == 0: _, self._vkbd_id = struct.unpack("<II", payload[:8])
        elif oid == self._vptr_id:
            with self._lock:
                if op == 1: _, x, y, _, _ = struct.unpack("<IIIII", payload[:20]); self.events.append(("motion", x, y))
                elif op == 2: _, code, st = struct.unpack("<III", payload[:12]); self.events.append(("button", code, st))
                elif op == 4: self.events.append(("frame",))
        elif oid == self._vkbd_id:
            with self._lock:
                if op == 1: _, kc, st = struct.unpack("<III", payload[:12]); self.events.append(("key", kc, st))
                elif op == 2: self.events.append(("mods", struct.unpack("<I", payload[:4])[0]))

    def snapshot_events(self) -> list[tuple]:
        with self._lock: return list(self.events)
    def clear_events(self) -> None:
        with self._lock: self.events.clear()
    def close(self) -> None:
        self._stop.set(); self._thread.join(timeout=1.0); self._srv.close()
        if self.sock_path.exists(): self.sock_path.unlink()


def _make_server(name: str) -> tuple[FakeWaylandServer, WaylandVirtualInput]:
    sock_path = Path.home() / "Work" / "scratch" / "icarus-w1" / f"{name}-{os.getpid()}.sock"
    srv = FakeWaylandServer(sock_path)
    inp = WaylandVirtualInput(sock_path=str(sock_path), screen_size=(1920, 1080))
    inp.connect()
    return srv, inp


def test_burst_click_under_5ms_loopback() -> None:
    srv, inp = _make_server("burst")
    try:
        srv.clear_events()
        count, t0 = 50, time.perf_counter()
        for i in range(count):
            inp.click(100 + i * 2, 200 + i, button="left", count=1, smooth=False)
        elapsed_s = time.perf_counter() - t0
        ms_per_click, actions_per_min = (elapsed_s * 1000.0) / count, (count / elapsed_s) * 60.0
        evs = srv.snapshot_events()
        assert len([e for e in evs if e[0] == "button" and e[2] == 1]) == count
        assert len([e for e in evs if e[0] == "button" and e[2] == 0]) == count
        assert ms_per_click < 5.0 and actions_per_min > 600.0
        print(f"BURST_BENCH: {count} clicks in {elapsed_s*1000:.2f}ms ({ms_per_click:.3f} ms/click, {actions_per_min:.0f} actions/min)")
    finally: inp.close(); srv.close()


def test_native_pointer_and_key_primitives() -> None:
    srv, inp = _make_server("prims")
    try:
        srv.clear_events()
        inp.mouse_down(120, 240, button="left")
        inp.move_stream([(150, 250), (180, 260), (210, 270)], duration_s=0.0)
        inp.mouse_up(210, 270, button="left")
        inp.key_down("shift"); inp.key_down("a"); inp.key_up("a"); inp.key_up("shift")
        evs = srv.snapshot_events()
        assert ("button", 0x110, 1) in evs and ("button", 0x110, 0) in evs
        assert [(m[1], m[2]) for m in evs if m[0] == "motion"] == [(120, 240), (150, 250), (180, 260), (210, 270), (210, 270)]
        assert ("mods", MOD_BITS["shift"]) in evs and ("mods", 0) in evs
        assert ("key", KEY_NAMES["a"], 1) in evs and ("key", KEY_NAMES["a"], 0) in evs
    finally: inp.close(); srv.close()


def test_ascii_direct_typing_and_clipboard_fallback() -> None:
    assert ascii_char_to_key("a") == (KEY_NAMES["a"], False)
    assert ascii_char_to_key("A") == (KEY_NAMES["a"], True)
    assert ascii_char_to_key("!") == (KEY_NAMES["1"], True)
    assert ascii_char_to_key("?") == (KEY_NAMES["/"], True)
    assert ascii_char_to_key(" ") == (KEY_NAMES["space"], False)
    assert ascii_char_to_key("é") is None
    srv, inp = _make_server("type")
    clip_calls: list[str] = []
    try:
        srv.clear_events()
        with (
            patch("skydive_agent.actions.wayland_input._active_window_xwayland", return_value=False),
            patch("skydive_agent.actions.wayland_input.shutil.which", return_value=None),
            patch.object(inp, "_type_via_clipboard", side_effect=clip_calls.append),
        ):
            inp.type_text("Hi!")
            assert clip_calls == []
            evs = srv.snapshot_events()
            assert ("mods", MOD_BITS["shift"]) in evs and ("mods", 0) in evs
            assert ("key", KEY_NAMES["h"], 1) in evs and ("key", KEY_NAMES["i"], 1) in evs and ("key", KEY_NAMES["1"], 1) in evs
            inp.type_text("café"); inp.type_text("line1\nline2"); inp.type_text("x" * 161)
            assert clip_calls == ["café", "line1\nline2", "x" * 161]
    finally: inp.close(); srv.close()


def test_catmull_rom_stroke_and_pointer_servo() -> None:
    assert CatmullRomStroke.sample([]) == [] and CatmullRomStroke.sample([(10, 20)]) == [(10, 20)]
    path = CatmullRomStroke.sample([(0, 0), (100, 50), (200, 0), (300, 50)], samples_per_seg=8)
    assert path[0] == (0, 0) and path[-1] == (300, 50) and len(path) > 10
    srv, inp = _make_server("servo")
    try:
        srv.clear_events()
        drawn = CatmullRomStroke.stroke(inp, [(10, 10), (90, 40), (180, 10)], hold=True, speed_px_s=50000.0, settle_s=0.0)
        evs = srv.snapshot_events()
        assert len(drawn) > 5 and evs[0] == ("motion", 10, 10)
        assert ("button", 0x110, 1) in evs and ("button", 0x110, 0) in evs
        srv.clear_events()
        servo = PointerServo(inp, rate_hz=120.0, smoothing=0.5)
        servo.start_follow(button="left", initial_xy=(100, 100))
        servo.update_target(300, 220); time.sleep(0.08)
        assert servo.stop_follow() == (300, 220)
        sevs = srv.snapshot_events()
        assert any(e[0] == "button" and e[2] == 1 for e in sevs) and any(e[0] == "button" and e[2] == 0 for e in sevs)
        assert len([e for e in sevs if e[0] == "motion"]) >= 3
    finally: inp.close(); srv.close()


def test_takeover_guard_snapshot_diff_and_executor_wiring() -> None:
    before = Image.new("RGB", (200, 100), (0, 0, 0))
    after = before.copy()
    ImageDraw.Draw(after).rectangle([40, 20, 119, 79], fill=(255, 255, 255))
    bbox, frac, mad = compute_frame_diff_bbox(before, after)
    assert bbox == (40, 20, 120, 80) and abs(frac - 0.24) < 1e-4 and mad > 50.0
    buf_b, buf_a = io.BytesIO(), io.BytesIO()
    before.save(buf_b, format="JPEG", quality=95); after.save(buf_a, format="JPEG", quality=95)
    frames = [ScreenFrame(jpeg_bytes=buf_b.getvalue(), width=200, height=100), ScreenFrame(jpeg_bytes=buf_a.getvalue(), width=200, height=100)]
    snaps: list[TakeoverSnapshot] = []
    pos = [50, 50]
    guard = TakeoverGuard(
        on_takeover=lambda e, a: None, cursor_fn=lambda: (pos[0], pos[1]),
        capture_fn=lambda: frames.pop(0) if frames else None, on_takeover_snapshot=snaps.append,
        threshold_px=20.0, poll_hz=120.0, grace_ms=0.0,
    )
    guard.start()
    try:
        pos[0], pos[1], t0 = 200, 200, time.perf_counter()
        while not snaps and (time.perf_counter() - t0) < 0.3: time.sleep(0.002)
        assert snaps and snaps[0].diff_bbox is not None and snaps[0].diff_fraction > 0.1 and guard.last_snapshot is snaps[0]
    finally: guard.stop()

    class _StubInput:
        def __init__(self) -> None: self.calls: list[tuple] = []; self.last_xy = (0, 0)
        def set_move_callback(self, cb): pass
        def move_abs(self, x, y, smooth=True): self.calls.append(("move", x, y, smooth)); self.last_xy = (x, y)
        def click(self, x, y, **kw): self.calls.append(("click", x, y, kw))
        def mouse_down(self, x, y, **kw): self.calls.append(("mouse_down", x, y, kw))
        def mouse_up(self, x, y, **kw): self.calls.append(("mouse_up", x, y, kw))
        def move_stream(self, pts, **kw): self.calls.append(("move_stream", len(pts), kw))
        def key_down(self, k): self.calls.append(("key_down", k))
        def key_up(self, k): self.calls.append(("key_up", k))
        def release_all(self): self.calls.append(("release_all",))
        def close(self): pass

    stub = _StubInput()
    ex = HyprlandExecutor(coord_space="normalized", safety_mode="auto", burst_mode=True, input_backend=stub)
    fr = ScreenFrame(jpeg_bytes=b"", width=960, height=402, display_bounds=(0, 0, 1000, 1000))
    ex._exec_sync("click", {"x": 100, "y": 200}, fr)
    ex._exec_sync("mouse_down", {"x": 100, "y": 200, "button": "left"}, fr)
    ex._exec_sync("mouse_up", {"x": 150, "y": 250, "button": "left"}, fr)
    ex._exec_sync("stroke", {"points": [[0, 0], [100, 100], [200, 0]], "speed_px_s": 50000.0}, fr)
    ex._exec_sync("key_down", {"key": "ctrl"}, fr); ex._exec_sync("key_up", {"key": "ctrl"}, fr)
    names = [c[0] for c in stub.calls]
    assert names[:2] == ["click", "mouse_down"] and stub.calls[0][3]["smooth"] is False
    assert "move_stream" in names and "mouse_up" in names and "key_down" in names and "key_up" in names
    ex.close()
