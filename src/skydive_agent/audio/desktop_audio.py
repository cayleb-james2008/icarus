"""Desktop (loopback) audio capture via `parec` on PipeWire/PulseAudio `.monitor` sources.

NOTE (Wave 0 bug #3): `pw-record --target <sink>.monitor` silently falls back to the host
microphone in PipeWire. Always use `parec -d <sink>.monitor --raw --format=s16le ...`.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
from typing import Callable

from .av_clock import now_mono


def normalize_monitor_source(sink_or_monitor: str) -> str:
    """Ensure a sink name resolves to its `.monitor` source name."""
    name = (sink_or_monitor or "").strip()
    if not name:
        return ""
    if name.endswith(".monitor"):
        return name
    return f"{name}.monitor"


def detect_default_sink_monitor(*, timeout_s: float = 2.0) -> str:
    """Auto-detect the active PipeWire/PulseAudio default sink's `.monitor` source."""
    pactl = shutil.which("pactl")
    if not pactl:
        raise RuntimeError("pactl not found; cannot auto-detect default sink monitor")
    try:
        out = subprocess.check_output(
            [pactl, "get-default-sink"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
        ).strip()
        if out:
            return normalize_monitor_source(out)
    except Exception:
        pass
    try:
        info = subprocess.check_output(
            [pactl, "info"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
        )
        for line in info.splitlines():
            if line.lower().startswith("default sink:"):
                sink = line.split(":", 1)[1].strip()
                if sink:
                    return normalize_monitor_source(sink)
    except Exception as exc:
        raise RuntimeError(f"Failed to query default sink via pactl: {exc}") from exc
    raise RuntimeError("No default audio sink reported by pactl")


def list_monitor_sources(*, timeout_s: float = 2.0) -> list[str]:
    """Return available `.monitor` source names reported by `pactl list short sources`."""
    pactl = shutil.which("pactl")
    if not pactl:
        return []
    try:
        out = subprocess.check_output(
            [pactl, "list", "short", "sources"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
        )
    except Exception:
        return []
    monitors: list[str] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].endswith(".monitor"):
            monitors.append(parts[1])
    return monitors


def build_parec_command(
    source: str,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    latency_msec: int = 40,
) -> list[str]:
    """Build the `parec` command for raw s16le capture from a `.monitor` source."""
    monitor = normalize_monitor_source(source)
    if not monitor:
        raise ValueError("Monitor source name must be non-empty")
    return [
        "parec",
        "-d", monitor,
        "--raw",
        "--format=s16le",
        f"--rate={int(sample_rate)}",
        f"--channels={int(channels)}",
        f"--latency-msec={max(10, int(latency_msec))}",
    ]


class DesktopAudioReader:
    """Streams raw s16le PCM frames from a PipeWire sink `.monitor` via `parec`.

    Each chunk invokes `on_chunk(pcm_bytes, t_mono)` with a monotonic timestamp
    from the shared `av_clock`.
    """

    def __init__(
        self,
        *,
        on_chunk: Callable[[bytes, float], None],
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        sink: str = "",
        latency_msec: int = 40,
    ) -> None:
        self._on_chunk = on_chunk
        self.sample_rate = int(sample_rate)
        self.chunk_ms = int(chunk_ms)
        self.chunk_bytes = max(2, int(self.sample_rate * 2 * self.chunk_ms / 1000.0))
        if self.chunk_bytes % 2 != 0:
            self.chunk_bytes += 1
        self.sink = sink
        self.latency_msec = int(latency_msec)
        self.resolved_source: str = ""
        self.frames_emitted: int = 0
        self.last_chunk_mono: float = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _resolve_source(self) -> str:
        if self.sink:
            return normalize_monitor_source(self.sink)
        return detect_default_sink_monitor()

    def build_command(self, source: str | None = None) -> list[str]:
        target = normalize_monitor_source(source) if source else self._resolve_source()
        return build_parec_command(
            target,
            sample_rate=self.sample_rate,
            channels=1,
            latency_msec=self.latency_msec,
        )

    def start(self) -> str:
        """Start `parec` capture. Returns the resolved `.monitor` source name."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self.resolved_source
            if not shutil.which("parec"):
                raise RuntimeError("parec not found (required for PipeWire monitor capture)")
            source = self._resolve_source()
            cmd = build_parec_command(
                source,
                sample_rate=self.sample_rate,
                channels=1,
                latency_msec=self.latency_msec,
            )
            self._stop_evt.clear()
            self.resolved_source = source
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._thread = threading.Thread(
                target=self._loop,
                args=(self._proc,),
                name="skydive-desktop-audio",
                daemon=True,
            )
            self._thread.start()
            return source

    def _loop(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.stdout is None:
            return
        buf = bytearray()
        try:
            while not self._stop_evt.is_set():
                data = proc.stdout.read(self.chunk_bytes)
                if not data:
                    break
                buf.extend(data)
                while len(buf) >= self.chunk_bytes and not self._stop_evt.is_set():
                    frame = bytes(buf[: self.chunk_bytes])
                    del buf[: self.chunk_bytes]
                    t_mono = now_mono()
                    self.last_chunk_mono = t_mono
                    self.frames_emitted += 1
                    try:
                        self._on_chunk(frame, t_mono)
                    except Exception:
                        pass
        finally:
            if not self._stop_evt.is_set():
                self.stop()

    def stop(self) -> None:
        """Terminate `parec` cleanly with SIGTERM, escalating to SIGKILL if needed."""
        self._stop_evt.set()
        with self._lock:
            proc, self._proc = self._proc, None
            thread, self._thread = self._thread, None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
            except OSError:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.3)

    def __enter__(self) -> DesktopAudioReader:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
