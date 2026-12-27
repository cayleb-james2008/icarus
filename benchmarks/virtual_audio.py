"""Silent PipeWire/PulseAudio virtual null-sink manager for black-box audio capture."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import threading
import time
from typing import Iterator

VIRTUAL_SINK_NAME = "icarus_bench_sink"
VIRTUAL_MONITOR = f"{VIRTUAL_SINK_NAME}.monitor"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_CHUNK_BYTES = 1920  # 40 ms of 24 kHz mono s16le (2 bytes/sample)


def _run_pactl(args: list[str], *, timeout: float = 5.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["pactl", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def list_sink_module_ids(sink_name: str = VIRTUAL_SINK_NAME) -> list[int]:
    """Return module IDs matching module-null-sink for the given sink_name."""
    if not shutil.which("pactl"):
        return []
    res = _run_pactl(["list", "short", "modules"])
    ids: list[int] = []
    needle = f"sink_name={sink_name}"
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[1] == "module-null-sink" and needle in parts[2]:
            try:
                ids.append(int(parts[0]))
            except ValueError:
                continue
    return ids


def source_exists(source_name: str = VIRTUAL_MONITOR) -> bool:
    """Return True if the PipeWire/PulseAudio source appears in `pactl list short sources`."""
    if not shutil.which("pactl"):
        return False
    res = _run_pactl(["list", "short", "sources"])
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1] == source_name:
            return True
    return False


def cleanup_stale_sinks(sink_name: str = VIRTUAL_SINK_NAME) -> int:
    """Unload any leftover module-null-sink instances for sink_name."""
    removed = 0
    for mod_id in list_sink_module_ids(sink_name):
        try:
            _run_pactl(["unload-module", str(mod_id)])
            removed += 1
        except (subprocess.SubprocessError, OSError):
            continue
    return removed


class VirtualAudioSink:
    """Context manager creating a silent null-sink and streaming its monitor as 24 kHz s16le PCM."""

    def __init__(self, sink_name: str = VIRTUAL_SINK_NAME, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sink_name = sink_name
        self.monitor_source = f"{sink_name}.monitor"
        self.sample_rate = int(sample_rate)
        self.module_id: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._closed = False

    def open(self) -> "VirtualAudioSink":
        if not shutil.which("pactl"):
            raise RuntimeError("pactl is required to create the silent virtual audio sink")
        self._closed = False
        # Clear any stale sink with the exact same name before creating a fresh one.
        cleanup_stale_sinks(self.sink_name)
        res = _run_pactl([
            "load-module",
            "module-null-sink",
            f"sink_name={self.sink_name}",
            f"sink_properties=device.description={self.sink_name}",
        ])
        self.module_id = int(res.stdout.strip())
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if source_exists(self.monitor_source):
                    return self
                time.sleep(0.05)
            raise RuntimeError(f"Monitor source {self.monitor_source!r} did not appear after load-module")
        except Exception:
            self.close()
            raise

    def start_recorder(self) -> subprocess.Popen[bytes]:
        """Start `parec` (or `pw-record` sink-capture) streaming raw 24 kHz mono s16le PCM from the monitor."""
        self.stop_recorder()
        if shutil.which("parec"):
            cmd = [
                "parec",
                "--raw",
                f"--rate={self.sample_rate}",
                "--channels=1",
                "--format=s16le",
                "--latency-msec=40",
                "-d",
                self.monitor_source,
            ]
        elif shutil.which("pw-record"):
            cmd = [
                "pw-record",
                "--raw",
                "--rate",
                str(self.sample_rate),
                "--channels",
                "1",
                "--format",
                "s16",
                "-P",
                "stream.capture.sink=true",
                "--target",
                self.sink_name,
                "-",
            ]
        else:
            raise RuntimeError("parec or pw-record is required to stream virtual monitor audio")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return self._proc

    def stop_recorder(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        if proc.stdout is not None:
            proc.stdout.close()

    def stream_pcm_24k(
        self,
        stop_event: threading.Event | None = None,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> Iterator[bytes]:
        """Yield raw 24 kHz mono s16le PCM chunks until stop_event is set or EOF."""
        proc = self.start_recorder()
        assert proc.stdout is not None
        try:
            while stop_event is None or not stop_event.is_set():
                chunk = proc.stdout.read(chunk_bytes)
                if not chunk:
                    break
                yield chunk
        finally:
            self.stop_recorder()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_recorder()
        mod_id = self.module_id
        self.module_id = None
        if mod_id is not None and shutil.which("pactl"):
            try:
                _run_pactl(["unload-module", str(mod_id)])
            except (subprocess.SubprocessError, OSError):
                cleanup_stale_sinks(self.sink_name)
        elif shutil.which("pactl"):
            cleanup_stale_sinks(self.sink_name)

    def __enter__(self) -> "VirtualAudioSink":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Icarus benchmark virtual audio sink")
    parser.add_argument("--sink", default=VIRTUAL_SINK_NAME)
    parser.add_argument("--cleanup", action="store_true", help="Remove any stale virtual sinks")
    parser.add_argument("--smoke", action="store_true", help="Create sink, verify monitor, capture 1 chunk, tear down")
    args = parser.parse_args(argv)

    if args.cleanup:
        removed = cleanup_stale_sinks(args.sink)
        print(f"cleaned={removed}")
        return 0

    if args.smoke:
        with VirtualAudioSink(args.sink) as sink:
            ok = source_exists(sink.monitor_source)
            got = 0
            if shutil.which("pw-record"):
                proc = sink.start_recorder()
                try:
                    assert proc.stdout is not None
                    got = len(proc.stdout.read(DEFAULT_CHUNK_BYTES))
                finally:
                    sink.stop_recorder()
            print(f"monitor_exists={ok} pcm_bytes={got}")
        return 0 if ok else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
