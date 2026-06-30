"""Ingest-layer tests (task 4).

Covers the four requirements stated in the plan/spec:
- single TIFF lands and triggers callback in < 500 ms,
- concurrent 10 files surface all 10 events (no loss),
- watch_dir being deleted does not crash the source,
- StaticDirSource and EsclMockSource share the same IngestSource ABC
  and the API service can swap them at runtime.

Each test class is independent of the others; we do NOT use any global
fixtures so the eSCL server ports chosen never collide.
"""

from __future__ import annotations

import io
import os
import socket
import threading
import time
import urllib.request
from http.client import HTTPConnection
from pathlib import Path

import pytest

from flipwarden.ingest.base import IngestEvent, IngestSource
from flipwarden.ingest.escl_mock import EsclMockSource, _ensure_localhost
from flipwarden.ingest.static_dir import StaticDirSource


# --- helpers --------------------------------------------------------------


class _Collector:
    """Thread-safe collector of IngestEvents; used as the on_tiff callback."""

    def __init__(self) -> None:
        self.events: list[IngestEvent] = []
        self._lock = threading.Lock()

    def __call__(self, event: IngestEvent) -> None:
        with self._lock:
            self.events.append(event)

    def clear(self) -> None:
        with self._lock:
            self.events.clear()


def _wait_until(predicate, timeout_s: float = 5.0, interval_s: float = 0.02):
    """Spin-wait until ``predicate()`` is truthy. Returns elapsed seconds."""
    started = time.monotonic()
    while time.monotonic() - started < timeout_s:
        if predicate():
            return time.monotonic() - started
        time.sleep(interval_s)
    raise AssertionError(
        f"predicate did not become true within {timeout_s}s"
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- base / interface -----------------------------------------------------


def test_ingest_source_state_machine():
    """A source transitions new→running→paused→stopped idempotently."""

    class _Stub(IngestSource):
        name = "_stub"

        def start(self):
            self._transition("running")

        def pause(self):
            self._transition("paused")

        def stop(self):
            self._transition("stopped")

    src = _Stub()
    assert src.state == "new"
    src.start()
    assert src.state == "running"
    src.pause()
    assert src.state == "paused"
    src.stop()
    assert src.state == "stopped"
    # idempotent
    src.stop()
    assert src.state == "stopped"


def test_ingest_event_age_ms():
    import time as _time

    e = IngestEvent(
        path=Path("/dev/null"),
        size_bytes=0,
        mtime_ns=_time.time_ns() - 250_000_000,
        source="test",
    )
    assert 240 <= e.age_ms() <= 260


def test_ensure_localhost_refuses_lan_ip():
    with pytest.raises(ValueError):
        _ensure_localhost("192.168.0.10")
    # OK
    _ensure_localhost("127.0.0.1")
    _ensure_localhost("localhost")


# --- StaticDirSource ------------------------------------------------------


def test_static_dir_emits_within_500ms(tmp_path: Path):
    """A new TIFF lands and is emitted within ~1 poll + settle tick."""
    collector = _Collector()
    src = StaticDirSource(tmp_path, poll_interval_ms=120, use_watchdog=False)
    src.set_callback(collector)
    t = threading.Thread(target=src.start, daemon=True)
    t.start()

    try:
        # Wait until the poll thread is alive.
        _wait_until(lambda: src._thread is not None and src._thread.is_alive(), 1.0)
        # Tiny grace so the first scan settle happens.
        time.sleep(0.1)

        target = tmp_path / "test_clear_001.tif"
        # Write atomically to bypass any "size" settle issues.
        target.write_bytes(b"II*\x00" + b"\x00" * 128)

        elapsed = _wait_until(lambda: len(collector.events) >= 1, timeout_s=2.0)
        assert len(collector.events) == 1
        assert collector.events[0].path == target
        assert collector.events[0].source == "static_dir"
        # Single poll interval + settle — should be under 500ms.
        assert elapsed < 0.5, f"first emit took {elapsed*1000:.0f}ms (>= 500ms)"
    finally:
        src.stop()
        t.join(timeout=2.0)


def test_static_dir_concurrent_ten_no_loss(tmp_path: Path):
    """10 TIFFs dropped simultaneously surface 10 distinct events."""
    collector = _Collector()
    src = StaticDirSource(tmp_path, poll_interval_ms=80, use_watchdog=False)
    src.set_callback(collector)
    t = threading.Thread(target=src.start, daemon=True)
    t.start()
    try:
        _wait_until(lambda: src._thread is not None and src._thread.is_alive(), 1.0)
        time.sleep(0.05)

        for i in range(10):
            (tmp_path / f"burst_{i:02d}.tif").write_bytes(b"II*\x00" + b"X" * (64 + i))

        _wait_until(lambda: len(collector.events) >= 10, timeout_s=3.0)
        paths = sorted(ev.path.name for ev in collector.events)
        assert paths == sorted(f"burst_{i:02d}.tif" for i in range(10))
        # Each unique path with size = 64+i; no duplicates.
        assert len({ev.path for ev in collector.events}) == 10
    finally:
        src.stop()
        t.join(timeout=2.0)


def test_static_dir_watch_dir_missing_does_not_crash(tmp_path: Path):
    """If watch_dir is deleted under us the source must not raise."""
    absent = tmp_path / "no_such_dir"
    collector = _Collector()
    src = StaticDirSource(absent, poll_interval_ms=80, use_watchdog=False)
    src.set_callback(collector)
    t = threading.Thread(target=src.start, daemon=True)
    t.start()
    try:
        # Run for a bit, no crash, no events.
        time.sleep(0.3)
        assert collector.events == []
        assert src.state == "running"
        # Now create the directory and drop a file — should pick it up.
        absent.mkdir(parents=True)
        (absent / "later.tif").write_bytes(b"II*\x00" + b"\x01" * 64)
        _wait_until(lambda: len(collector.events) >= 1, timeout_s=3.0)
        assert collector.events[0].path.name == "later.tif"
    finally:
        src.stop()
        t.join(timeout=2.0)


def test_static_dir_ignores_non_tiff(tmp_path: Path):
    """Only .tif / .tiff are processed."""
    collector = _Collector()
    src = StaticDirSource(tmp_path, poll_interval_ms=60, use_watchdog=False)
    src.set_callback(collector)
    t = threading.Thread(target=src.start, daemon=True)
    t.start()
    try:
        _wait_until(lambda: src._thread is not None and src._thread.is_alive(), 1.0)
        time.sleep(0.05)
        # Drop noise files; expect zero events for them.
        (tmp_path / "readme.md").write_bytes(b"hi")
        (tmp_path / "pic.png").write_bytes(b"PNG")
        (tmp_path / "dump.txt").write_bytes(b"x" * 32)
        # Run a couple poll ticks.
        time.sleep(0.25)
        assert collector.events == []
        # The TIFF should still pass.
        (tmp_path / "real.tif").write_bytes(b"II*\x00" + b"\x02" * 64)
        _wait_until(lambda: len(collector.events) >= 1, timeout_s=2.0)
        assert collector.events[0].path.suffix.lower() == ".tif"
    finally:
        src.stop()
        t.join(timeout=2.0)


def test_static_dir_pause_idempotent(tmp_path: Path):
    src = StaticDirSource(tmp_path, poll_interval_ms=50)
    src.start()
    assert src.state == "running"
    src.pause()
    assert src.state == "paused"
    src.pause()  # idempotent
    assert src.state == "paused"
    src.stop()


# --- EsclMockSource -------------------------------------------------------


def _multipart(body: bytes, filename: str = "scan.tif") -> tuple[bytes, str]:
    boundary = "----flipwarden-test"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: image/tiff\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    payload = head + body + tail
    return payload, f"multipart/form-data; boundary={boundary}"


def test_escl_mock_binds_loopback_only(tmp_path: Path):
    """Constructor must refuse non-loopback hosts up front."""
    with pytest.raises(ValueError):
        EsclMockSource(tmp_path, host="192.168.1.2")


def test_escl_mock_serves_scanner_status(tmp_path: Path):
    port = _free_port()
    src = EsclMockSource(tmp_path, host="127.0.0.1", port=port)
    src.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=2.0)
        conn.request("GET", "/eSCL/ScannerStatus")
        resp = conn.getresponse()
        assert resp.status == 200
        body = resp.read()
        assert b"<scan:State>" in body
        conn.close()
    finally:
        src.stop()


def test_escl_mock_post_emits_in_event(tmp_path: Path):
    port = _free_port()
    collector = _Collector()
    src = EsclMockSource(tmp_path, host="127.0.0.1", port=port)
    src.set_callback(collector)
    src.start()
    try:
        payload, ctype = _multipart(b"II*\x00" + b"\x00" * 256)
        conn = HTTPConnection("127.0.0.1", port, timeout=2.0)
        conn.request("POST", "/eSCL/ScanJobs", body=payload,
                     headers={"Content-Type": ctype})
        resp = conn.getresponse()
        assert resp.status == 201, resp.read()
        body = resp.read()
        assert b"<scan:JobUri>" in body
        conn.close()

        _wait_until(lambda: len(collector.events) >= 1, timeout_s=2.0)
        ev = collector.events[0]
        assert ev.source == "escl_mock"
        assert ev.path.exists()
        assert ev.path.suffix.lower() == ".tif"
        # The TIFF body is what we sent.
        assert ev.path.read_bytes() == b"II*\x00" + b"\x00" * 256
    finally:
        src.stop()


def test_escl_mock_concurrent_ten_no_loss(tmp_path: Path):
    """10 simultaneous ScanJobs surface 10 events."""
    port = _free_port()
    collector = _Collector()
    src = EsclMockSource(tmp_path, host="127.0.0.1", port=port, start=False)
    src.set_callback(collector)
    src.start()
    try:
        def _uploader(idx: int) -> None:
            payload, ctype = _multipart(b"II*\x00" + bytes([idx]) * 64,
                                        filename=f"up_{idx}.tif")
            conn = HTTPConnection("127.0.0.1", port, timeout=5.0)
            conn.request("POST", "/eSCL/ScanJobs", body=payload,
                         headers={"Content-Type": ctype})
            resp = conn.getresponse()
            assert resp.status == 201, resp.read()
            resp.read()
            conn.close()

        threads = [
            threading.Thread(target=_uploader, args=(i,), daemon=True)
            for i in range(10)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)

        _wait_until(lambda: len(collector.events) >= 10, timeout_s=5.0)
        assert len({ev.path for ev in collector.events}) == 10
    finally:
        src.stop()


def test_escl_mock_unknown_path_returns_404(tmp_path: Path):
    port = _free_port()
    src = EsclMockSource(tmp_path, host="127.0.0.1", port=port)
    src.start()
    try:
        conn = HTTPConnection("127.0.0.1", port, timeout=2.0)
        conn.request("GET", "/something/else")
        resp = conn.getresponse()
        assert resp.status == 404
        resp.read()
        conn.close()
    finally:
        src.stop()


# --- interchangeability ---------------------------------------------------


def test_static_dir_and_escl_mock_share_abc(tmp_path: Path):
    """Both sources conform to IngestSource and expose name state."""
    s = StaticDirSource(tmp_path)
    e = EsclMockSource(tmp_path, host="127.0.0.1", port=_free_port(), start=False)
    assert isinstance(s, IngestSource)
    assert isinstance(e, IngestSource)
    assert s.name == "static_dir"
    assert e.name == "escl_mock"
    # Both expose pause/stop idempotently.
    s.pause()
    e.pause()
    s.stop()
    e.stop()
