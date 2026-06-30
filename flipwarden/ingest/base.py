"""IngestSource ABC — single-TIFF push-pull unified interface.

The whole ingest layer is structured around "no batch queues, no buffered
files": as soon as a TIFF hits the watcher (or the eSCL mock receives a
ScanJob), the caller is notified via ``on_tiff(path)`` so the quality +
ledger pipeline can start running on it inside one CPU budget.

Each implementation owns its own thread / process lifecycle; the public
methods are::

    src = SomeSource(...)
    src.set_callback(on_tiff)
    src.start()       # blocking until pause()
    src.pause()       # idempotent
    src.stop()        # idempotent, must not raise

Design notes
------------
- ``start`` is intentionally blocking in implementations that use a
  dedicated observer thread (StaticDirSource) and non-blocking for those
  that spawn their own thread (EsclMockSource).  Callers that want to
  run inside another event loop should ``Thread(target=src.start).start()``.
- The callback is invoked **synchronously** from the source's worker
  thread.  Downstream is responsible for handing the path off to a
  thread pool if it needs to parallelize.
- ``IngestEvent`` carries a tiny envelope (path + size + mtime) so the
  caller can decide whether to skip without a stat() roundtrip.
"""

from __future__ import annotations

import abc
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


@dataclass(frozen=True)
class IngestEvent:
    """Lightweight event envelope passed to the on_tiff callback."""

    path: Path
    """Absolute path to the TIFF that landed on the watch surface."""

    size_bytes: int
    """File size at the moment of detection. Useful as a 'still being
    copied' hint: if the size matches a previous poll, you can compare."""

    mtime_ns: int
    """Filesystem mtime in nanoseconds (from stat().st_mtime_ns)."""

    source: str
    """Logical source identifier (``'static_dir'``, ``'escl_mock'``)."""

    def age_ms(self, now_ns: Optional[int] = None) -> int:
        """Convenience: ms elapsed since the file's mtime at ``now_ns``."""
        import time

        ref = now_ns if now_ns is not None else time.time_ns()
        return max(0, (ref - self.mtime_ns) // 1_000_000)


# Callback type — anything ``Callable[[IngestEvent], None]``.
Callback = Callable[[IngestEvent], None]


class IngestSource(abc.ABC):
    """Single-file, push-style ingest source. ABC only.

    Subclasses define how detection happens; the lifecycle + callback
    surface is shared so the API / service can flip sources without
    touching the main pipeline.
    """

    name: str = "abstract"

    def __init__(self) -> None:
        self._callback: Optional[Callback] = None
        self._lock = threading.RLock()
        self._state = "new"  # new | running | paused | stopped

    # ---- public API -----------------------------------------------------

    def set_callback(self, cb: Callback) -> None:
        """Install or replace the callback.  Calling twice replaces."""
        with self._lock:
            self._callback = cb

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @abc.abstractmethod
    def start(self) -> None:
        """Bring the source online. Implementations may block."""

    @abc.abstractmethod
    def pause(self) -> None:
        """Stop emitting events but keep workers alive. Idempotent."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Tear everything down. Idempotent. Must not raise on already-stopped."""

    # ---- internal helpers ----------------------------------------------

    def _emit(self, event: IngestEvent) -> None:
        cb = self._callback
        if cb is None:
            return
        try:
            cb(event)
        except Exception:  # pragma: no cover — defensive
            # We do NOT swallow silently in production but for the
            # QualityEngine boundary this is the safest default:
            # the pipeline must continue for the next TIFF.
            import logging

            logging.getLogger("flipwarden.ingest").exception(
                "callback %r raised on %s", cb, event.path
            )

    def _transition(self, target: str) -> bool:
        """Atomic state transition. Returns True if the transition happened."""
        legal = {
            "new": {"running", "stopped"},
            "running": {"paused", "stopped"},
            "paused": {"running", "stopped"},
            "stopped": set(),
        }
        with self._lock:
            if target not in legal[self._state]:
                return False
            self._state = target
            return True

    def __enter__(self) -> "IngestSource":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
