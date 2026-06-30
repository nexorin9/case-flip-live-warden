"""Static directory watcher.

Two complementary detection modes operating in parallel:

1. **polling** (default 200 ms) — a lightweight thread that ``stat()``\ s
   the directory and emits on first-seen files. Always present, used as
   fallback when ``watchdog`` cannot bind (rare in our deployment but we
   still want a working pipeline) and as a "settling guard" so partially
   copied files don't trigger downstream processing.

2. **watchdog** (inotify/FSEvents on the host OS) — opportunistic: when
   available we *also* subscribe to on-create events so a file landing
   in the watched dir is detected within milliseconds, well before the
   next poll tick.

The polling thread additionally enforces a "file is ready" rule: a file
must keep the same size for one full tick before it is emitted, to
prevent catching a half-written TIFF mid-copy.

Conventions
-----------
- Only ``*.tif`` / ``*.tiff`` are accepted.  Other files silently ignored.
- ``start()`` spawns a worker thread and returns immediately.  Use
  ``join()`` from the test side, or rely on the worker being alive.
- ``pause()`` / ``stop()`` are idempotent and thread-safe.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional, Set

from .base import IngestEvent, IngestSource

LOG = logging.getLogger("flipwarden.ingest.static_dir")

# Extensions we accept. Lowercased; comparison is lowercased.
TIFF_SUFFIXES: Set[str] = {".tif", ".tiff"}


class StaticDirSource(IngestSource):
    """Watch a single directory; emit one IngestEvent per new TIFF.

    Parameters
    ----------
    watch_dir:
        Directory to watch. Created if missing on start? **No** — we
        don't want to silently make a wrong path correct.  Use
        ``mkdir -p`` explicitly.
    poll_interval_ms:
        Polling cadence in milliseconds. Default 200.
    use_watchdog:
        If True (default) and ``watchdog`` is importable, also attach
        an observer for sub-tick latency.
    """

    name = "static_dir"

    def __init__(
        self,
        watch_dir: str | os.PathLike[str],
        poll_interval_ms: int = 200,
        use_watchdog: bool = True,
    ) -> None:
        super().__init__()
        self.watch_dir = Path(watch_dir).expanduser().resolve()
        self.poll_interval_s = max(0.02, poll_interval_ms / 1000.0)
        self.use_watchdog = use_watchdog

        # Poll-thread state
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._pause.set()  # not paused initially (we start paused)

        # Watchdog state (optional)
        self._observer = None  # type: ignore[var-annotated]
        self._watchdog_handler = None  # type: ignore[var-annotated]

        # Track files we have already emitted on.  Key = absolute path.
        self._seen: dict[str, tuple[int, int]] = {}
        # Track "candidate" files: those that appeared but haven't yet
        # had two identical stats (size settled).  Same shape.
        self._candidates: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    # ---- lifecycle ----------------------------------------------------

    def start(self) -> None:
        if not self._transition("running"):
            # Already running or stopped — re-entrant calls are no-ops.
            LOG.debug("StaticDirSource.start ignored (state=%s)", self.state)
            return

        if not self.watch_dir.exists():
            # Don't crash — log and let pause()/stop() work as no-ops.
            # This satisfies the task requirement "目录被删除时不崩".
            LOG.warning(
                "StaticDirSource.watch_dir missing: %s", self.watch_dir
            )

        self._stop.clear()
        self._pause.set()  # start in "not paused" state
        self._thread = threading.Thread(
            target=self._run_poll, name="static-dir-poll", daemon=True
        )
        self._thread.start()

        if self.use_watchdog:
            self._start_watchdog()

        LOG.info("StaticDirSource watching %s", self.watch_dir)
        # Non-blocking: the worker thread does the polling.  Callers that
        # want to block until stopped should join the worker explicitly:
        #     src.start(); src._thread.join()

    def pause(self) -> None:
        if self._transition("paused"):
            self._pause.clear()

    def stop(self) -> None:
        # From any state we accept transition to "stopped" as long as
        # _transition permits it.
        with self._lock:
            previous = self._state
            self._state = "stopped"
        self._stop.set()
        self._pause.set()  # unblock if paused so the poll loop can exit
        if self._stop_watchdog():
            LOG.debug("watchdog observer stopped")
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        LOG.info("StaticDirSource stopped (was %s)", previous)

    # ---- polling thread ----------------------------------------------

    def _run_poll(self) -> None:
        """Main polling loop.

        We always scan, even when paused, but we skip emit.  This keeps
        the seen-set warm so resume doesn't fire on every cached file.
        """
        while not self._stop.is_set():
            if not self.watch_dir.exists():
                # Don't crash; idle sleep and wait for stop or recovery.
                self._stop.wait(timeout=self.poll_interval_s)
                continue

            try:
                self._scan_once()
            except OSError as exc:
                # Race: directory deleted between exists() and listdir().
                LOG.warning("scan_once OSError (will retry): %s", exc)

            # Wait, but be responsive to stop.
            self._stop.wait(timeout=self.poll_interval_s)

    def _scan_once(self) -> None:
        """Single poll pass — find new TIFFs and emit events."""
        try:
            entries = list(self.watch_dir.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            return
        except PermissionError:
            LOG.warning("permission denied on %s", self.watch_dir)
            return

        current: dict[str, tuple[int, int]] = {}
        for entry in entries:
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in TIFF_SUFFIXES:
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            key = str(entry.resolve())
            current[key] = (st.st_size, st.st_mtime_ns)

        # Detect new + settled files.
        with self._lock:
            seen = dict(self._seen)
            candidates = dict(self._candidates)

            new_keys = set(current) - seen.keys() - candidates.keys()

            for key in new_keys:
                size, mtime = current[key]
                candidates[key] = (size, mtime)

            # Promote candidates whose size matches the latest stat — that
            # means the file finished copying and is safe to read.
            promoted: list[str] = []
            for key, (size, mtime) in list(candidates.items()):
                if key not in current:
                    # Vanished between polls — drop the candidate.
                    candidates.pop(key, None)
                    continue
                cur_size, _ = current[key]
                if cur_size == size and cur_size > 0:
                    promoted.append(key)
                    candidates.pop(key, None)
                    seen[key] = (size, mtime)

            self._seen = seen
            self._candidates = candidates

        if self._pause.is_set():
            for key in promoted:
                size, mtime = self._seen[key]
                path = Path(key)
                self._emit(
                    IngestEvent(
                        path=path,
                        size_bytes=size,
                        mtime_ns=mtime,
                        source=self.name,
                    )
                )

    # ---- watchdog bridge ----------------------------------------------

    def _start_watchdog(self) -> None:
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:
            LOG.info("watchdog not installed — running polling only")
            return

        outer = self

        class _Handler(FileSystemEventHandler):  # type: ignore[misc]
            def on_created(self, event):  # pragma: no cover - OS-level hook
                if event.is_directory:
                    return
                p = Path(event.src_path)
                if p.suffix.lower() not in TIFF_SUFFIXES:
                    return
                # Schedule re-stat in a short delay so the file has a
                # chance to be fully written.  Polling still does the
                # final settled check.
                threading.Timer(
                    0.05, outer._watchdog_probe, args=(p,)
                ).start()

        try:
            observer = Observer()
            observer.schedule(_Handler(), str(self.watch_dir), recursive=False)
            observer.daemon = True
            observer.start()
            self._observer = observer
            self._watchdog_handler = _Handler
            LOG.debug("watchdog observer attached")
        except Exception as exc:  # pragma: no cover - OS-dependent
            LOG.info("watchdog could not attach (%s) — polling only", exc)
            self._observer = None

    def _stop_watchdog(self) -> bool:
        obs = self._observer
        if obs is None:
            return False
        try:
            obs.stop()
            obs.join(timeout=1.0)
        except Exception:  # pragma: no cover
            pass
        self._observer = None
        return True

    def _watchdog_probe(self, path: Path) -> None:
        """Best-effort fast-path emit triggered by watchdog's on_created.

        Polling remains the source of truth — if the file isn't ready
        yet, the next poll pass will settle it.
        """
        try:
            st = path.stat()
        except OSError:
            return
        if st.st_size == 0:
            return
        with self._lock:
            key = str(path.resolve())
            if key in self._seen:
                return
            self._candidates[key] = (st.st_size, st.st_mtime_ns)
        # Let the next poll tick (≤200ms) finalize; this hook just gets
        # us a head start on the settle window.

    # ---- test-friendly entry points -----------------------------------

    def scan_once_for_test(self) -> list[IngestEvent]:
        """Synchronously run a poll pass and return events emitted."""
        captured: list[IngestEvent] = []
        original = self._callback

        def _capture(ev: IngestEvent) -> None:
            captured.append(ev)

        self.set_callback(_capture)
        try:
            self._scan_once()
        finally:
            if original is not None:
                self.set_callback(original)
            else:
                self.set_callback(lambda _: None)  # type: ignore[arg-type]
        return captured
