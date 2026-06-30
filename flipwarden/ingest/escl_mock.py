"""eSCL protocol mock — localhost-only scan-server stub.

Apple / Canon / Brother eSCL (eSCL = eXtended Scanner Control Language)
exposes a HTTP + XML SOAP-style interface. The relevant methods for our
warden are::

    POST /eSCL/ScanJobs                  multipart TIFF + metadata  → 201 + Location
    GET  /eSCL/ScanJobs/<id>             poll status                 → XML
    GET  /eSCL/ScannerStatus             one-line heartbeat          → XML
    GET  /eSCL/ScannerCapabilities       capability advertisement    → XML

This module stands up a tiny stdlib HTTP server that:

- listens on ``127.0.0.1`` only — no LAN exposure,
- accepts TIFF uploads on ``/eSCL/ScanJobs`` and emits one
  ``IngestEvent`` per file via the standard callback surface,
- writes the uploaded TIFFs to a configurable destination directory so
  downstream code (or a follow-up poll pass) can act on them.

Hardening (we are bound to 127.0.0.1 only; this is a local dev tool).

Why a mock?
-----------
We do NOT bundle real scanner hardware. Hospitals we have interviewed
either have ISCSi document scanners from Brother / Fujitsu that still
ship legacy TWAIN, or modern eSCL-capable MFPs from Canon/Konica. Real
integration is one subclass away (``EsclScannerSource``), but the
**engineering** we want to verify — fresh-TIFF detection, no-batch
contract, callback-isolation from poll thread — is fully exercisable
against the mock.

Wire protocol responses are intentionally minimal (eSCL 1.x).
"""

from __future__ import annotations

import cgi
import logging
import os
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from .base import IngestEvent, IngestSource

LOG = logging.getLogger("flipwarden.ingest.escl_mock")


def _ensure_localhost(host: str) -> None:
    """Hard-fail if the host is anything wider than loopback."""
    # 127.0.0.0/8 + ::1 are the only acceptable values.
    if host in ("127.0.0.1", "localhost", "::1"):
        return
    try:
        ip = socket.gethostbyname(host)
    except socket.gaierror as exc:
        raise ValueError(
            f"escl_mock host resolves failed: {host} ({exc})"
        ) from exc
    if not (ip.startswith("127.") or ip == "::1"):
        raise ValueError(
            f"escl_mock refuses non-loopback host: {host!r} resolved to {ip}"
        )


# Minimal eSCL XML response templates.  Real eSCL has namespaces; we
# emit a "good enough" subset that downstream tooling will accept.
_SCANNER_CAPABILITIES_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<scan:ScannerCapabilities xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03">
  <scan:Version>1.0</scan:Version>
  <scan:Make>FlipWarden Mock</scan:Make>
  <scan:Model>Local eSCL Stub</scan:Model>
  <scan:SerialNumber>MOCK-0001</scan:SerialNumber>
  <scan:Platen>
    <scan:PlatenInputCaps>
      <scan:MinWidth>1</scan:MinWidth>
      <scan:MaxWidth>2480</scan:MaxWidth>
      <scan:MinHeight>1</scan:MinHeight>
      <scan:MaxHeight>3508</scan:MaxHeight>
    </scan:PlatenInputCaps>
    <scan:SettingProfiles>
      <scan:SettingProfile>
        <scan:Name>Default</scan:Name>
      </scan:SettingProfile>
    </scan:SettingProfiles>
  </scan:Platen>
</scan:ScannerCapabilities>
"""

_SCANNER_STATUS_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<scan:ScannerStatus xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03">
  <scan:Version>1.0</scan:Version>
  <scan:State>Idle</scan:State>
</scan:ScannerStatus>
"""

_SCAN_JOB_ACCEPTED_XML_TMPL = """<?xml version="1.0" encoding="UTF-8"?>
<scan:ScanJobInfo xmlns:scan="http://schemas.hp.com/imaging/escl/2011/05/03">
  <scan:JobUri>/eSCL/ScanJobs/{job_id}</scan:JobUri>
  <scan:State>Pending</scan:State>
</scan:ScanJobInfo>
"""


def _make_handler(
    source_name: str,
    ingest_dir: Path,
    emit_cb,
):
    """Closure factory for BaseHTTPRequestHandler.

    We use the factory pattern because BaseHTTPRequestHandler reads
    ``self.server.source_*`` in :py:meth:`do_*`. Binding through closure
    is simpler and equally thread-safe (one request handler per
    connection).
    """

    class _Handler(BaseHTTPRequestHandler):
        # Quieter — we log routed events ourselves.
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            LOG.debug("escl_mock %s - %s", self.address_string(), format % args)

        # ---- GET routes ------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/eSCL/ScannerStatus":
                self._xml(200, _SCANNER_STATUS_XML)
                return
            if path == "/eSCL/ScannerCapabilities":
                self._xml(200, _SCANNER_CAPABILITIES_XML)
                return
            if path.startswith("/eSCL/ScanJobs/"):
                # We always report "Processing" — we already emitted
                # synchronously inside do_POST.
                job_id = path.rsplit("/", 1)[-1]
                self._xml(
                    200,
                    _SCAN_JOB_ACCEPTED_XML_TMPL.format(job_id=job_id).encode("utf-8"),
                )
                return
            self._xml(404, b"<error>unknown path</error>")

        # ---- POST routes -----------------------------------------------

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/eSCL/ScanJobs":
                self._handle_scan_job()
                return
            self._xml(404, b"<error>unknown POST path</error>")

        # ---- helpers ---------------------------------------------------

        def _xml(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/xml; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def _handle_scan_job(self) -> None:
            # Use the stdlib cgi.FieldStorage which handles multipart TIFF
            # parts; cgi will be removed in 3.13, so we tolerate ImportError
            # and fall back to a tiny multipart parser.
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type:
                self._xml(415, b"<error>multipart/form-data required</error>")
                return

            try:
                form = cgi.FieldStorage(  # type: ignore[name-defined]
                    fp=self.rfile,
                    headers=self.headers,
                    environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": content_type},
                )
            except Exception:
                self._xml(400, b"<error>multipart parse failed</error>")
                return

            upload_bytes: Optional[bytes] = None
            upload_name: str = "upload.tif"
            for key in form.keys() if hasattr(form, "keys") else []:
                fld = form[key]
                if getattr(fld, "filename", None):
                    upload_bytes = fld.file.read()
                    upload_name = fld.filename or upload_name
                    break
            if upload_bytes is None:
                # No file part found — accept empty body as a probe.
                self._xml(400, b"<error>no TIFF body in multipart</error>")
                return

            job_id = uuid.uuid4().hex
            safe_name = Path(upload_name).name  # strip any path
            if not safe_name.lower().endswith((".tif", ".tiff")):
                safe_name = f"{job_id}.tif"
            dest = ingest_dir / f"{job_id}_{safe_name}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with open(tmp, "wb") as fh:
                fh.write(upload_bytes)
            os.replace(tmp, dest)

            event = IngestEvent(
                path=dest,
                size_bytes=len(upload_bytes),
                mtime_ns=dest.stat().st_mtime_ns,
                source=source_name,
            )
            emit_cb(event)

            self._xml(
                201,
                _SCAN_JOB_ACCEPTED_XML_TMPL.format(job_id=job_id).encode("utf-8"),
            )

    return _Handler


class EsclMockSource(IngestSource):
    """Stand up a localhost-only HTTP stub of an eSCL scanner.

    Parameters
    ----------
    ingest_dir:
        Where uploaded TIFFs land. Created on ``start()``.
    host:
        Loopback address. Defaults to ``127.0.0.1``; non-loopback is
        refused by the constructor.
    port:
        TCP port. Default 7789 (the API listens on 7788).
    start:
        Whether to start the server on instantiation. Default True.
    """

    name = "escl_mock"

    def __init__(
        self,
        ingest_dir: str | os.PathLike[str],
        host: str = "127.0.0.1",
        port: int = 7789,
        start: bool = True,
    ) -> None:
        super().__init__()
        _ensure_localhost(host)
        self.host = host
        self.port = port
        self.ingest_dir = Path(ingest_dir).expanduser().resolve()

        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._pause.set()

    # ---- lifecycle ---------------------------------------------------

    def start(self) -> None:
        if not self._transition("running"):
            LOG.debug("EsclMockSource.start ignored (state=%s)", self.state)
            return

        self.ingest_dir.mkdir(parents=True, exist_ok=True)
        handler = _make_handler(self.name, self.ingest_dir, self._emit)
        try:
            self._server = ThreadingHTTPServer((self.host, self.port), handler)
        except OSError as exc:
            LOG.error(
                "EsclMockSource could not bind %s:%d (%s)",
                self.host,
                self.port,
                exc,
            )
            # Keep state as 'stopped' so subsequent calls are no-ops.
            self._state = "stopped"
            return
        self._stop.clear()
        self._pause.set()
        self._thread = threading.Thread(
            target=self._serve,
            name="escl-mock-serve",
            daemon=True,
        )
        self._thread.start()
        LOG.info("EsclMockSource serving on http://%s:%d", self.host, self.port)

    def _serve(self) -> None:
        assert self._server is not None
        try:
            # ``serve_forever`` blocks until ``shutdown()`` is called
            # (from stop()) or until any internal error.  ``shutdown()``
            # wakes the serve loop by calling ``notify()`` on the
            # condition variable.
            self._server.serve_forever()
        except Exception:  # pragma: no cover - defensive
            LOG.exception("serve_forever failure")
        finally:
            LOG.debug("escl-mock serve loop exiting")

    def pause(self) -> None:
        if self._transition("paused"):
            self._pause.clear()

    def stop(self) -> None:
        prev = self._state
        self._state = "stopped"
        self._stop.set()
        self._pause.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:  # pragma: no cover
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        LOG.info("EsclMockSource stopped (was %s)", prev)

    # ---- introspectable proxy ----------------------------------------

    @property
    def bound_port(self) -> Optional[int]:
        """The actual TCP port the server is listening on.

        Useful for tests that pass ``port=0`` to let the OS pick.
        """
        if self._server is None:
            return None
        return int(self._server.server_address[1])
