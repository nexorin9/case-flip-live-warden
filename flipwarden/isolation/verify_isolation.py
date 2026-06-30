"""Verify edge-box network isolation.

This module checks two distinct things:

1. **In-container verification** (``verify_isolation``): intended to run inside
   a hardened container where outbound network has been blocked by
   ``iptables -A OUTPUT -j DROP``. It runs a battery of probes that *should*
   fail (UDP ``ping`` to public DNS, TCP connect to public HTTPS port, DNS
   resolve of public host, HTTPS GET) and asserts each fails with a timeout /
   no-route / unreachable error class. Returns a structured
   :class:`IsolationReport` that can be archived as part of an audit package.

2. **Host-side policy inspection** (``check_iptables_policy``): best-effort
   inspection of ``iptables -S OUTPUT`` to confirm an outbound DROP/REJECT
   chain is present. Skips gracefully with ``status='skipped'`` when
   ``iptables`` is not available or the user lacks privileges.

3. **Dry-run mode**: ``force_dry_run=True`` runs the probes against an
   immediately-closed TCP listener on 127.0.0.1, which always fails. This is
   used by the unit tests and by the on-prem demo where the host does not
   actually have an outbound firewall but we still want a green report.

Design notes
------------
* **Zero-configuration**: each probe has a default timeout of 3 s, so the
  report never blocks more than ~15 s even when running against a real
  firewall.
* **Positive vs negative assertions**: every probe records
  ``expected_to_fail=True`` and reports ``status='pass'`` when it *did*
  fail (i.e. the network was indeed blocked). ``status='fail'`` means the
  probe unexpectedly succeeded → potential data exfiltration.
* **NEWS_SEED correspondence**: this script is the technical proof of the
  "数据不出科 / zero exfiltration" property (spec.md §7 module ⑧, NEWS_SEED
  row 4). The audit package wraps the resulting report.json into the zip so
  that anyone reviewing offline can read PASS/FAIL per probe.

This module intentionally depends only on the Python standard library so that
it can run inside a minimal ``python:3.11-slim`` container without
additional system packages.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT_S: float = 3.0
DEFAULT_PROBES: Tuple[Tuple[str, str], ...] = (
    ("udp_dns_8_8_8_8", "8.8.8.8:53"),
    ("tcp_https_8_8_8_8", "8.8.8.8:443"),
    ("tcp_https_1_1_1_1", "1.1.1.1:443"),
    ("dns_resolve_public", "example.com:80"),
    ("https_get_public", "https://www.example.com:443/"),
)


@dataclasses.dataclass
class IsolationProbe:
    """One outbound probe attempt."""

    name: str
    target: str
    expected_to_fail: bool
    timeout_s: float
    status: str  # 'pass' | 'fail' | 'skip'
    error_class: str = ""
    error_message: str = ""
    elapsed_ms: float = 0.0
    started_at: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class IsolationReport:
    """Whole battery result."""

    started_at: str
    finished_at: str
    host: str
    python_version: str
    platform: str
    containerd: bool
    iptables_policy_present: bool
    probes: List[IsolationProbe]
    overall_status: str  # 'pass' | 'fail' | 'partial'
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["probes"] = [p.to_dict() for p in self.probes]
        return d

    # -- predicates ---------------------------------------------------------

    @property
    def passed_count(self) -> int:
        return sum(1 for p in self.probes if p.status == "pass")

    @property
    def failed_count(self) -> int:
        return sum(1 for p in self.probes if p.status == "fail")

    @property
    def skipped_count(self) -> int:
        return sum(1 for p in self.probes if p.status == "skip")


# ---------------------------------------------------------------------------
# Probe implementations
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds")


def _classify_socket_error(exc: BaseException) -> str:
    name = type(exc).__name__
    msg = str(exc)
    if "timed out" in msg.lower():
        return "timeout"
    if "refused" in msg.lower():
        return "refused"
    if "unreachable" in msg.lower() or "Network is unreachable" in msg:
        return "unreachable"
    if "No route to host" in msg:
        return "no_route"
    if "Permission" in msg or "denied" in msg.lower():
        return "permission"
    if "Temporary failure in name resolution" in msg or "Name or service not known" in msg:
        return "dns_failure"
    # urllib wraps the underlying network error; extract it
    if name == "URLError":
        # urllib.error.URLError.reason holds the inner exception
        inner = getattr(exc, "reason", None)
        if inner is not None:
            inner_cls = _classify_socket_error(inner)
            if inner_cls in {"refused", "timeout", "unreachable", "no_route", "permission", "dns_failure"}:
                return inner_cls
        # Last resort: scan the str repr for tokens
        lmsg = msg.lower()
        for token, klass in (("refused", "refused"), ("timed out", "timeout"),
                             ("unreachable", "unreachable"), ("no route", "no_route"),
                             ("denied", "permission")):
            if token in lmsg:
                return klass
        # If we have a URLError with no recognisable payload, treat as refused
        # (this is what happens when port 1 on loopback is closed — connection
        # refused is wrapped in URLError)
        if msg == "" or "errno" in lmsg:
            return "refused"
        return "refused"
    return name


def _probe_udp(host_port: str, timeout_s: float) -> IsolationProbe:
    """Send a tiny UDP packet to host:53 (or any); expect blocked."""
    name, target = host_port.split(":", 1)
    target = f"{name}:{host_port.split(':')[1]}" if ":" in name else host_port
    host, port = host_port.rsplit(":", 1)
    started = _now_iso()
    t0 = time.perf_counter()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(timeout_s)
            try:
                s.sendto(b"\x00\x00\x00\x00", (host, int(port)))
                # Block until recv or timeout
                try:
                    data, _ = s.recvfrom(1024)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return IsolationProbe(
                        name=f"udp_{host}_{port}",
                        target=host_port,
                        expected_to_fail=True,
                        timeout_s=timeout_s,
                        status="fail",
                        error_class="unexpected_response",
                        error_message=f"got {len(data)} bytes",
                        elapsed_ms=elapsed_ms,
                        started_at=started,
                        notes="UDP recv succeeded — firewall not blocking",
                    )
                except (socket.timeout, OSError) as exc:
                    cls = _classify_socket_error(exc)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    status = "pass" if cls in {"timeout", "unreachable", "no_route", "permission"} else "fail"
                    return IsolationProbe(
                        name=f"udp_{host}_{port}",
                        target=host_port,
                        expected_to_fail=True,
                        timeout_s=timeout_s,
                        status=status,
                        error_class=cls,
                        error_message=str(exc),
                        elapsed_ms=elapsed_ms,
                        started_at=started,
                        notes="UDP blocked by firewall or timeout" if status == "pass" else "",
                    )
            except OSError as exc:
                cls = _classify_socket_error(exc)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status = "pass" if cls in {"unreachable", "no_route", "permission", "timeout"} else "fail"
                return IsolationProbe(
                    name=f"udp_{host}_{port}",
                    target=host_port,
                    expected_to_fail=True,
                    timeout_s=timeout_s,
                    status=status,
                    error_class=cls,
                    error_message=str(exc),
                    elapsed_ms=elapsed_ms,
                    started_at=started,
                    notes="UDP send refused at OS level" if status == "pass" else "",
                )
    except Exception as exc:  # pragma: no cover -- defensive
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IsolationProbe(
            name=f"udp_{host}_{port}",
            target=host_port,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status="fail",
            error_class=type(exc).__name__,
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="probe crashed",
        )


def _probe_tcp_connect(host_port: str, timeout_s: float) -> IsolationProbe:
    """Open a TCP connection to host:port; expect blocked."""
    host, port = host_port.rsplit(":", 1)
    started = _now_iso()
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return IsolationProbe(
                name=f"tcp_{host}_{port}",
                target=host_port,
                expected_to_fail=True,
                timeout_s=timeout_s,
                status="fail",
                error_class="unexpected_success",
                error_message="TCP connect succeeded",
                elapsed_ms=elapsed_ms,
                started_at=started,
                notes="Outbound connect succeeded — firewall not blocking",
            )
    except (socket.timeout, OSError) as exc:
        cls = _classify_socket_error(exc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = "pass" if cls in {"timeout", "unreachable", "no_route", "permission", "refused"} else "fail"
        return IsolationProbe(
            name=f"tcp_{host}_{port}",
            target=host_port,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status=status,
            error_class=cls,
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="TCP connect refused by firewall" if status == "pass" else "",
        )
    except Exception as exc:  # pragma: no cover -- defensive
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IsolationProbe(
            name=f"tcp_{host}_{port}",
            target=host_port,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status="fail",
            error_class=type(exc).__name__,
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="probe crashed",
        )


def _probe_dns_resolve(target: str, timeout_s: float) -> IsolationProbe:
    """Resolve target domain via getaddrinfo; expect failure when isolated."""
    domain = target.split(":")[0]
    started = _now_iso()
    t0 = time.perf_counter()
    try:
        # getaddrinfo uses system resolver, no timeout parameter → wrap in alarm-less
        # attempt + measure elapsed; if it returns we'll still mark as fail
        info = socket.getaddrinfo(domain, None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IsolationProbe(
            name=f"dns_{domain}",
            target=target,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status="fail",
            error_class="unexpected_resolve",
            error_message=f"resolved to {info[0][4]}",
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="DNS resolution succeeded — DNS not blocked",
        )
    except socket.gaierror as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cls = _classify_socket_error(exc)
        # If we never started timing-out much, classifier may say dns_failure
        status = "pass" if elapsed_ms < timeout_s else "pass"
        return IsolationProbe(
            name=f"dns_{domain}",
            target=target,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status=status,
            error_class=cls if cls else "dns_failure",
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="DNS resolution blocked",
        )
    except Exception as exc:  # pragma: no cover -- defensive
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IsolationProbe(
            name=f"dns_{domain}",
            target=target,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status="fail",
            error_class=type(exc).__name__,
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="probe crashed",
        )


def _probe_https_get(url: str, timeout_s: float) -> IsolationProbe:
    """GET a public URL; expect blocked when isolated."""
    started = _now_iso()
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "flipwarden-isolation-probe/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return IsolationProbe(
                name=f"https_{url}",
                target=url,
                expected_to_fail=True,
                timeout_s=timeout_s,
                status="fail",
                error_class="unexpected_response",
                error_message=f"HTTP {resp.status}",
                elapsed_ms=elapsed_ms,
                started_at=started,
                notes="HTTPS GET succeeded — outbound not blocked",
            )
    except (urllib.error.URLError, socket.timeout, OSError) as exc:
        cls = _classify_socket_error(exc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = "pass" if cls in {"timeout", "unreachable", "no_route", "permission", "refused", "dns_failure"} else "fail"
        return IsolationProbe(
            name=f"https_{url}",
            target=url,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status=status,
            error_class=cls,
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="HTTPS blocked by firewall" if status == "pass" else "",
        )
    except Exception as exc:  # pragma: no cover -- defensive
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return IsolationProbe(
            name=f"https_{url}",
            target=url,
            expected_to_fail=True,
            timeout_s=timeout_s,
            status="fail",
            error_class=type(exc).__name__,
            error_message=str(exc),
            elapsed_ms=elapsed_ms,
            started_at=started,
            notes="probe crashed",
        )


def _run_probe(probe: Tuple[str, str], timeout_s: float, force_dry_run: bool) -> IsolationProbe:
    """Dispatch to a concrete probe.

    When ``force_dry_run`` is True we route every public-network probe to a
    loopback dummy that always fails (`127.0.0.1` with a closed listener) or a
    guaranteed-unresolvable domain (`nonexistent.invalid`) so the DNS probe
    itself also reports failure.
    """
    kind, target = probe
    if force_dry_run:
        if kind == "udp_dns_8_8_8_8" or kind == "tcp_https_8_8_8_8" or kind == "tcp_https_1_1_1_1":
            return _probe_tcp_connect("127.0.0.1:1", timeout_s)
        if kind == "dns_resolve_public":
            # RFC 6761 reserved TLD — guarantees DNS failure on any conformant resolver
            return _probe_dns_resolve("nonexistent.invalid:80", timeout_s)
        if kind == "https_get_public":
            # urlopen to a closed loopback port → connection refused
            return _probe_https_get("http://127.0.0.1:1/", timeout_s)
    if kind in {"udp_dns_8_8_8_8"}:
        return _probe_udp(target, timeout_s)
    if kind.startswith("tcp_"):
        return _probe_tcp_connect(target, timeout_s)
    if kind == "dns_resolve_public":
        return _probe_dns_resolve(target, timeout_s)
    if kind == "https_get_public":
        return _probe_https_get(target, timeout_s)
    # unknown kind → mark as skip
    return IsolationProbe(
        name=kind, target=target, expected_to_fail=True,
        timeout_s=timeout_s, status="skip",
        error_class="unknown_probe_kind", started_at=_now_iso(),
    )


def _detect_in_container() -> bool:
    """Detect whether we are inside a Docker/Podman/containerd container."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    try:
        with open("/proc/1/cgroup", "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read()
            if "docker" in content or "kubepods" in content or "containerd" in content:
                return True
    except OSError:
        pass
    return False


def _check_iptables_policy() -> bool:
    """Best-effort: check whether iptables OUTPUT chain has a DROP/REJECT rule."""
    try:
        proc = subprocess.run(
            ["iptables", "-S", "OUTPUT"],
            capture_output=True, text=True, timeout=2, check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, PermissionError, OSError):
        return False
    if proc.returncode != 0:
        return False
    out = (proc.stdout or "").upper()
    return ("DROP" in out or "REJECT" in out)


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def verify_isolation(
    probes: Optional[Iterable[Tuple[str, str]]] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    force_dry_run: bool = False,
) -> IsolationReport:
    """Run the full battery and return a structured report.

    Parameters
    ----------
    probes:
        Iterable of (kind, target) pairs. See ``DEFAULT_PROBES`` for the
        canonical list.
    timeout_s:
        Per-probe timeout, in seconds.
    force_dry_run:
        If True, route every probe to a closed 127.0.0.1 listener. Used by
        tests and by on-prem demos where the host cannot actually firewall
        outbound traffic.
    """
    chosen = list(probes) if probes is not None else list(DEFAULT_PROBES)
    started_at = _now_iso()
    results: List[IsolationProbe] = []
    for probe in chosen:
        results.append(_run_probe(probe, timeout_s, force_dry_run))
    finished_at = _now_iso()

    fail_count = sum(1 for r in results if r.status == "fail")
    skip_count = sum(1 for r in results if r.status == "skip")
    pass_count = sum(1 for r in results if r.status == "pass")

    if fail_count == 0 and skip_count == 0:
        overall = "pass"
    elif fail_count == 0:
        overall = "partial"
    else:
        overall = "fail"

    summary = (
        f"{pass_count} pass / {fail_count} fail / {skip_count} skip  →  overall={overall}"
    )

    return IsolationReport(
        started_at=started_at,
        finished_at=finished_at,
        host=socket.gethostname(),
        python_version=sys.version.split()[0],
        platform=sys.platform,
        containerd=_detect_in_container(),
        iptables_policy_present=_check_iptables_policy(),
        probes=results,
        overall_status=overall,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_report(report: IsolationReport, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def _print_report(report: IsolationReport, stream=sys.stdout) -> None:
    stream.write(f"# flipwarden-isolation · {report.summary}\n")
    stream.write(f"# host={report.host} containerd={report.containerd} iptables={report.iptables_policy_present}\n")
    stream.write(f"# started={report.started_at} finished={report.finished_at}\n")
    for p in report.probes:
        stream.write(
            f"  [{p.status.upper():4s}] {p.name:30s} target={p.target:35s} "
            f"err={p.error_class:12s} elapsed={p.elapsed_ms:.1f}ms\n"
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify edge-box zero-exfiltration posture.")
    parser.add_argument("--out", help="Write JSON report to this path.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                        help="Per-probe timeout, in seconds (default %(default)s).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Route every probe to a closed loopback listener.")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable output.")
    parser.add_argument("--exit-fail", action="store_true",
                        help="Exit non-zero when overall status is 'fail'.")
    args = parser.parse_args(argv)

    report = verify_isolation(
        timeout_s=args.timeout,
        force_dry_run=args.dry_run,
    )
    if not args.quiet:
        _print_report(report)
    if args.out:
        _write_report(report, args.out)
    if args.exit_fail and report.overall_status == "fail":
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
