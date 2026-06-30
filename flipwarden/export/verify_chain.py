"""Standalone CLI for audit package verification.

Thin wrapper around :mod:`flipwarden.export.package`'s ``VERIFY_SCRIPT_SOURCE``.

Run::

    python -m flipwarden.export.verify_chain audit.zip
    python -m flipwarden.export.verify_chain audit.jsonld
    python -m flipwarden.export.verify_chain --help

Exit codes:
    0 — PASS
    2 — FAIL (with structured errors)
    1 — invocation / parse error

This module also re-exports :func:`verify_payload` for use by tests that want
in-process verification (without spawning a subprocess).
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from .package import VERIFY_SCRIPT_SOURCE, verify_payload

__all__ = [
    "main",
    "verify_payload",
    "load_audit_payload",
    "run_subprocess_verify",
]


def load_audit_payload(src: Path) -> Dict[str, Any]:
    """Load ``audit.jsonld`` from a zip or directly from a JSON-LD file."""
    if not src.exists():
        raise FileNotFoundError(f"audit source not found: {src}")
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            jsonld_name = None
            for n in zf.namelist():
                if n.endswith("audit.jsonld"):
                    jsonld_name = n
                    break
            if not jsonld_name:
                raise FileNotFoundError("audit.jsonld not found inside zip")
            with zf.open(jsonld_name) as f:
                return json.loads(f.read().decode("utf-8"))
    return json.loads(src.read_text(encoding="utf-8"))


def run_subprocess_verify(
    path: Path,
    *,
    quiet: bool = False,
    no_recompute: bool = False,
    python_executable: str = "",
) -> Dict[str, Any]:
    """Spawn the bundled ``verify_chain.py`` script as a subprocess.

    Returns the parsed JSON report dict; raises :class:`RuntimeError` on
    invocation failure.
    """
    import subprocess
    import tempfile

    py = python_executable or sys.executable
    # Write VERIFY_SCRIPT_SOURCE to a tmp file so it can be executed as a
    # script; this mirrors what write_audit_package() does inside the zip.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, encoding="utf-8"
    ) as tmpf:
        tmpf.write(VERIFY_SCRIPT_SOURCE)
        tmp_script = Path(tmpf.name)
    try:
        args = [py, str(tmp_script), str(path)]
        if quiet:
            args.append("--quiet")
        if no_recompute:
            args.append("--no-recompute")
        proc = subprocess.run(args, capture_output=True, text=True, check=False)
        if proc.returncode not in (0, 2):
            raise RuntimeError(
                f"verify_chain subprocess failed: rc={proc.returncode} stderr={proc.stderr!r}"
            )
        if quiet:
            # quiet mode prints only PASS/FAIL — produce a minimal dict
            return {
                "schema_version": "verify_chain/v1-quiet",
                "passed": proc.returncode == 0,
                "raw_stdout": proc.stdout.strip(),
                "raw_stderr": proc.stderr.strip(),
            }
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"verify_chain stdout is not JSON: {e}; stdout={proc.stdout[:200]!r}"
            )
    finally:
        try:
            tmp_script.unlink()
        except FileNotFoundError:
            pass


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flipwarden-verify-audit",
        description=(
            "case-flip-live-warden audit self-verify (offline). "
            "Re-derives Merkle root from audit.jsonld and compares with declared root."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="audit.zip",
        help="audit.zip or audit.jsonld path (default: audit.zip)",
    )
    parser.add_argument(
        "--quiet", action="store_true", help="print only PASS/FAIL on stdout"
    )
    parser.add_argument(
        "--no-recompute",
        action="store_true",
        help="skip Merkle root recomputation (structural check only)",
    )
    args = parser.parse_args(argv)

    src = Path(args.path)
    try:
        payload = load_audit_payload(src)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except (zipfile.BadZipFile, json.JSONDecodeError) as e:
        print(f"ERROR: failed to parse {src}: {e}", file=sys.stderr)
        return 1

    report = verify_payload(payload, recompute_root=not args.no_recompute)

    if args.quiet:
        print("PASS" if report["passed"] else "FAIL")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if report["passed"]:
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))