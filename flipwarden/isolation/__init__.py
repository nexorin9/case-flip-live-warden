"""Zero-exfiltration verification (Docker / on-prem) module.

This package exposes :func:`verify_isolation` which runs an outbound-network
battery and returns a structured :class:`IsolationReport`. The report can be
embedded in the offline audit zip produced by ``export/package.py`` to give
reviewers an at-a-glance "data does not leave the edge box" receipt.

CLI::

    python -m flipwarden.isolation.verify_isolation --out report.json --dry-run

See ``flipwarden/isolation/verify_isolation.py`` for full design notes.
"""

from __future__ import annotations

from .verify_isolation import (
    DEFAULT_PROBES,
    DEFAULT_TIMEOUT_S,
    IsolationProbe,
    IsolationReport,
    main,
    verify_isolation,
)

__all__ = [
    "DEFAULT_PROBES",
    "DEFAULT_TIMEOUT_S",
    "IsolationProbe",
    "IsolationReport",
    "verify_isolation",
    "main",
]
