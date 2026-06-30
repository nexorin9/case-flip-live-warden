"""Export layer: audit package (JSON-LD + PDF + ZIP) + offline self-verify chain.

Task 14 delivers:

* :mod:`flipwarden.export.package`
    - :func:`build_audit_package` constructs an :class:`AuditPackage` from node data
    - :func:`write_audit_package` writes ``audit.jsonld`` / ``audit.pdf`` /
      ``audit.zip`` + a bundled :func:`flipwarden.export.package.VERIFY_SCRIPT_SOURCE`
    - :func:`export_from_store` one-shot helper that pulls from a ``LedgerStore``

* :mod:`flipwarden.export.verify_chain`
    - :func:`verify_payload` re-derives Merkle root and returns structured report
    - :func:`main` / :func:`run_subprocess_verify` enable CLI / subprocess use
"""
from .package import (
    JSONLD_CONTEXT,
    JSONLD_FILENAME,
    PDF_FILENAME,
    README_FILENAME,
    VERIFY_SCRIPT_NAME,
    VERIFY_SCRIPT_SOURCE,
    AuditPackage,
    BatchSummary,
    ExportMetadata,
    NodeExport,
    build_audit_package,
    build_jsonld,
    export_from_store,
    write_audit_package,
)
from .verify_chain import (
    load_audit_payload,
    main,
    run_subprocess_verify,
    verify_payload,
)

__all__ = [
    "JSONLD_CONTEXT",
    "JSONLD_FILENAME",
    "PDF_FILENAME",
    "README_FILENAME",
    "VERIFY_SCRIPT_NAME",
    "VERIFY_SCRIPT_SOURCE",
    "AuditPackage",
    "BatchSummary",
    "ExportMetadata",
    "NodeExport",
    "build_audit_package",
    "build_jsonld",
    "export_from_store",
    "load_audit_payload",
    "main",
    "run_subprocess_verify",
    "verify_payload",
    "write_audit_package",
]