"""Task 14 · tamper-detection test for ``verify_chain.py``.

Simulates two attack scenarios on a generated audit package:

1. **Remove 1 node** — ``audit.jsonld.nodes`` 数组少 1 项 → 期望 Merkle 根
   与声明值不一致，verify_chain.py 报告 ``merkle_root_mismatch``。
2. **Tamper 1 field** — 改 1 个节点的 ``sm3_node_hash``（其它保持不变）→ 期望
   根也不一致；verify_chain.py 报告 ``merkle_root_mismatch`` 同时让 root 字段
   显示出真实计算结果。

Both scenarios run via :func:`run_subprocess_verify` (subprocess = real
verify_chain.py on the offline-machine contract).
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List

import pytest

from flipwarden.export.package import (
    AuditPackage,
    ExportMetadata,
    build_audit_package,
    write_audit_package,
)
from flipwarden.export.verify_chain import (
    load_audit_payload,
    run_subprocess_verify,
    verify_payload,
)


def _make_nodes(n: int) -> List[Dict]:
    """Construct n synthetic node dicts with deterministic but unique hashes."""
    nodes = []
    for i in range(n):
        # Build a deterministic 64-hex payload by sha256 over an int.
        import hashlib
        hex_ = hashlib.sha256(f"node-{i}".encode()).hexdigest()
        nodes.append(
            {
                "id": f"<EXAMPLE_NODE_{i:03d}>",
                "tiff_path": f"/tmp/example_{i:03d}.tif",
                "operator_id": "<EXAMPLE_OPERATOR>",
                "captured_at": "2026-06-30T05:30:00Z",
                "quality_score_blur": 75.0 - i,
                "quality_score_corner": 5.0,
                "quality_score_skew": 0.0,
                "onnx_class_idx": 0,
                "copy_trace_class": 0,
                "verdict": "pass" if i % 3 == 0 else "warn",
                "sm3_node_hash": hex_,
                "rule_version_id": "default-v1",
                "merkle_root_after": None,
                "anchor_receipt_json": None,
                "created_at": "2026-06-30T05:30:00Z",
                "algo_used": "sha256",  # avoid gmssl dependency in this test
            }
        )
    return nodes


@pytest.fixture()
def clean_audit(tmp_path: Path) -> Path:
    """Generate a small clean audit package (4 nodes, SHA-256) on disk."""
    nodes = _make_nodes(4)
    pkg = build_audit_package(nodes, since="2026-06-30T00:00:00Z", until="2026-06-30T23:59:59Z")
    # Force SHA-256 for portability (no gmssl needed for verify)
    pkg.summary.algo_used = "sha256"
    pkg.metadata.algo_used = "sha256"
    for n in pkg.nodes:
        n.algo_used = "sha256"
    pkg.jsonld = pkg.__class__.__dict__  # placeholder; rebuild below
    # rebuild jsonld with sha256
    from flipwarden.export.package import build_jsonld
    pkg.jsonld = build_jsonld(pkg)
    out_dir = tmp_path / "clean"
    write_audit_package(pkg, out_dir, make_zip=True)
    return out_dir


def test_clean_audit_passes(clean_audit: Path) -> None:
    """Sanity: a freshly built package passes verify_chain.py (exit 0)."""
    zip_path = clean_audit / "audit.zip"
    report = run_subprocess_verify(zip_path, quiet=False)
    assert report["passed"] is True
    assert report["details"]["node_count"] == 4
    assert report["details"]["computed_root"] == report["details"]["declared_root"]


def test_remove_one_node_fails_with_readable_error(clean_audit: Path, tmp_path: Path) -> None:
    """Drop the second node → root mismatch + 'merkle_root_mismatch' error."""
    jsonld_path = clean_audit / "audit.jsonld"
    payload = json.loads(jsonld_path.read_text(encoding="utf-8"))
    original_count = len(payload["nodes"])
    assert original_count == 4
    removed = payload["nodes"].pop(1)
    payload["node_count"] = len(payload["nodes"])
    payload["summary"]["node_count"] = len(payload["nodes"])

    # Repack a tampered zip with the modified jsonld
    tampered_zip = tmp_path / "tampered_remove.zip"
    tampered_dir = tmp_path / "tampered_remove"
    tampered_dir.mkdir()
    (tampered_dir / "audit.jsonld").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Copy the verify_chain.py and pdf from clean
    shutil.copy(clean_audit / "verify_chain.py", tampered_dir / "verify_chain.py")
    shutil.copy(clean_audit / "audit.pdf", tampered_dir / "audit.pdf")
    shutil.copy(clean_audit / "README_AUDIT.txt", tampered_dir / "README_AUDIT.txt")
    with zipfile.ZipFile(tampered_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tampered_dir / "audit.jsonld", arcname="audit.jsonld")
        zf.write(tampered_dir / "verify_chain.py", arcname="verify_chain.py")
        zf.write(tampered_dir / "audit.pdf", arcname="audit.pdf")
        zf.write(tampered_dir / "README_AUDIT.txt", arcname="README_AUDIT.txt")

    report = run_subprocess_verify(tampered_zip, quiet=False)
    assert report["passed"] is False
    assert any(e.get("code") == "merkle_root_mismatch" for e in report["errors"])
    assert report["details"]["computed_root"] != report["details"]["declared_root"]
    # Readable error: declared/computed root present in message
    err_msg = " ".join(str(e.get("message", "")) for e in report["errors"])
    assert "declared=" in err_msg
    assert "computed=" in err_msg
    # Node count also reflects the change
    assert report["details"]["node_count"] == 3
    assert removed["node_id"] not in {n.get("node_id") for n in payload["nodes"]}


def test_tamper_one_field_fails_with_readable_error(clean_audit: Path, tmp_path: Path) -> None:
    """Flip 1 byte in node[2].sm3_node_hash → recomputed root mismatches declared root."""
    payload = json.loads((clean_audit / "audit.jsonld").read_text(encoding="utf-8"))
    original_hash = payload["nodes"][2]["sm3_node_hash"]
    # Toggle last hex char (deterministic + always flips bit pattern)
    last = original_hash[-1]
    new_last = "0" if last != "0" else "1"
    payload["nodes"][2]["sm3_node_hash"] = original_hash[:-1] + new_last

    tampered_dir = tmp_path / "tampered_field"
    tampered_dir.mkdir()
    (tampered_dir / "audit.jsonld").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    shutil.copy(clean_audit / "verify_chain.py", tampered_dir / "verify_chain.py")
    shutil.copy(clean_audit / "audit.pdf", tampered_dir / "audit.pdf")
    shutil.copy(clean_audit / "README_AUDIT.txt", tampered_dir / "README_AUDIT.txt")
    tampered_zip = tmp_path / "tampered_field.zip"
    with zipfile.ZipFile(tampered_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tampered_dir / "audit.jsonld", arcname="audit.jsonld")
        zf.write(tampered_dir / "verify_chain.py", arcname="verify_chain.py")
        zf.write(tampered_dir / "audit.pdf", arcname="audit.pdf")
        zf.write(tampered_dir / "README_AUDIT.txt", arcname="README_AUDIT.txt")

    report = run_subprocess_verify(tampered_zip)
    assert report["passed"] is False
    assert any(e.get("code") == "merkle_root_mismatch" for e in report["errors"])
    err_msg = " ".join(str(e.get("message", "")) for e in report["errors"])
    assert "declared=" in err_msg
    assert "computed=" in err_msg


def test_invalid_leaf_hash_format_caught_in_process(clean_audit: Path) -> None:
    """Mutating a node hash to a non-64-hex value surfaces ``leaf_hash_invalid``."""
    payload = json.loads((clean_audit / "audit.jsonld").read_text(encoding="utf-8"))
    payload["nodes"][0]["sm3_node_hash"] = "deadbeef"  # only 8 chars

    report = verify_payload(payload)
    assert report["passed"] is False
    assert any(
        e.get("code") == "leaf_hash_invalid" and e.get("node_id") == payload["nodes"][0]["node_id"]
        for e in report["errors"]
    )


def test_unknown_algo_caught(clean_audit: Path) -> None:
    """algo_used = 'md5' (unsupported) → fail with 'algo_unknown'."""
    payload = json.loads((clean_audit / "audit.jsonld").read_text(encoding="utf-8"))
    payload["metadata"]["algo_used"] = "md5"
    report = verify_payload(payload)
    assert report["passed"] is False
    assert any(e.get("code") == "algo_unknown" for e in report["errors"])


def test_mixed_algo_within_batch_caught(clean_audit: Path) -> None:
    """If node 0 says sm3 and node 1 says sha256 → fail with 'algo_mixed_within_batch'."""
    payload = json.loads((clean_audit / "audit.jsonld").read_text(encoding="utf-8"))
    payload["metadata"]["algo_used"] = "sm3"
    payload["nodes"][1]["algo_used"] = "sha256"
    report = verify_payload(payload, recompute_root=False)  # algo check alone
    assert report["passed"] is False
    assert any(e.get("code") == "algo_mixed_within_batch" for e in report["errors"])


def test_no_recompute_mode_passes_structurally(tmp_path: Path) -> None:
    """``--no-recompute`` skips Merkle recompute; structural-only check still passes."""
    nodes = _make_nodes(3)
    pkg = build_audit_package(nodes)
    pkg.summary.algo_used = "sha256"
    pkg.metadata.algo_used = "sha256"
    for n in pkg.nodes:
        n.algo_used = "sha256"
    from flipwarden.export.package import build_jsonld
    pkg.jsonld = build_jsonld(pkg)
    out_dir = tmp_path / "struct"
    write_audit_package(pkg, out_dir, make_zip=True)
    report = run_subprocess_verify(out_dir / "audit.zip", no_recompute=True)
    assert report["passed"] is True
    assert "computed_root" not in report["details"]


def test_load_audit_payload_accepts_jsonld_directly(clean_audit: Path) -> None:
    """`verify_chain.py` can also work directly against audit.jsonld (no unzip)."""
    payload = load_audit_payload(clean_audit / "audit.jsonld")
    assert "merkle_root" in payload
    assert "nodes" in payload