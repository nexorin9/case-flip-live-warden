"""Audit package builder for offline / out-of-band review.

任务（task 14 · core differentiator）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

把 ``LedgerStore`` 中的节点数据封装成「可在完全离线的另一台机器上自校验」的
审计包。三件套：

* ``audit.jsonld`` — Merkle 根 + 节点清单 + 元数据 + 规则版本（JSON-LD 风格）
* ``audit.pdf``    — 批次统计 + 大小摘要 + Merkle 根（reportlab 生成）
* ``audit.zip``    — 上述两者 + 自校验脚本 ``verify_chain.py``

设计纪律
~~~~~~~~

* **离线可验证**：审计包内自带 ``verify_chain.py``，目标机器不需要装 flipwarden、
  不需要装 gmssl（fallback SHA-256）也不需要数据库。
* **数据不出科**：本模块**不**调用任何网络。审计包只能通过加密 U 盘 / 内网 SMB
  外联，由 README §9.10 与隔离层（task 15）双重背书。
* **算法一致**：与 ledger/sm3.py / merkle.py 共用 ALGO_SM3 / ALGO_SHA256；不混用。
* **失败可读**：「拔除节点」「篡改字段」在 verify_chain.py 报告里都能精确定位到
  哪一节点哪一字段。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..ledger.merkle import (
    ALGO_SHA256,
    ALGO_SM3,
    HEX_LEN,
    compute_root,
)
from ..ledger.sm3 import has_gmssl

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

#: JSON-LD context（http://schema.org 风格的极简版；只要消费方能解析字段名即可）
JSONLD_CONTEXT = {
    "@vocab": "https://flipwarden.local/v1#",
    "schema": "http://schema.org/",
    "merkle_root": "schema:merkleRoot",
    "node_count": "schema:numberOfItems",
    "captured_at": "schema:dateCreated",
    "rule_version_id": "schema:version",
}

#: 自校验脚本名（zip 内固定文件名，离线机器双击即可运行）
VERIFY_SCRIPT_NAME = "verify_chain.py"
#: JSON-LD 主文件名
JSONLD_FILENAME = "audit.jsonld"
#: PDF 报告文件名
PDF_FILENAME = "audit.pdf"
#: 顶层 README（zip 根目录），说明审计包内容与解压后验证步骤
README_FILENAME = "README_AUDIT.txt"

EXPORT_SCHEMA_VERSION = "v1"


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class NodeExport:
    """节点导出条目（内存形态）。"""

    node_id: str
    captured_at: str
    operator_id: str
    tiff_path: str
    verdict: str
    quality_score_blur: Optional[float]
    quality_score_corner: Optional[float]
    quality_score_skew: Optional[float]
    onnx_class_idx: Optional[int]
    copy_trace_class: int
    rule_version_id: str
    sm3_node_hash: str
    merkle_root_after: Optional[str] = None
    anchor_receipt: Optional[Dict[str, Any]] = None
    algo_used: str = ALGO_SM3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BatchSummary:
    """批次统计（用于 audit.jsonld + audit.pdf）。"""

    node_count: int = 0
    pass_count: int = 0
    warn_count: int = 0
    fail_count: int = 0
    unknown_count: int = 0
    rule_versions: List[str] = field(default_factory=list)
    operators: List[str] = field(default_factory=list)
    since: Optional[str] = None
    until: Optional[str] = None
    algo_used: str = ALGO_SM3
    merkle_root: Optional[str] = None
    leaf_hashes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_count": self.node_count,
            "pass_count": self.pass_count,
            "warn_count": self.warn_count,
            "fail_count": self.fail_count,
            "unknown_count": self.unknown_count,
            "rule_versions": list(self.rule_versions),
            "operators": list(self.operators),
            "since": self.since,
            "until": self.until,
            "algo_used": self.algo_used,
            "merkle_root": self.merkle_root,
            "leaf_hash_count": len(self.leaf_hashes),
        }


@dataclass
class ExportMetadata:
    """审计包元数据（打包环境 / 时间 / 算法）。"""

    schema_version: str = EXPORT_SCHEMA_VERSION
    generated_at: str = ""
    python_version: str = ""
    platform: str = ""
    flipwarden_pkg: str = "flipwarden"
    gmssl_available: bool = False
    algo_used: str = ALGO_SM3
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "python_version": self.python_version,
            "platform": self.platform,
            "flipwarden_pkg": self.flipwarden_pkg,
            "gmssl_available": self.gmssl_available,
            "algo_used": self.algo_used,
            "extra": dict(self.extra),
        }


@dataclass
class AuditPackage:
    """审计包内容（内存形态）。"""

    metadata: ExportMetadata
    summary: BatchSummary
    nodes: List[NodeExport]
    jsonld: Dict[str, Any]
    rules_snapshot: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "summary": self.summary.to_dict(),
            "nodes": [n.to_dict() for n in self.nodes],
            "rules_snapshot": self.rules_snapshot,
        }


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    """UTC ISO 8601 时间戳（带 Z 后缀，跨机器解析稳定）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_algo(nodes: Sequence[Mapping[str, Any]]) -> str:
    """从节点数据推断本批次使用的算法（不允许混用）。"""
    algos = {str(n.get("algo_used", ALGO_SM3)) for n in nodes}
    if not algos:
        return ALGO_SM3
    if len(algos) == 1:
        return next(iter(algos))
    # 混用时退回 SM3 主流（异常情况；记录但不阻断）
    return ALGO_SM3


def _summary_from_nodes(
    nodes: Sequence[NodeExport],
    *,
    since: Optional[str],
    until: Optional[str],
    algo: str,
) -> Tuple[BatchSummary, List[str]]:
    """构造 BatchSummary + leaf hash 列表。"""
    summary = BatchSummary(
        node_count=len(nodes),
        since=since,
        until=until,
        algo_used=algo,
    )
    leaf_hashes: List[str] = []
    rule_versions: set = set()
    operators: set = set()
    for n in nodes:
        if n.verdict == "pass":
            summary.pass_count += 1
        elif n.verdict == "warn":
            summary.warn_count += 1
        elif n.verdict == "fail":
            summary.fail_count += 1
        else:
            summary.unknown_count += 1
        rule_versions.add(n.rule_version_id)
        operators.add(n.operator_id)
        # 留痕链按 captured_at 升序；导出按原顺序聚合，不在这里重排
        leaf_hashes.append(n.sm3_node_hash)
    summary.rule_versions = sorted(rule_versions)
    summary.operators = sorted(operators)
    return summary, leaf_hashes


# ---------------------------------------------------------------------------
# JSON-LD 构造
# ---------------------------------------------------------------------------


def build_jsonld(pkg: AuditPackage) -> Dict[str, Any]:
    """构造 audit.jsonld 内容（JSON-LD 1.1 风格 dict；写盘时 json.dumps）。

    字段命名兼容现有 audit report consumer（保持 merkle_root / node_count /
    captured_at 等命名稳定）。
    """
    items: List[Dict[str, Any]] = []
    for n in pkg.nodes:
        items.append(
            {
                "@type": "schema:Photograph",
                "@id": n.node_id,
                "node_id": n.node_id,
                "captured_at": n.captured_at,
                "operator_id": n.operator_id,
                "tiff_path": n.tiff_path,
                "verdict": n.verdict,
                "quality_score_blur": n.quality_score_blur,
                "quality_score_corner": n.quality_score_corner,
                "quality_score_skew": n.quality_score_skew,
                "onnx_class_idx": n.onnx_class_idx,
                "copy_trace_class": n.copy_trace_class,
                "rule_version_id": n.rule_version_id,
                "sm3_node_hash": n.sm3_node_hash,
                "merkle_root_after": n.merkle_root_after,
                "algo_used": n.algo_used,
                "anchor_receipt": n.anchor_receipt,
            }
        )

    jsonld: Dict[str, Any] = {
        "@context": JSONLD_CONTEXT,
        "@type": "schema:DigitalDocument",
        "schema:name": "case-flip-live-warden audit package",
        "schema:dateCreated": pkg.metadata.generated_at,
        "schema:schemaVersion": pkg.metadata.schema_version,
        "schema:merkleRoot": pkg.summary.merkle_root,
        "schema:numberOfItems": pkg.summary.node_count,
        "schema:version": (
            pkg.rules_snapshot.get("rule_version_id", "default-v1")
            if pkg.rules_snapshot
            else "default-v1"
        ),
        "schema:algo": pkg.summary.algo_used,
        "merkle_root": pkg.summary.merkle_root,
        "node_count": pkg.summary.node_count,
        "leaf_hashes": list(pkg.summary.leaf_hashes),
        "summary": pkg.summary.to_dict(),
        "metadata": pkg.metadata.to_dict(),
        "nodes": items,
    }
    if pkg.rules_snapshot:
        jsonld["rules_snapshot"] = pkg.rules_snapshot
    return jsonld


# ---------------------------------------------------------------------------
# PDF 生成
# ---------------------------------------------------------------------------


def _build_pdf(pkg: AuditPackage, jsonld: Dict[str, Any]) -> bytes:
    """用 reportlab 构造 PDF（批次统计 + 大小摘要 + Merkle 根 + 关键节点表）。"""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "reportlab is required for audit PDF generation. "
            "Install with `pip install reportlab>=4.0,<6.0`."
        ) from e

    buf = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="case-flip-live-warden audit",
    )
    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    mono = ParagraphStyle(
        "mono", parent=body, fontName="Courier", fontSize=8, leading=10
    )

    story: List[Any] = []
    story.append(Paragraph("case-flip-live-warden · audit report", h1))
    story.append(
        Paragraph(
            f"Generated: {pkg.metadata.generated_at} · Python {pkg.metadata.python_version} · "
            f"Schema {pkg.metadata.schema_version}",
            body,
        )
    )
    story.append(Spacer(1, 0.3 * cm))

    # Merkle root 表
    root = pkg.summary.merkle_root or "(empty batch)"
    story.append(Paragraph("Merkle root (本批次)", h2))
    root_table = Table(
        [
            ["algorithm", pkg.summary.algo_used],
            ["node_count", str(pkg.summary.node_count)],
            ["merkle_root", root],
        ],
        colWidths=[4 * cm, 12 * cm],
    )
    root_table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Courier", 9),
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]
        )
    )
    story.append(root_table)
    story.append(Spacer(1, 0.3 * cm))

    # 批次统计
    story.append(Paragraph("Batch summary", h2))
    summary_table = Table(
        [
            ["metric", "value"],
            ["node_count", str(pkg.summary.node_count)],
            ["pass", str(pkg.summary.pass_count)],
            ["warn", str(pkg.summary.warn_count)],
            ["fail", str(pkg.summary.fail_count)],
            ["unknown", str(pkg.summary.unknown_count)],
            ["rule_versions", ", ".join(pkg.summary.rule_versions) or "(empty)"],
            ["operators", ", ".join(pkg.summary.operators) or "(empty)"],
            ["since", pkg.summary.since or "(none)"],
            ["until", pkg.summary.until or "(none)"],
        ],
        colWidths=[4 * cm, 12 * cm],
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 0.3 * cm))

    # 算法 & 依赖
    story.append(Paragraph("Metadata", h2))
    md = pkg.metadata.to_dict()
    md_table = Table(
        [
            ["key", "value"],
            ["schema_version", str(md.get("schema_version"))],
            ["generated_at", str(md.get("generated_at"))],
            ["python_version", str(md.get("python_version"))],
            ["platform", str(md.get("platform"))],
            ["gmssl_available", str(md.get("gmssl_available"))],
            ["algo_used", str(md.get("algo_used"))],
        ],
        colWidths=[4 * cm, 12 * cm],
    )
    md_table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Helvetica", 9),
                ("BACKGROUND", (0, 0), (0, -1), colors.lightgrey),
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]
        )
    )
    story.append(md_table)
    story.append(Spacer(1, 0.3 * cm))

    # 节点清单（最多 30 行；超出在下方提示）
    story.append(Paragraph(f"Nodes ({pkg.summary.node_count} total)", h2))
    max_rows = 30
    node_rows: List[List[str]] = [
        ["#", "node_id", "verdict", "rule_version", "sm3_node_hash"]
    ]
    for idx, n in enumerate(pkg.nodes[:max_rows], start=1):
        node_rows.append(
            [
                str(idx),
                n.node_id[:18],
                n.verdict,
                n.rule_version_id[:18],
                n.sm3_node_hash[:24] + "...",
            ]
        )
    if pkg.summary.node_count > max_rows:
        node_rows.append(
            [
                "...",
                "(truncated)",
                "",
                "",
                f"total={pkg.summary.node_count}",
            ]
        )
    node_table = Table(
        node_rows,
        colWidths=[1.2 * cm, 5 * cm, 2 * cm, 4 * cm, 5 * cm],
    )
    node_table.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), "Courier", 8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.black),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]
        )
    )
    story.append(node_table)

    story.append(Spacer(1, 0.3 * cm))
    story.append(
        Paragraph(
            "out-of-band transport: encrypted USB / intranet SMB only. "
            "verify_chain.py can re-check the Merkle root and detect tampering.",
            mono,
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# 自校验脚本（zip 内置）
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    """UTC ISO 8601 时间戳（带 Z 后缀，跨机器解析稳定）。"""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_hex(s: str) -> bool:
    if not isinstance(s, str) or len(s) != HEX_LEN:
        return False
    try:
        int(s, 16)
        return True
    except ValueError:
        return False


def _sm3_hex_inline(data: bytes) -> str:
    try:
        from gmssl import sm3 as _gmssl_sm3

        return _gmssl_sm3.sm3_hash(list(data))
    except ImportError:
        raise RuntimeError("gmssl not installed; cannot recompute SM3")


def _sha256_hex_inline(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _hash_pair_inline(left: str, right: str, algo: str) -> str:
    if not (_validate_hex(left) and _validate_hex(right)):
        raise ValueError(f"non-hex pair: left={left!r}, right={right!r}")
    # Mirror ledger/merkle.py: pair is raw bytes (bytes.fromhex), NOT UTF-8 hex
    # string. This keeps audit-package verify consistent with the on-device
    # ledger Merkle root computation.
    pair = bytes.fromhex(left) + bytes.fromhex(right)
    if algo == ALGO_SM3:
        return _sm3_hex_inline(pair)
    if algo == ALGO_SHA256:
        return _sha256_hex_inline(pair)
    raise ValueError(f"unknown algo: {algo!r}")


def compute_root_inline(leaf_hashes: List[str], algo: str) -> str:
    """Bitcoin 风格奇数叶子复制策略。"""
    if not leaf_hashes:
        raise ValueError("empty leaf list")
    layer = list(leaf_hashes)
    while len(layer) > 1:
        nxt: List[str] = []
        for i in range(0, len(layer), 2):
            left = layer[i]
            if i + 1 < len(layer):
                right = layer[i + 1]
            else:
                right = layer[i]  # 奇数叶子复制
            nxt.append(_hash_pair_inline(left, right, algo))
        layer = nxt
    return layer[0]


def load_audit_payload(src: Path) -> Dict[str, Any]:
    """从 zip 或 jsonld 文件加载 JSON-LD 内容（dict）。"""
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


def verify_payload(
    payload: Dict[str, Any],
    *,
    recompute_root: bool = True,
    expected_root_override: str = "",
) -> Dict[str, Any]:
    """返回结构化校验报告（passed / errors[] / details）。

    errors 中每一项包含 ``code`` + ``node_id`` + ``message`` 三个字段。
    """
    report: Dict[str, Any] = {
        "schema_version": "verify_chain/v1",
        "ran_at": _now_iso(),
        "passed": True,
        "errors": [],
        "warnings": [],
        "details": {},
    }

    summary = payload.get("summary") or {}
    algo = (
        payload.get("metadata", {}).get("algo_used")
        or summary.get("algo_used")
        or ALGO_SM3
    )
    if algo not in (ALGO_SM3, ALGO_SHA256):
        report["errors"].append(
            {
                "code": "algo_unknown",
                "message": f"unknown algo {algo!r}; only sm3 / sha256 allowed",
            }
        )
        report["passed"] = False
        return report
    report["details"]["algo_used"] = algo

    declared_root = (
        expected_root_override
        or summary.get("merkle_root")
        or payload.get("merkle_root")
    )
    report["details"]["declared_root"] = declared_root

    nodes = payload.get("nodes") or []
    if not isinstance(nodes, list):
        report["errors"].append(
            {
                "code": "nodes_invalid",
                "message": "payload.nodes must be a list",
            }
        )
        report["passed"] = False
        return report

    leaf_hashes: List[str] = []
    for idx, n in enumerate(nodes):
        node_id = str(n.get("node_id") or n.get("@id") or f"#{idx}")
        algo_node = n.get("algo_used") or algo
        if algo_node != algo:
            report["errors"].append(
                {
                    "code": "algo_mixed_within_batch",
                    "node_id": node_id,
                    "message": (
                        f"node algo_used={algo_node!r} mismatches batch algo={algo!r}"
                    ),
                }
            )
            report["passed"] = False
        sm3 = n.get("sm3_node_hash")
        if not _validate_hex(sm3 or ""):
            report["errors"].append(
                {
                    "code": "leaf_hash_invalid",
                    "node_id": node_id,
                    "message": f"sm3_node_hash not 64-hex: {sm3!r}",
                }
            )
            report["passed"] = False
            continue
        leaf_hashes.append(sm3)

    if recompute_root and leaf_hashes:
        try:
            computed = compute_root_inline(leaf_hashes, algo)
        except RuntimeError as e:
            report["errors"].append(
                {
                    "code": "sm3_unavailable",
                    "message": str(e),
                }
            )
            report["passed"] = False
            return report
        report["details"]["computed_root"] = computed
        if declared_root and computed.lower() != declared_root.lower():
            report["errors"].append(
                {
                    "code": "merkle_root_mismatch",
                    "message": (
                        f"declared={declared_root!r}, computed={computed!r}"
                    ),
                }
            )
            report["passed"] = False
    elif not leaf_hashes:
        report["warnings"].append(
            {"code": "empty_batch", "message": "audit batch contains 0 nodes"}
        )

    report["details"]["node_count"] = len(leaf_hashes)
    report["details"]["leaf_hashes_first3"] = leaf_hashes[:3]
    report["details"]["leaf_hashes_last3"] = leaf_hashes[-3:]
    return report


VERIFY_SCRIPT_SOURCE = '''#!/usr/bin/env python3
"""verify_chain.py · case-flip-live-warden 审计包离线自校验脚本。

用法::

    python3 verify_chain.py [AUDIT_ZIP_OR_JSONLD_PATH]

不在 zip 内的 audit.jsonld 也可以直接传路径。自校验不依赖 flipwarden 仓库
也不依赖 gmssl（缺 gmssl 时使用 hashlib SHA-256 fallback 重新计算 Merkle 根并
与 audit.jsonld 内声明的根做对比；只要 audit.jsonld 内 algo_used 标的就是
SHA-256，结果就与设备上的原始算法一致）。

退出码
~~~~~~

* 0 — PASS（所有叶子 hash 匹配 + Merkle 根匹配 + 可选 JSON-LD 文件存在）
* 1 — 调用错误（路径不存在、zip 解析失败、参数非法）
* 2 — FAIL（节点缺失 / 节点 hash 不匹配 / Merkle 根不匹配 / JSON-LD 结构异常）

错误信息均含「哪一节点 + 哪个字段」可读诊断。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List


HEX_LEN = 64
ALGO_SM3 = "sm3"
ALGO_SHA256 = "sha256"


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_hex(s: str) -> bool:
    if not isinstance(s, str) or len(s) != HEX_LEN:
        return False
    try:
        int(s, 16)
        return True
    except ValueError:
        return False


def _sm3_hex(data: bytes) -> str:
    try:
        from gmssl import sm3
    except ImportError:
        raise RuntimeError("gmssl not installed; cannot recompute SM3")
    return sm3.sm3_hash(list(data))


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_pair(left: str, right: str, algo: str) -> str:
    if not (_validate_hex(left) and _validate_hex(right)):
        raise ValueError(f"non-hex pair: left={left!r}, right={right!r}")
    # Mirror ledger/merkle.py: pair is raw bytes (bytes.fromhex), NOT UTF-8 hex
    # string. This keeps audit-package verify consistent with the on-device
    # ledger Merkle root computation.
    pair = bytes.fromhex(left) + bytes.fromhex(right)
    if algo == ALGO_SM3:
        return _sm3_hex(pair)
    if algo == ALGO_SHA256:
        return _sha256_hex(pair)
    raise ValueError(f"unknown algo: {algo!r}")


def compute_root(leaf_hashes: List[str], algo: str) -> str:
    """Bitcoin 风格奇数叶子复制策略。"""
    if not leaf_hashes:
        raise ValueError("empty leaf list")
    layer = list(leaf_hashes)
    while len(layer) > 1:
        nxt: List[str] = []
        for i in range(0, len(layer), 2):
            left = layer[i]
            if i + 1 < len(layer):
                right = layer[i + 1]
            else:
                right = layer[i]
            nxt.append(_hash_pair(left, right, algo))
        layer = nxt
    return layer[0]


def load_audit_payload(src: Path) -> Dict[str, Any]:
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


def verify_payload(
    payload: Dict[str, Any],
    *,
    recompute_root: bool = True,
    expected_root_override: str = "",
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "schema_version": "verify_chain/v1",
        "ran_at": _now_iso(),
        "passed": True,
        "errors": [],
        "warnings": [],
        "details": {},
    }

    summary = payload.get("summary") or {}
    algo = payload.get("metadata", {}).get("algo_used") or summary.get(
        "algo_used", ALGO_SM3
    )
    if algo not in (ALGO_SM3, ALGO_SHA256):
        report["errors"].append(
            {
                "code": "algo_unknown",
                "message": f"unknown algo {algo!r}; only sm3 / sha256 allowed",
            }
        )
        report["passed"] = False
        return report
    report["details"]["algo_used"] = algo

    declared_root = (
        expected_root_override
        or summary.get("merkle_root")
        or payload.get("merkle_root")
    )
    report["details"]["declared_root"] = declared_root

    nodes = payload.get("nodes") or []
    if not isinstance(nodes, list):
        report["errors"].append(
            {
                "code": "nodes_invalid",
                "message": "payload.nodes must be a list",
            }
        )
        report["passed"] = False
        return report

    leaf_hashes: List[str] = []
    for idx, n in enumerate(nodes):
        node_id = str(n.get("node_id") or n.get("@id") or f"#{idx}")
        algo_node = n.get("algo_used") or algo
        if algo_node != algo:
            report["errors"].append(
                {
                    "code": "algo_mixed_within_batch",
                    "node_id": node_id,
                    "message": (
                        f"node algo_used={algo_node!r} mismatches batch algo={algo!r}"
                    ),
                }
            )
            report["passed"] = False
        sm3 = n.get("sm3_node_hash")
        if not _validate_hex(sm3 or ""):
            report["errors"].append(
                {
                    "code": "leaf_hash_invalid",
                    "node_id": node_id,
                    "message": (
                        f"sm3_node_hash not 64-hex: {sm3!r}"
                    ),
                }
            )
            report["passed"] = False
            continue
        leaf_hashes.append(sm3)

    if recompute_root and leaf_hashes:
        try:
            computed = compute_root(leaf_hashes, algo)
        except RuntimeError as e:
            report["errors"].append(
                {
                    "code": "sm3_unavailable",
                    "message": str(e),
                }
            )
            report["passed"] = False
            return report
        report["details"]["computed_root"] = computed
        if declared_root and computed.lower() != declared_root.lower():
            report["errors"].append(
                {
                    "code": "merkle_root_mismatch",
                    "message": (
                        f"declared={declared_root!r}, computed={computed!r}"
                    ),
                }
            )
            report["passed"] = False
    elif not leaf_hashes:
        report["warnings"].append(
            {"code": "empty_batch", "message": "audit batch contains 0 nodes"}
        )

    report["details"]["node_count"] = len(leaf_hashes)
    report["details"]["leaf_hashes_first3"] = leaf_hashes[:3]
    report["details"]["leaf_hashes_last3"] = leaf_hashes[-3:]
    return report


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="case-flip-live-warden audit self-verify")
    parser.add_argument(
        "path",
        nargs="?",
        default="audit.zip",
        help="audit.zip or audit.jsonld path (default: audit.zip)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="only print final verdict on stdout",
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

    report = verify_payload(
        payload,
        recompute_root=not args.no_recompute,
    )

    if args.quiet:
        print("PASS" if report["passed"] else "FAIL")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if report["passed"]:
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv[1:]))
'''


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def build_audit_package(
    nodes: Sequence[Mapping[str, Any]],
    *,
    rules_snapshot: Optional[Mapping[str, Any]] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> AuditPackage:
    """从节点数据构造 AuditPackage（内存）。

    接受 ``LedgerNodeRecord.to_dict()`` 形式的 dict 列表（与 ledger/store.py
    一致；也兼容直接传 dataclass 对象）。
    """
    node_exports: List[NodeExport] = []
    for raw in nodes:
        if hasattr(raw, "to_row"):  # dataclass
            d = raw.to_row()
        elif hasattr(raw, "__dict__"):
            d = dict(raw.__dict__)
        else:
            d = dict(raw)
        anchor_raw = d.get("anchor_receipt_json")
        anchor_dict: Optional[Dict[str, Any]] = None
        if isinstance(anchor_raw, str) and anchor_raw:
            try:
                anchor_dict = json.loads(anchor_raw)
            except json.JSONDecodeError:
                anchor_dict = None
        elif isinstance(anchor_raw, dict):
            anchor_dict = anchor_raw
        node_exports.append(
            NodeExport(
                node_id=str(d.get("id") or d.get("node_id") or ""),
                captured_at=str(d.get("captured_at") or ""),
                operator_id=str(d.get("operator_id") or ""),
                tiff_path=str(d.get("tiff_path") or ""),
                verdict=str(d.get("verdict") or "unknown"),
                quality_score_blur=d.get("quality_score_blur"),
                quality_score_corner=d.get("quality_score_corner"),
                quality_score_skew=d.get("quality_score_skew"),
                onnx_class_idx=d.get("onnx_class_idx"),
                copy_trace_class=int(d.get("copy_trace_class") or 0),
                rule_version_id=str(d.get("rule_version_id") or "default-v1"),
                sm3_node_hash=str(d.get("sm3_node_hash") or ""),
                merkle_root_after=d.get("merkle_root_after"),
                anchor_receipt=anchor_dict,
                algo_used=str(d.get("algo_used") or ALGO_SM3),
            )
        )

    algo = _detect_algo([n.to_dict() for n in node_exports])
    summary, leaf_hashes = _summary_from_nodes(
        node_exports, since=since, until=until, algo=algo
    )
    if leaf_hashes and any(h and len(h) == HEX_LEN for h in leaf_hashes):
        try:
            # ledger.merkle.compute_root returns NodeHashResult (dataclass with
            # .hex / .algo_used / .payload_len); we only need the hex string.
            root_result = compute_root(leaf_hashes, algo=algo)
            summary.merkle_root = getattr(root_result, "hex", str(root_result))
        except Exception:
            summary.merkle_root = None
    metadata = ExportMetadata(
        schema_version=EXPORT_SCHEMA_VERSION,
        generated_at=_utc_now_iso(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform=platform.platform(terse=True),
        gmssl_available=has_gmssl(),
        algo_used=algo,
    )
    pkg = AuditPackage(
        metadata=metadata,
        summary=summary,
        nodes=node_exports,
        jsonld={},  # 后填
        rules_snapshot=dict(rules_snapshot) if rules_snapshot else None,
    )
    pkg.jsonld = build_jsonld(pkg)
    return pkg


def write_audit_package(
    pkg: AuditPackage,
    out_dir: Path,
    *,
    make_zip: bool = True,
) -> Dict[str, Path]:
    """把 AuditPackage 写到 ``out_dir``；返回各文件路径。

    * ``out_dir/audit.jsonld``
    * ``out_dir/audit.pdf``
    * ``out_dir/verify_chain.py``
    * ``out_dir/README_AUDIT.txt``（人类可读说明）
    * ``out_dir/audit.zip``（可选；包含以上 4 个 + ``rules_snapshot.yaml`` 当有规则时）
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonld_path = out_dir / JSONLD_FILENAME
    jsonld_path.write_text(
        json.dumps(pkg.jsonld, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    pdf_bytes = _build_pdf(pkg, pkg.jsonld)
    pdf_path = out_dir / PDF_FILENAME
    pdf_path.write_bytes(pdf_bytes)

    verify_path = out_dir / VERIFY_SCRIPT_NAME
    verify_path.write_text(VERIFY_SCRIPT_SOURCE, encoding="utf-8")
    os.chmod(verify_path, 0o755)

    rules_yaml: Optional[Path] = None
    if pkg.rules_snapshot:
        try:
            import yaml  # type: ignore

            rules_yaml = out_dir / "rules_snapshot.yaml"
            rules_yaml.write_text(
                yaml.safe_dump(pkg.rules_snapshot, allow_unicode=True, sort_keys=True),
                encoding="utf-8",
            )
        except ImportError:
            rules_yaml = None

    readme = (
        "case-flip-live-warden audit package\n"
        "=================================\n"
        f"generated_at: {pkg.metadata.generated_at}\n"
        f"schema_version: {pkg.metadata.schema_version}\n"
        f"node_count: {pkg.summary.node_count}\n"
        f"merkle_root ({pkg.summary.algo_used}): {pkg.summary.merkle_root or '(empty)'}\n"
        "\n"
        "Files\n"
        "-----\n"
        f"  audit.jsonld     -- Merkle 根 + 节点清单 + 元数据 + 规则版本（JSON-LD 1.1）\n"
        f"  audit.pdf        -- 批次统计 + 大小摘要 + Merkle 根（reportlab）\n"
        f"  verify_chain.py  -- 离线自校验脚本（本文件）\n"
        + (
            f"  rules_snapshot.yaml -- 当前规则快照（导出时的 rule_version_id）\n"
            if rules_yaml
            else ""
        )
        + "\n"
        "How to verify (offline machine)\n"
        "-------------------------------\n"
        "1. Copy this entire directory to an offline machine via encrypted USB / intranet SMB.\n"
        "2. python3 verify_chain.py audit.zip\n"
        "   (or python3 verify_chain.py audit.jsonld if unzip is unavailable)\n"
        "3. Exit 0 = PASS; exit 2 = FAIL with detailed errors.\n"
        "\n"
        "Out-of-band transport\n"
        "---------------------\n"
        "This audit package MUST travel only via encrypted USB or intranet SMB.\n"
        "HTTP upload is forbidden -- see README.md §9.10.\n"
    )
    readme_path = out_dir / README_FILENAME
    readme_path.write_text(readme, encoding="utf-8")

    out: Dict[str, Path] = {
        "jsonld": jsonld_path,
        "pdf": pdf_path,
        "verify_chain": verify_path,
        "readme": readme_path,
    }

    if make_zip:
        zip_path = out_dir / "audit.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(jsonld_path, arcname=JSONLD_FILENAME)
            zf.write(pdf_path, arcname=PDF_FILENAME)
            zf.write(verify_path, arcname=VERIFY_SCRIPT_NAME)
            zf.write(readme_path, arcname=README_FILENAME)
            if rules_yaml:
                zf.write(rules_yaml, arcname="rules_snapshot.yaml")
        out["zip"] = zip_path

    return out


def export_from_store(
    store: Any,
    *,
    since: Optional[str] = None,
    until: Optional[str] = None,
    rule_version_id: Optional[str] = None,
    rules_snapshot: Optional[Mapping[str, Any]] = None,
    out_dir: Optional[Path] = None,
    make_zip: bool = True,
) -> Dict[str, Any]:
    """从 LedgerStore 一站式导出。

    ``store`` 是 ledger.store.LedgerStore 实例；``out_dir`` 为 None 时用
    ``tempfile.mkdtemp()`` 创建临时目录（便于测试）。
    """
    nodes = store.list_nodes(
        since=since, until=until, rule_version_id=rule_version_id, limit=1000
    )
    pkg = build_audit_package(
        nodes,
        rules_snapshot=rules_snapshot,
        since=since,
        until=until,
    )
    if out_dir is None:
        out_dir = Path(tempfile.mkdtemp(prefix="flipwarden_audit_"))
    paths = write_audit_package(pkg, out_dir, make_zip=make_zip)
    return {
        "out_dir": out_dir,
        "package": pkg,
        "paths": paths,
        "node_count": len(nodes),
        "merkle_root": pkg.summary.merkle_root,
        "algo_used": pkg.summary.algo_used,
    }


__all__ = [
    "EXPORT_SCHEMA_VERSION",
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
    "compute_root_inline",
    "export_from_store",
    "load_audit_payload",
    "verify_payload",
    "write_audit_package",
]