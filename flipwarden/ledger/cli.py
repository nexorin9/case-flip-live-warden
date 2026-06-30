"""Ledger CLI · task 32 深化。

提供 ``flipwarden ledger list`` / ``flipwarden ledger integrity-check`` 两个子命令：

- ``list``  :按 captured_at 时间分页列出节点，支持 ``--since``/``--until``/``--limit``/``--rule-version``/``--json``
- ``integrity-check`` :跑全账本 SQLite ↔ JSON 双写一致性检查，**任一不一致立即报警**

设计要点
~~~~~~~~

- **零外网**：所有操作在本地文件系统（SQLite + JSON）内完成。
- **单入口**:CLI 入口 ``_cli_ledger`` / ``_cli_ledger_list`` / ``_cli_ledger_integrity_check``
  是 standalone 函数，便于 pytest 直接 import + 测试。
- **结构化输出**：默认 human-readable 表格；``--json`` 输出 JSON 便于脚本消费。
- **退出码**：integrity-check 检测到不一致 → exit 2；其他错误 → exit 1；成功 → exit 0。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .store import LedgerStore


# ---------------------------------------------------------------------------
# 子命令入口
# ---------------------------------------------------------------------------


def build_ledger_list_parser(parent: argparse._SubParsersAction) -> None:
    """把 ``ledger list`` 子命令挂到主解析器。"""
    p_ledger = parent.add_parser("ledger", help="本地账本查询与一致性检查")
    ledger_sub = p_ledger.add_subparsers(dest="ledger_cmd", required=True)

    p_list = ledger_sub.add_parser(
        "list", help="按 captured_at 时间分页列出 ledger 节点"
    )
    p_list.add_argument(
        "--data-dir", default="data", help="ledger 数据目录（默认 ./data）"
    )
    p_list.add_argument(
        "--since", default=None, help="ISO 8601 下界（inclusive），例如 2026-06-30T08:00:00Z"
    )
    p_list.add_argument(
        "--until", default=None, help="ISO 8601 上界（exclusive），例如 2026-06-30T18:00:00Z"
    )
    p_list.add_argument(
        "--rule-version",
        default=None,
        help="仅返回指定规则版本的节点（可选）",
    )
    p_list.add_argument(
        "--limit", type=int, default=100, help="单次返回上限（1..1000，默认 100）"
    )
    p_list.add_argument(
        "--json", action="store_true", help="输出 JSON 格式"
    )

    p_check = ledger_sub.add_parser(
        "integrity-check",
        help="跑全账本 SQLite ↔ JSON 双写一致性检查，任一不一致立即报警",
    )
    p_check.add_argument(
        "--data-dir", default="data", help="ledger 数据目录（默认 ./data）"
    )
    p_check.add_argument(
        "--since", default=None, help="ISO 8601 下界（inclusive）"
    )
    p_check.add_argument(
        "--limit", type=int, default=1000, help="检查节点上限（1..1000）"
    )
    p_check.add_argument(
        "--json", action="store_true", help="输出 JSON 格式"
    )


def build_anchor_switch_parser(parent: argparse._SubParsersAction) -> None:
    """task 34：``flipwarden anchor-switch record/list`` 子命令。"""
    from .anchor_events import _cli_anchor_switch_list, _cli_anchor_switch_record

    p_sw = parent.add_parser(
        "anchor-switch",
        help="锚定后端切换事件 ledger 留痕（task 34）",
    )
    sw_sub = p_sw.add_subparsers(dest="anchor_switch_cmd", required=True)

    p_rec = sw_sub.add_parser(
        "record",
        help="手动记录一次锚定后端切换（CLI 调试用）",
    )
    p_rec.add_argument("--from", dest="from_backend", required=True)
    p_rec.add_argument("--to", dest="to_backend", required=True)
    p_rec.add_argument("--reason", default="manual")
    p_rec.add_argument("--data-dir", default="data")
    p_rec.add_argument("--json", action="store_true")

    p_ls = sw_sub.add_parser(
        "list",
        help="列出 ledger 中的 anchor_backend_switch 事件",
    )
    p_ls.add_argument("--data-dir", default="data")
    p_ls.add_argument("--since", default=None)
    p_ls.add_argument("--limit", type=int, default=100)


# ---------------------------------------------------------------------------
# list 子命令实现
# ---------------------------------------------------------------------------


def _cli_ledger_list(argv: Sequence[str]) -> int:
    """``flipwarden ledger list`` CLI 入口。

    Returns:
        0=成功；1=参数或运行时错误。
    """
    parser = argparse.ArgumentParser(
        prog="flipwarden ledger list",
        description="按 captured_at 时间分页列出 ledger 节点",
    )
    parser.add_argument(
        "--data-dir", default="data", help="ledger 数据目录（默认 ./data）"
    )
    parser.add_argument(
        "--since", default=None, help="ISO 8601 下界（inclusive）"
    )
    parser.add_argument(
        "--until", default=None, help="ISO 8601 上界（exclusive）"
    )
    parser.add_argument(
        "--rule-version", default=None, help="仅返回指定规则版本的节点"
    )
    parser.add_argument(
        "--limit", type=int, default=100, help="单次返回上限（1..1000，默认 100）"
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")

    args = parser.parse_args(list(argv))

    if args.limit < 1 or args.limit > 1000:
        print(f"[error] --limit must be in [1, 1000], got {args.limit}", file=sys.stderr)
        return 1

    store = LedgerStore(data_dir=Path(args.data_dir))
    store.init_schema()
    try:
        nodes = store.list_nodes(
            since=args.since,
            until=args.until,
            limit=args.limit,
            rule_version_id=args.rule_version,
        )
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    if args.json:
        out = {
            "schema_version": "ledger_list/1",
            "data_dir": str(Path(args.data_dir).resolve()),
            "filters": {
                "since": args.since,
                "until": args.until,
                "rule_version_id": args.rule_version,
                "limit": args.limit,
            },
            "count": len(nodes),
            "nodes": [_node_to_dict(n) for n in nodes],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    # human-readable
    if not nodes:
        print(f"# ledger list · 0 节点（filters={_filter_summary(args)}）")
        return 0
    print(
        f"# ledger list · {len(nodes)} 节点（filters={_filter_summary(args)}）\n"
        f"# {'captured_at':<22} | {'id':<32} | {'verdict':<7} | "
        f"{'rule_version_id':<18} | sm3_node_hash"
    )
    print(f"# {'-'*22}-+-{'-'*32}-+-{'-'*7}-+-{'-'*18}-+-{'-'*16}")
    for n in nodes:
        sm3 = (n.sm3_node_hash or "")[:16]
        rule = (n.rule_version_id or "")[:18]
        print(
            f"  {n.captured_at:<22} | {n.id:<32} | {n.verdict:<7} | "
            f"{rule:<18} | {sm3}"
        )
    return 0


def _node_to_dict(node: Any) -> Dict[str, Any]:
    return {
        "id": node.id,
        "tiff_path": node.tiff_path,
        "operator_id": node.operator_id,
        "captured_at": node.captured_at,
        "quality_score_blur": node.quality_score_blur,
        "quality_score_corner": node.quality_score_corner,
        "quality_score_skew": node.quality_score_skew,
        "onnx_class_idx": node.onnx_class_idx,
        "copy_trace_class": node.copy_trace_class,
        "verdict": node.verdict,
        "sm3_node_hash": node.sm3_node_hash,
        "rule_version_id": node.rule_version_id,
        "merkle_root_after": node.merkle_root_after,
        "anchor_receipt_json": node.anchor_receipt_json,
        "created_at": node.created_at,
        "algo_used": node.algo_used,
    }


def _filter_summary(args: argparse.Namespace) -> str:
    parts = []
    if args.since:
        parts.append(f"since={args.since}")
    if args.until:
        parts.append(f"until={args.until}")
    if args.rule_version:
        parts.append(f"rule={args.rule_version}")
    parts.append(f"limit={args.limit}")
    return ", ".join(parts) if parts else "(none)"


# ---------------------------------------------------------------------------
# integrity-check 子命令实现
# ---------------------------------------------------------------------------


def _cli_ledger_integrity_check(argv: Sequence[str]) -> int:
    """``flipwarden ledger integrity-check`` CLI 入口。

    全量跑 ``verify_node_integrity`` + ``detect_tamper``；任一不一致立即报警并
    exit code 2（区别于一般错误 1）。

    Returns:
        0=全部一致；1=参数/运行时错误；2=检测到不一致。
    """
    parser = argparse.ArgumentParser(
        prog="flipwarden ledger integrity-check",
        description="跑全账本 SQLite ↔ JSON 双写一致性检查",
    )
    parser.add_argument(
        "--data-dir", default="data", help="ledger 数据目录（默认 ./data）"
    )
    parser.add_argument(
        "--since", default=None, help="ISO 8601 下界（inclusive）"
    )
    parser.add_argument(
        "--limit", type=int, default=1000, help="检查节点上限（1..1000）"
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")

    args = parser.parse_args(list(argv))

    if args.limit < 1 or args.limit > 1000:
        print(
            f"[error] --limit must be in [1, 1000], got {args.limit}",
            file=sys.stderr,
        )
        return 1

    store = LedgerStore(data_dir=Path(args.data_dir))
    store.init_schema()
    try:
        nodes = store.list_nodes(since=args.since, limit=args.limit)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    total = len(nodes)
    tampered_ids: List[str] = []
    missing_files: List[str] = []
    bad_field_match: List[Dict[str, Any]] = []
    for n in nodes:
        json_path = store.get_node_json_path(n.id)
        if json_path is None:
            tampered_ids.append(n.id)
            continue
        if not json_path.exists():
            missing_files.append(n.id)
            continue
        # 字段逐项对比
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            tampered_ids.append(n.id)
            continue
        for col in (
            "id",
            "tiff_path",
            "operator_id",
            "captured_at",
            "quality_score_blur",
            "quality_score_corner",
            "quality_score_skew",
            "onnx_class_idx",
            "copy_trace_class",
            "verdict",
            "sm3_node_hash",
            "rule_version_id",
            "merkle_root_after",
            "anchor_receipt_json",
            "created_at",
            "algo_used",
        ):
            if payload.get(col) != getattr(n, col):
                bad_field_match.append(
                    {"node_id": n.id, "field": col, "expected": getattr(n, col), "actual": payload.get(col)}
                )
                break  # 一次只报一个字段，避免噪音

    integrity_ok = (
        len(tampered_ids) == 0
        and len(missing_files) == 0
        and len(bad_field_match) == 0
    )

    if args.json:
        out = {
            "schema_version": "ledger_integrity_check/1",
            "data_dir": str(Path(args.data_dir).resolve()),
            "filters": {"since": args.since, "limit": args.limit},
            "checked_count": total,
            "tampered_ids": tampered_ids,
            "missing_files": missing_files,
            "bad_field_match": bad_field_match,
            "integrity_ok": integrity_ok,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if integrity_ok else 2

    # human-readable
    print(
        f"# ledger integrity-check · {total} 节点（filters=since={args.since or '(none)'}, limit={args.limit}）"
    )
    if integrity_ok:
        print(f"OK · 全部 {total} 节点 SQLite ↔ JSON 双写一致")
        return 0
    if tampered_ids:
        print(f"ALARM · {len(tampered_ids)} 个节点被篡改: {tampered_ids[:5]}{'...' if len(tampered_ids) > 5 else ''}")
    if missing_files:
        print(f"ALARM · {len(missing_files)} 个节点 JSON 文件缺失: {missing_files[:5]}{'...' if len(missing_files) > 5 else ''}")
    if bad_field_match:
        print(f"ALARM · {len(bad_field_match)} 个节点字段不一致:")
        for item in bad_field_match[:5]:
            print(f"  - node_id={item['node_id']} field={item['field']} expected={item['expected']!r} actual={item['actual']!r}")
    return 2


# ---------------------------------------------------------------------------
# 主 dispatch
# ---------------------------------------------------------------------------


def _cli_ledger_dispatch(args: argparse.Namespace) -> int:
    if args.ledger_cmd == "list":
        argv = ["--data-dir", args.data_dir]
        if args.since:
            argv += ["--since", args.since]
        if args.until:
            argv += ["--until", args.until]
        if args.rule_version:
            argv += ["--rule-version", args.rule_version]
        argv += ["--limit", str(args.limit)]
        if args.json:
            argv += ["--json"]
        return _cli_ledger_list(argv)
    if args.ledger_cmd == "integrity-check":
        argv = ["--data-dir", args.data_dir]
        if args.since:
            argv += ["--since", args.since]
        argv += ["--limit", str(args.limit)]
        if args.json:
            argv += ["--json"]
        return _cli_ledger_integrity_check(argv)
    if args.ledger_cmd == "anchor-switch":
        return _cli_anchor_switch_dispatch(args)
    print(f"[error] unknown ledger sub-command: {args.ledger_cmd}", file=sys.stderr)
    return 1


def _cli_anchor_switch_dispatch(args: argparse.Namespace) -> int:
    """``flipwarden ledger anchor-switch record|list`` dispatch。"""
    from .anchor_events import _cli_anchor_switch_list, _cli_anchor_switch_record

    if args.anchor_switch_cmd == "record":
        argv = ["--from", args.from_backend, "--to", args.to_backend]
        if args.reason:
            argv += ["--reason", args.reason]
        argv += ["--data-dir", args.data_dir]
        if getattr(args, "json", False):
            argv += ["--json"]
        return _cli_anchor_switch_record(argv)
    if args.anchor_switch_cmd == "list":
        argv = ["--data-dir", args.data_dir]
        if getattr(args, "since", None):
            argv += ["--since", args.since]
        argv += ["--limit", str(args.limit)]
        return _cli_anchor_switch_list(argv)
    print(
        f"[error] unknown anchor-switch sub-command: {args.anchor_switch_cmd}",
        file=sys.stderr,
    )
    return 1


__all__ = [
    "build_ledger_list_parser",
    "build_anchor_switch_parser",
    "_cli_ledger_dispatch",
    "_cli_anchor_switch_dispatch",
    "_cli_ledger_list",
    "_cli_ledger_integrity_check",
]
