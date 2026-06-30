"""双签核事件（task 12/37 · 信息科治理层第三块）。

设计要点
~~~~~~~~

- **双人复核**：必须由两位不同工号（信息科 A + 信息科 B）共同签核，禁止单人代签。
- **事件入链**：每次签核以 ``type='rule_signoff'`` 节点写入 ledger/，便于审计包
  （task 14）回放「谁在何时批了哪个阈值变更」。
- **diff 强制**：签核时必填 ``diff_ref``——可以是预先算好的 diff dict、也可以
  是字段级 jsonpatch。空 diff 被视为「无变更不需要签核」，直接报错。
- **CliCaller 字段**：签核事件可携带「变更人 + 双签核人 + 备注 + 时间戳」+ 完整
  diff + 变更版本号 + 旧版本号 + SM3 自校验 hash（对签核内容）。
- **回放**：``signoff_events(since=...)`` 列历史签核，便于 task 14 的 audit export。
- **零 LLM**：纯规则引擎 + SM3 hash，**不**调用任何外部 AI 服务。

CLI
~~~

::

    flipwarden rules signoff <new_yaml> --by <id_a> <id_b> --old <old_yaml> \\
        --note "B 类缺角 5%→8% 调整为更保守" [--data-dir PATH]

测试
~~~~

- ``tests/test_rules_signoff.py``：
  - 同一工号签核 → 报错；
  - 双人无 diff → 报错；
  - 双人 + diff → 成功，signoff event 写入 ledger；
  - 同一张 TIFF 跑两次：旧规则下 pass，新规则下 fail，verdict 漂移可见。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 错误类型
# ---------------------------------------------------------------------------


class SignoffError(ValueError):
    """双签核事件构造时参数非法（应拒绝而非静默成功）。"""


# ---------------------------------------------------------------------------
# 工号格式校验（宽松：数字/字母/_/.-，3–32 字符）
# ---------------------------------------------------------------------------

_OPERATOR_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{3,32}$")


def _validate_operator_id(oid: str, where: str) -> str:
    if not isinstance(oid, str) or not _OPERATOR_ID_RE.match(oid):
        raise SignoffError(
            f"{where} 工号非法（必须 ^[A-Za-z0-9._\\-]{{3,32}}$）：{oid!r}"
        )
    return oid


# ---------------------------------------------------------------------------
# 自校验 hash（签核事件内容 → 32 字节 hex 字符串）
# ---------------------------------------------------------------------------


def _signoff_self_hash(payload: Mapping[str, Any]) -> str:
    """对签核 payload 做 SM3 自校验 hash；签核内容被改 → hash 立即变。

    gmssl.sm3.sm3_hash 期望 list[int]（按字节），不要传 bytes。
    """
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")

    # 先尝试 SM3（合规主路径）
    try:
        from gmssl import sm3 as _sm3  # type: ignore

        return _sm3.sm3_hash(list(encoded))
    except Exception:
        import hashlib

        return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class SignoffEvent:
    """一次规则签核事件（写入 ledger 的契约）。

    Attributes
    ----------
    type : str
        固定 ``"rule_signoff"``；便于 ledger 查询与 export/audit 过滤。
    event_id : str
        唯一事件 id（UUID4 hex）。
    created_at : str
        ISO 8601 UTC 时间戳（含 'Z' 后缀）。
    rule_version_old / rule_version_new : str
        旧/新规则版本号。
    by_a / by_b : str
        双签核工号。
    note : str
        变更理由 / 备注。
    diff_jsonpatch : List[Dict[str, Any]]
        字段级差异（RFC 6902 jsonpatch）。
    ledger_node_id : Optional[str]
        对应写入 ledger 的节点 id（写入后回填）。
    self_hash : str
        签核内容自校验 hash（SM3 优先；fallback SHA-256）。
    """

    type: str
    event_id: str
    created_at: str
    rule_version_old: str
    rule_version_new: str
    by_a: str
    by_b: str
    note: str
    diff_jsonpatch: List[Dict[str, Any]] = field(default_factory=list)
    ledger_node_id: Optional[str] = None
    self_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 事件构造（不动 ledger）
# ---------------------------------------------------------------------------


def build_signoff_event(
    *,
    old_doc: Any,
    new_doc: Any,
    by_a: str,
    by_b: str,
    note: str,
    created_at: Optional[str] = None,
) -> SignoffEvent:
    """根据 old/new RulesDoc + 双签核人 + 备注构造一次签核事件。

    该函数**不会**自动写 ledger；调用方用 ``write_signoff_to_ledger`` 落盘。
    """
    by_a = _validate_operator_id(by_a, "by_a")
    by_b = _validate_operator_id(by_b, "by_b")
    if by_a == by_b:
        raise SignoffError(
            f"双签核必须由不同工号完成：A={by_a!r} == B={by_b!r}"
        )

    if not isinstance(note, str):
        raise SignoffError(f"note 必须是 str，实为 {type(note).__name__}")
    if not note.strip():
        raise SignoffError("note 不能为空")

    # 内部 import 避免循环
    from .config import RulesDoc, RulesConfigError
    from .diff import rules_diff

    if not isinstance(old_doc, RulesDoc) or not isinstance(new_doc, RulesDoc):
        raise SignoffError(
            f"old_doc/new_doc 必须是 RulesDoc，实为 {type(old_doc).__name__}/{type(new_doc).__name__}"
        )

    if old_doc.rule_version_id == new_doc.rule_version_id:
        log.warning(
            "signoff 时新旧规则版本号相同（%s）；仍允许写入，但会在 diff 里标 0 变更",
            old_doc.rule_version_id,
        )

    diff = rules_diff(old_doc, new_doc)
    diff_jsonpatch = list(diff.get("jsonpatch", []))

    if not diff_jsonpatch:
        raise SignoffError(
            f"old={old_doc.rule_version_id} 与 new={new_doc.rule_version_id} "
            "无字段差异，无需签核"
        )

    if created_at is None:
        import datetime as _dt

        created_at = (
            _dt.datetime.now(_dt.timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )

    import uuid as _uuid

    event = SignoffEvent(
        type="rule_signoff",
        event_id=_uuid.uuid4().hex,
        created_at=created_at,
        rule_version_old=old_doc.rule_version_id,
        rule_version_new=new_doc.rule_version_id,
        by_a=by_a,
        by_b=by_b,
        note=note,
        diff_jsonpatch=diff_jsonpatch,
        ledger_node_id=None,
        self_hash="",
    )
    event.self_hash = _signoff_self_hash(
        {
            "event_id": event.event_id,
            "created_at": event.created_at,
            "rule_version_old": event.rule_version_old,
            "rule_version_new": event.rule_version_new,
            "by_a": event.by_a,
            "by_b": event.by_b,
            "note": event.note,
            "diff_jsonpatch": event.diff_jsonpatch,
        }
    )
    return event


# ---------------------------------------------------------------------------
# 写入 ledger（governance 节点）
# ---------------------------------------------------------------------------


def write_signoff_to_ledger(
    event: SignoffEvent,
    *,
    data_dir: Path,
) -> Path:
    """把签核事件以 ``type='rule_signoff'`` 节点写入 ledger，返回 JSON 路径。

    节点 JSON 与 SQLite 表 schema 字段对齐；type 字段写入 rule_version_id
    旁注（**不**破坏 ledger 表主字段，因为表 schema 是固定的——我们用
    special filed ``tiff_path`` 写 ``rule_signoff:<new_version>`` 而
    ``sm3_node_hash`` 写 ``self_hash``）。

    返回: ``Path``（节点 JSON 落盘路径）。
    """
    from ..ledger.store import LedgerNodeRecord, LedgerStore, new_node_id

    store = LedgerStore(data_dir=data_dir)
    store.init_schema()

    node_id = new_node_id()
    now_ts = event.created_at

    # signoff 节点用 ``type`` 风格的伪 tiff_path 表达：
    # ``"rule_signoff://<new_version>"``；
    # verdict 固定 ``pass``（治理事件不是翻拍）。
    fake_tiff_path = f"rule_signoff://{event.rule_version_new}"

    # SM3 node hash 不再重算（签核事件自带 self_hash），写入 sm3_node_hash 字段
    # 保证 ledger 表 schema 完整。
    record = LedgerNodeRecord(
        id=node_id,
        tiff_path=fake_tiff_path,
        operator_id=f"{event.by_a}+{event.by_b}",
        captured_at=now_ts,
        quality_score_blur=None,
        quality_score_corner=None,
        quality_score_skew=None,
        onnx_class_idx=None,
        copy_trace_class=0,  # 治理事件而非翻拍，永远 0
        verdict="pass",
        sm3_node_hash=event.self_hash,
        rule_version_id=event.rule_version_new,
        merkle_root_after=None,  # 治理事件不参与翻拍批次 Merkle
        anchor_receipt_json=json.dumps(
            {
                "type": event.type,
                "event_id": event.event_id,
                "from_version": event.rule_version_old,
                "to_version": event.rule_version_new,
                "by_a": event.by_a,
                "by_b": event.by_b,
                "note": event.note,
                "diff_jsonpatch": event.diff_jsonpatch,
                "self_hash": event.self_hash,
                "created_at": event.created_at,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        created_at=now_ts,
        algo_used="sm3-or-sha256",
    )

    json_path = store.write_node(record)

    event.ledger_node_id = node_id
    log.info(
        "signoff event written: id=%s node_id=%s json=%s",
        event.event_id,
        node_id,
        json_path,
    )
    return json_path


# ---------------------------------------------------------------------------
# 查询
# ---------------------------------------------------------------------------


def list_signoff_events(
    data_dir: Path,
    *,
    since: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """从 ledger 列出签核事件；since 留 None 表示列出全部。"""
    from ..ledger.store import LedgerStore

    store = LedgerStore(data_dir=data_dir)
    store.init_schema()
    nodes = store.list_nodes(since=since, limit=limit)
    out: List[Dict[str, Any]] = []
    for n in nodes:
        if not n.tiff_path.startswith("rule_signoff://"):
            continue
        try:
            receipt = json.loads(n.anchor_receipt_json or "{}")
        except json.JSONDecodeError:
            continue
        out.append(
            {
                "event_id": receipt.get("event_id"),
                "created_at": n.created_at or n.captured_at,
                "from_version": receipt.get("from_version"),
                "to_version": receipt.get("to_version"),
                "by_a": receipt.get("by_a"),
                "by_b": receipt.get("by_b"),
                "note": receipt.get("note"),
                "diff_count": len(receipt.get("diff_jsonpatch", [])),
                "node_id": n.id,
                "self_hash": n.sm3_node_hash,
            }
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_rules_signoff(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="规则变更双签核（信息科 A + 信息科 B 工号必填）"
    )
    parser.add_argument("new_yaml", help="新规则 YAML 路径")
    parser.add_argument("--old", required=True, dest="old_yaml", help="旧规则 YAML 路径")
    parser.add_argument("--by", nargs=2, required=True, help="两位签核人工号（异人）")
    parser.add_argument("--note", required=True, help="变更理由 / 备注")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="ledger 数据目录（默认 ./data）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")

    args = parser.parse_args(argv)

    from .config import load_rules_doc

    try:
        old_doc = load_rules_doc(args.old_yaml)
        new_doc = load_rules_doc(args.new_yaml)
    except Exception as e:  # noqa: BLE001
        print(f"SIGNOFF_LOAD_FAIL: {e}", file=sys.stderr)
        return 2

    try:
        event = build_signoff_event(
            old_doc=old_doc,
            new_doc=new_doc,
            by_a=args.by[0],
            by_b=args.by[1],
            note=args.note,
        )
    except SignoffError as e:
        print(f"SIGNOFF_VALIDATE_FAIL: {e}", file=sys.stderr)
        return 2

    json_path = write_signoff_to_ledger(event, data_dir=Path(args.data_dir))

    if args.json:
        print(json.dumps({"event": event.to_dict(), "node_json": str(json_path)}, indent=2, ensure_ascii=False))
    else:
        print(
            f"signoff event_id={event.event_id} "
            f"{event.rule_version_old} → {event.rule_version_new} "
            f"by {event.by_a}+{event.by_b}"
        )
        print(f"  diff_count={len(event.diff_jsonpatch)} self_hash={event.self_hash[:16]}...")
        print(f"  ledger_node_id={event.ledger_node_id}")
        print(f"  node_json={json_path}")
    return 0


__all__ = [
    "SignoffError",
    "SignoffEvent",
    "build_signoff_event",
    "write_signoff_to_ledger",
    "list_signoff_events",
    "_cli_rules_signoff",
]
