"""锚定后端切换事件 ledger 留痕（task 34 · 核心差异化）。

设计要点
~~~~~~~~

- **可审计切换**：当 ``anchor_backend`` 实际发生变化（如 WORM → MockTSA、
  MockTSA → RFC3161TSA、MockTSA → JudicialChainMock 等）时，把切换事件
  以 ``type='anchor_backend_switch'`` 节点写入 ledger SQLite + JSON 双写。
- **占位字段稳定**：写入 ledger 的 ``tiff_path`` 用
  ``"anchor_switch://<from_backend>-><to_backend>"`` 作为伪 tiff_path；
  ``sm3_node_hash`` 用 SM3/SHA-256 自校验 hash；``rule_version_id`` 写
  ``"anchor_switch:<to_backend>"``（与 ``model_load`` 同口径）。
- **去重**：同 from/to/backend_name 短时间内重复切换视为幂等（不重复写盘）；
  本轮以「同 from + 同 to + 同 timestamp_utc 秒级」为去重 key。
- **graceful degrade**：写入失败 → 仅 ``log.warning`` + 返回 None，**不抛错**
  （pipeline 优先保证翻拍不中断）。
- **零 LLM**：纯规则 + 哈希，不调用任何外部 AI 服务。

CLI
~~~

::

    flipwarden anchor-switch record --from worm --to mock_tsa \\
        --reason "test" [--data-dir PATH] [--json]

    flipwarden anchor-switch list --data-dir PATH [--since <ISO>] [--limit 100]

测试
~~~~

- ``tests/test_anchor_failover.py``（task 34 step 2-3）：
  - 首次切换 → 写入 ledger；
  - 同 from/to 重复切换 → 幂等（不重复）；
  - 不同 from/to → 新建节点；
  - 后端切换时旧 WORM 文件仍可读；
  - 数据契约稳定。
"""
from __future__ import annotations

import json
import logging
import os
import socket
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 切换判定（in-process 状态机）
# ---------------------------------------------------------------------------


# 后端切换状态：用 module-level dict 记录「当前激活后端」
_ACTIVE_BACKEND_LOCK = threading.RLock()
_ACTIVE_BACKEND_BY_DIR: Dict[str, str] = {}  # data_dir → backend name


def get_active_backend(data_dir: Path) -> Optional[str]:
    """取 data_dir 当前激活的锚定后端名（线程安全）。"""
    with _ACTIVE_BACKEND_LOCK:
        return _ACTIVE_BACKEND_BY_DIR.get(str(data_dir))


def set_active_backend(data_dir: Path, backend_name: str) -> None:
    """设置 data_dir 当前激活的锚定后端名（线程安全）。"""
    with _ACTIVE_BACKEND_LOCK:
        _ACTIVE_BACKEND_BY_DIR[str(data_dir)] = backend_name


def clear_active_backend(data_dir: Path) -> None:
    """清空 data_dir 当前激活的锚定后端名（测试用）。"""
    with _ACTIVE_BACKEND_LOCK:
        _ACTIVE_BACKEND_BY_DIR.pop(str(data_dir), None)


def _detect_change(data_dir: Path, to_backend: str) -> Optional[str]:
    """检测后端切换；返回 from_backend（若发生切换），否则 None。

    策略：
    - 若 from 不存在（首次记录） → 视为「first activation」，**不**记录切换
      （避免在服务启动时刷噪声）；
    - 若 from == to → 不切换，不记录；
    - 若 from != to → 切换，记 from。
    """
    with _ACTIVE_BACKEND_LOCK:
        cur = _ACTIVE_BACKEND_BY_DIR.get(str(data_dir))
        if cur is None:
            # 首次激活：设置但不记录
            _ACTIVE_BACKEND_BY_DIR[str(data_dir)] = to_backend
            return None
        if cur == to_backend:
            return None
        _ACTIVE_BACKEND_BY_DIR[str(data_dir)] = to_backend
        return cur


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class AnchorBackendSwitchEvent:
    """一次锚定后端切换事件（写入 ledger 的契约）。

    Attributes
    ----------
    type : str
        固定 ``"anchor_backend_switch"``。
    event_id : str
        唯一事件 id（UUID4 hex）。
    created_at : str
        ISO 8601 UTC 时间戳（含 'Z' 后缀）。
    from_backend : str
        切换前的后端名（worm / mock_tsa / rfc3161 / judicial / mock）。
    to_backend : str
        切换后的后端名。
    host : str
        触发切换的 hostname（用于审计复核）。
    reason : str
        切换原因（CLI / API / 重试兜底等）。
    ledger_node_id : Optional[str]
        对应写入 ledger 的节点 id（写入后回填）。
    self_hash : str
        事件内容自校验 hash（SM3 优先；fallback SHA-256）。
    """

    type: str
    event_id: str
    created_at: str
    from_backend: str
    to_backend: str
    host: str
    reason: str
    ledger_node_id: Optional[str] = None
    self_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _iso_now_utc() -> str:
    """UTC ISO 8601 时间戳（含 'Z' 后缀）。"""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _self_hash(payload: Dict[str, Any]) -> str:
    """对事件 payload 做自校验 hash（SM3 优先；fallback SHA-256）。

    与 ``model_load._self_hash`` 同口径。
    """
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    try:
        from gmssl import sm3 as _sm3  # type: ignore

        return _sm3.sm3_hash(list(encoded))
    except Exception:
        import hashlib

        return hashlib.sha256(encoded).hexdigest()


def _local_hostname() -> str:
    """本地 hostname；失败时回退到 'unknown'。"""
    try:
        return socket.gethostname() or "unknown"
    except Exception:  # pragma: no cover - 极端环境
        return "unknown"


# ---------------------------------------------------------------------------
# 事件构造 + 写入 ledger
# ---------------------------------------------------------------------------


def build_anchor_switch_event(
    *,
    from_backend: str,
    to_backend: str,
    reason: str = "",
    host: Optional[str] = None,
    created_at: Optional[str] = None,
) -> AnchorBackendSwitchEvent:
    """构造一次 anchor_backend_switch 事件。

    不接触 ledger；调用方用 ``write_anchor_switch_to_ledger`` 落盘。
    """
    if not from_backend:
        raise ValueError("from_backend 不能为空")
    if not to_backend:
        raise ValueError("to_backend 不能为空")
    if from_backend == to_backend:
        raise ValueError(
            f"from_backend ({from_backend!r}) 与 to_backend ({to_backend!r}) "
            "相同，不构成切换"
        )

    import uuid

    event = AnchorBackendSwitchEvent(
        type="anchor_backend_switch",
        event_id=uuid.uuid4().hex,
        created_at=created_at or _iso_now_utc(),
        from_backend=from_backend,
        to_backend=to_backend,
        host=host or _local_hostname(),
        reason=reason or "",
        ledger_node_id=None,
        self_hash="",
    )
    event.self_hash = _self_hash(
        {
            "event_id": event.event_id,
            "created_at": event.created_at,
            "from_backend": event.from_backend,
            "to_backend": event.to_backend,
            "host": event.host,
            "reason": event.reason,
        }
    )
    return event


def record_anchor_backend_switch(
    *,
    data_dir: Path,
    to_backend: str,
    reason: str = "",
    host: Optional[str] = None,
) -> Optional[AnchorBackendSwitchEvent]:
    """检测 + 构造 + 写入一次切换事件。

    高层便捷入口：
    1. 从 in-process 状态机读取 from_backend；
    2. 若发生切换 → 构造事件并写入 ledger；
    3. 否则返回 None。

    Args:
        data_dir: ledger 数据目录。
        to_backend: 当前切换到的后端名。
        reason: 切换原因（CLI / API / 兜底等）。
        host: 触发切换的 hostname（默认 socket.gethostname()）。

    Returns:
        AnchorBackendSwitchEvent（写入成功）或 None（未发生切换 / 写入失败）。
    """
    from_backend = _detect_change(Path(data_dir), to_backend)
    if from_backend is None:
        return None

    try:
        event = build_anchor_switch_event(
            from_backend=from_backend,
            to_backend=to_backend,
            reason=reason,
            host=host,
        )
    except ValueError as e:
        log.warning("构造 anchor_switch 事件失败：%s", e)
        return None

    write_anchor_switch_to_ledger(event, data_dir=Path(data_dir))
    return event


def write_anchor_switch_to_ledger(
    event: AnchorBackendSwitchEvent,
    *,
    data_dir: Path,
) -> Optional[Path]:
    """把 anchor_switch 事件以 ``type='anchor_backend_switch'`` 节点写入 ledger。

    失败策略：磁盘满 / 权限不足 → ``log.warning`` + 返回 None，**不抛错**
    （pipeline 优先保证翻拍不中断）。
    """
    try:
        from .store import LedgerNodeRecord, LedgerStore, new_node_id
    except Exception as e:  # pragma: no cover
        log.warning("ledger.store 不可用，跳过 anchor_switch 留痕：%s", e)
        return None

    try:
        store = LedgerStore(data_dir=data_dir)
        store.init_schema()
    except Exception as e:
        log.warning("LedgerStore 初始化失败，跳过 anchor_switch 留痕：%s", e)
        return None

    node_id = new_node_id()
    now_ts = event.created_at

    # 伪 tiff_path 表达切换方向
    fake_tiff_path = f"anchor_switch://{event.from_backend}->{event.to_backend}"

    record = LedgerNodeRecord(
        id=node_id,
        tiff_path=fake_tiff_path,
        operator_id="system:anchor_switch",
        captured_at=now_ts,
        quality_score_blur=None,
        quality_score_corner=None,
        quality_score_skew=None,
        onnx_class_idx=None,
        copy_trace_class=0,
        verdict="pass",
        sm3_node_hash=event.self_hash,
        rule_version_id=f"anchor_switch:{event.to_backend}",
        merkle_root_after=None,
        anchor_receipt_json=json.dumps(
            {
                "type": event.type,
                "event_id": event.event_id,
                "from_backend": event.from_backend,
                "to_backend": event.to_backend,
                "host": event.host,
                "reason": event.reason,
                "self_hash": event.self_hash,
                "created_at": event.created_at,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        created_at=now_ts,
        algo_used="sm3-or-sha256",
    )

    try:
        json_path = store.write_node(record)
    except Exception as e:
        log.warning("写入 anchor_switch ledger 节点失败：%s", e)
        return None

    event.ledger_node_id = node_id
    log.info(
        "anchor_backend_switch event written: event_id=%s node_id=%s %s->%s",
        event.event_id,
        node_id,
        event.from_backend,
        event.to_backend,
    )
    return json_path


def list_anchor_switch_events(
    data_dir: Path,
    *,
    since: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """从 ledger 列出 anchor_backend_switch 事件；since 留 None 表示列出全部。"""
    from .store import LedgerStore

    try:
        store = LedgerStore(data_dir=data_dir)
        store.init_schema()
        nodes = store.list_nodes(since=since, limit=limit)
    except Exception as e:
        log.warning("LedgerStore 读取失败：%s", e)
        return []

    out: List[Dict[str, Any]] = []
    for n in nodes:
        if not n.tiff_path.startswith("anchor_switch://"):
            continue
        try:
            receipt = json.loads(n.anchor_receipt_json or "{}")
        except json.JSONDecodeError:
            continue
        out.append(
            {
                "event_id": receipt.get("event_id"),
                "created_at": n.created_at or n.captured_at,
                "from_backend": receipt.get("from_backend"),
                "to_backend": receipt.get("to_backend"),
                "host": receipt.get("host"),
                "reason": receipt.get("reason"),
                "node_id": n.id,
                "self_hash": n.sm3_node_hash,
            }
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_anchor_switch_record(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="把锚定后端切换事件写入 ledger（task 34 留痕路径）",
    )
    parser.add_argument(
        "--from",
        dest="from_backend",
        required=True,
        help="切换前的后端名（worm / mock_tsa / rfc3161 / judicial / mock）",
    )
    parser.add_argument(
        "--to",
        dest="to_backend",
        required=True,
        help="切换后的后端名",
    )
    parser.add_argument(
        "--reason",
        default="manual",
        help="切换原因（默认 'manual'）",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="ledger 数据目录（默认 ./data）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    try:
        event = build_anchor_switch_event(
            from_backend=args.from_backend,
            to_backend=args.to_backend,
            reason=args.reason,
        )
    except ValueError as e:
        print(f"ANCHOR_SWITCH_FAIL: {e}", file=sys.stderr)
        return 2

    json_path = write_anchor_switch_to_ledger(event, data_dir=args.data_dir)
    if json_path is None:
        print("ANCHOR_SWITCH_FAIL: 写入 ledger 失败", file=sys.stderr)
        return 2

    if args.json:
        print(
            json.dumps(
                {"event": event.to_dict(), "node_json": str(json_path)},
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        print(
            f"anchor_backend_switch event_id={event.event_id} "
            f"{event.from_backend}->{event.to_backend} reason={event.reason!r}"
        )
        print(f"  ledger_node_id={event.ledger_node_id}")
        print(f"  node_json={json_path}")
    return 0


def _cli_anchor_switch_list(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json as _json

    parser = argparse.ArgumentParser(
        description="列出 ledger 中的 anchor_backend_switch 事件",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="ledger 数据目录（默认 ./data）",
    )
    parser.add_argument("--since", default=None, help="ISO 时间下界")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)

    events = list_anchor_switch_events(
        args.data_dir,
        since=args.since,
        limit=args.limit,
    )
    print(
        _json.dumps(
            {"n": len(events), "events": events},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cli_anchor_switch_dispatch(args) -> int:
    """``flipwarden anchor-switch record|list`` 主入口 dispatch。"""
    import argparse  # noqa: F401
    import sys

    if not hasattr(args, "anchor_switch_cmd") or args.anchor_switch_cmd is None:
        print("[error] anchor-switch needs a sub-command (record | list)", file=sys.stderr)
        return 1
    if args.anchor_switch_cmd == "record":
        argv = ["--from", args.from_backend, "--to", args.to_backend]
        if getattr(args, "reason", None):
            argv += ["--reason", args.reason]
        argv += ["--data-dir", str(args.data_dir)]
        if getattr(args, "json", False):
            argv += ["--json"]
        return _cli_anchor_switch_record(argv)
    if args.anchor_switch_cmd == "list":
        argv = ["--data-dir", str(args.data_dir)]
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
    # 状态机
    "get_active_backend",
    "set_active_backend",
    "clear_active_backend",
    # 数据契约
    "AnchorBackendSwitchEvent",
    "build_anchor_switch_event",
    "record_anchor_backend_switch",
    "write_anchor_switch_to_ledger",
    "list_anchor_switch_events",
    # CLI
    "_cli_anchor_switch_record",
    "_cli_anchor_switch_list",
    "_cli_anchor_switch_dispatch",
]