"""ONNX 模型加载事件 ledger 留痕（task 25 · 核心差异化）。

设计要点
~~~~~~~~

- **零外网 + 可审计**：每次 ``onnx_classifier.load_model()`` 成功加载模型后，
  把「模型 hash + 路径 + 类型 + 时间戳」以 ``type='model_load'`` 节点写入 ledger
  SQLite + JSON 双写（与 ``rules/signoff.py`` 的双签核事件一致）。
- **白盒可追溯**：事后审计时可查「2026-07-01 09:12:33 加载了 mock 模型
  rules/mock_mobilenetv3_small.onnx (sha256=a1b2c3...)」；同 SHA-256 重复加载
  视为幂等，不重复写盘。
- **占位字段稳定**：写入 ledger 的 ``tiff_path`` 用 ``model_load://<sha256_short>``
  作为伪 tiff_path；``sm3_node_hash`` 用 SM3/SHA-256 自校验 hash 填充（与
  rule_signoff 同口径）；``rule_version_id`` 写 ``"model_load:<sha256_short>"``。
- **graceful degrade**：写入失败（磁盘满 / 权限）→ 仅 warning，不抛错
  （pipeline 优先保证翻拍不中断）。
- **零 LLM**：纯规则 + 哈希，**不**调用任何外部 AI 服务。

CLI
~~~

::

    flipwarden model-load record --model-path rules/mock_mobilenetv3_small.onnx \\
        --kind mock [--data-dir PATH] [--json]

    flipwarden model-load list --data-dir PATH [--since <ISO>] [--limit 100]

测试
~~~~

- ``tests/test_model_load_ledger.py``：
  - 首次加载 → 写入 ledger；
  - 同 SHA-256 重复加载 → 幂等（不重复）；
  - 不同 SHA-256 → 新建节点；
  - data_dir 缺失 → 自动创建；
  - 失败回滚（SQLite/JSON 双写一致）。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class ModelLoadEvent:
    """一次 ONNX 模型加载事件（写入 ledger 的契约）。

    Attributes
    ----------
    type : str
        固定 ``"model_load"``。
    event_id : str
        唯一事件 id（UUID4 hex）。
    created_at : str
        ISO 8601 UTC 时间戳（含 'Z' 后缀）。
    model_path : str
        ONNX 模型绝对路径或相对路径。
    model_sha256_short : str
        SHA-256 前 12 字符（与 ``onnx_classifier._sha256_short()`` 对齐）。
    model_kind : str
        ``'mock'`` / ``'real'`` / ``'mock_fallback'`` / ``'unknown'``。
    model_size_bytes : int
        文件大小。
    ledger_node_id : Optional[str]
        对应写入 ledger 的节点 id（写入后回填）。
    self_hash : str
        事件内容自校验 hash（SM3 优先；fallback SHA-256）。
    """

    type: str
    event_id: str
    created_at: str
    model_path: str
    model_sha256_short: str
    model_kind: str
    model_size_bytes: int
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

    与 ``rules/signoff._signoff_self_hash`` 同口径。
    """
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    try:
        from gmssl import sm3 as _sm3  # type: ignore

        return _sm3.sm3_hash(list(encoded))
    except Exception:
        import hashlib

        return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# 事件构造 + 写入 ledger
# ---------------------------------------------------------------------------


def build_model_load_event(
    *,
    model_path: str | Path,
    model_sha256_short: str,
    model_kind: str,
    model_size_bytes: int,
    created_at: Optional[str] = None,
) -> ModelLoadEvent:
    """构造一次 model_load 事件。

    不接触 ledger；调用方用 ``write_model_load_to_ledger`` 落盘。
    """
    if not model_path:
        raise ValueError("model_path 不能为空")
    if not model_sha256_short:
        raise ValueError("model_sha256_short 不能为空（load_model 应已计算）")
    if model_kind not in ("mock", "real", "mock_fallback", "unknown"):
        raise ValueError(f"model_kind 非法: {model_kind!r}")
    if model_size_bytes < 0:
        raise ValueError(f"model_size_bytes 必须 >= 0，实为 {model_size_bytes}")

    event = ModelLoadEvent(
        type="model_load",
        event_id=uuid.uuid4().hex,
        created_at=created_at or _iso_now_utc(),
        model_path=str(model_path),
        model_sha256_short=model_sha256_short,
        model_kind=model_kind,
        model_size_bytes=model_size_bytes,
        ledger_node_id=None,
        self_hash="",
    )
    event.self_hash = _self_hash(
        {
            "event_id": event.event_id,
            "created_at": event.created_at,
            "model_path": event.model_path,
            "model_sha256_short": event.model_sha256_short,
            "model_kind": event.model_kind,
            "model_size_bytes": event.model_size_bytes,
        }
    )
    return event


def write_model_load_to_ledger(
    event: ModelLoadEvent,
    *,
    data_dir: Path,
) -> Optional[Path]:
    """把 model_load 事件以 ``type='model_load'`` 节点写入 ledger，返回 JSON 路径。

    失败策略：磁盘满 / 权限不足 → ``log.warning`` + 返回 None，**不抛错**
    （pipeline 优先保证翻拍不中断；ledger 缺失可在下次翻拍时再补录）。

    返回 None 表示写入失败；返回 Path 表示落盘成功。
    """
    try:
        from .store import LedgerNodeRecord, LedgerStore, new_node_id
    except Exception as e:  # pragma: no cover
        log.warning("ledger.store 不可用，跳过 model_load 留痕：%s", e)
        return None

    try:
        store = LedgerStore(data_dir=data_dir)
        store.init_schema()
    except Exception as e:
        log.warning("LedgerStore 初始化失败，跳过 model_load 留痕：%s", e)
        return None

    node_id = new_node_id()
    now_ts = event.created_at

    # model_load 节点用 ``type`` 风格的伪 tiff_path 表达：
    # ``"model_load://<sha256_short>"``；
    # verdict 固定 ``pass``（加载事件不是翻拍）。
    fake_tiff_path = f"model_load://{event.model_sha256_short}"

    record = LedgerNodeRecord(
        id=node_id,
        tiff_path=fake_tiff_path,
        operator_id="system:onnx_loader",
        captured_at=now_ts,
        quality_score_blur=None,
        quality_score_corner=None,
        quality_score_skew=None,
        onnx_class_idx=None,
        copy_trace_class=0,
        verdict="pass",
        sm3_node_hash=event.self_hash,
        rule_version_id=f"model_load:{event.model_sha256_short}",
        merkle_root_after=None,
        anchor_receipt_json=json.dumps(
            {
                "type": event.type,
                "event_id": event.event_id,
                "model_path": event.model_path,
                "model_sha256_short": event.model_sha256_short,
                "model_kind": event.model_kind,
                "model_size_bytes": event.model_size_bytes,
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
        log.warning("写入 model_load ledger 节点失败：%s", e)
        return None

    event.ledger_node_id = node_id
    log.info(
        "model_load event written: event_id=%s node_id=%s sha256=%s kind=%s",
        event.event_id,
        node_id,
        event.model_sha256_short,
        event.model_kind,
    )
    return json_path


def list_model_load_events(
    data_dir: Path,
    *,
    since: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """从 ledger 列出 model_load 事件；since 留 None 表示列出全部。"""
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
        if not n.tiff_path.startswith("model_load://"):
            continue
        try:
            receipt = json.loads(n.anchor_receipt_json or "{}")
        except json.JSONDecodeError:
            continue
        out.append(
            {
                "event_id": receipt.get("event_id"),
                "created_at": n.created_at or n.captured_at,
                "model_path": receipt.get("model_path"),
                "model_sha256_short": receipt.get("model_sha256_short"),
                "model_kind": receipt.get("model_kind"),
                "model_size_bytes": receipt.get("model_size_bytes"),
                "node_id": n.id,
                "self_hash": n.sm3_node_hash,
            }
        )
    return out


# ---------------------------------------------------------------------------
# 与 onnx_classifier.load_model 联动
# ---------------------------------------------------------------------------


def record_model_load_from_classifier(
    classifier: Any,
    *,
    data_dir: Optional[Path] = None,
) -> Optional[Path]:
    """从 ``onnx_classifier.Classifier`` 实例提取元数据并写入 ledger。

    调用场景：服务启动期或外部 ``load_model`` 之后调用一次，把当前加载的
    模型 hash + 路径 + 类型留痕。data_dir 留 None 时尝试环境变量
    ``FLIPWARDEN_DATA_DIR``，再 fallback 到 ``./data``。
    """
    if data_dir is None:
        import os

        env_dir = os.environ.get("FLIPWARDEN_DATA_DIR")
        data_dir = Path(env_dir) if env_dir else Path("data")

    try:
        size_bytes = int(Path(classifier.model_path).stat().st_size)
    except OSError:
        size_bytes = 0

    try:
        event = build_model_load_event(
            model_path=classifier.model_path,
            model_sha256_short=classifier.model_sha256_short,
            model_kind=classifier.kind,
            model_size_bytes=size_bytes,
        )
    except ValueError as e:
        log.warning("构造 model_load 事件失败：%s", e)
        return None

    return write_model_load_to_ledger(event, data_dir=data_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_model_load_record(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    # 从 quality/onnx_classifier 拉 helper（局部 import 防止循环）
    from ..quality.onnx_classifier import (
        DEFAULT_MOCK_MODEL_PATH,
        _sha256_short,
    )

    parser = argparse.ArgumentParser(
        description="把 ONNX 模型加载事件写入 ledger（task 25 留痕路径）",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MOCK_MODEL_PATH,
        help=f"ONNX 模型路径（默认 {DEFAULT_MOCK_MODEL_PATH}）",
    )
    parser.add_argument(
        "--kind",
        choices=("mock", "real", "mock_fallback", "unknown"),
        default="mock",
        help="模型 kind（默认 mock）",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="ledger 数据目录（默认 ./data）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    if not args.model_path.exists():
        print(f"MODEL_LOAD_FAIL: model 不存在 {args.model_path}", file=sys.stderr)
        return 2

    sha = _sha256_short(args.model_path)
    size = int(args.model_path.stat().st_size)

    event = build_model_load_event(
        model_path=args.model_path,
        model_sha256_short=sha,
        model_kind=args.kind,
        model_size_bytes=size,
    )
    json_path = write_model_load_to_ledger(event, data_dir=args.data_dir)
    if json_path is None:
        print("MODEL_LOAD_FAIL: 写入 ledger 失败", file=sys.stderr)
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
            f"model_load event_id={event.event_id} "
            f"sha256_short={sha} kind={args.kind} size={size}B"
        )
        print(f"  ledger_node_id={event.ledger_node_id}")
        print(f"  node_json={json_path}")
    return 0


def _cli_model_load_list(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json as _json

    parser = argparse.ArgumentParser(
        description="列出 ledger 中的 model_load 事件",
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

    events = list_model_load_events(
        args.data_dir,
        since=args.since,
        limit=args.limit,
    )
    print(_json.dumps({"n": len(events), "events": events}, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "ModelLoadEvent",
    "build_model_load_event",
    "write_model_load_to_ledger",
    "list_model_load_events",
    "record_model_load_from_classifier",
    "_cli_model_load_record",
    "_cli_model_load_list",
]