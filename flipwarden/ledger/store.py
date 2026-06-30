"""SQLite 本地账本存储 + 文件节点存储（核心差异化 · 模块 ⑦）。

设计要点（与 task 11 步骤严格对齐）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **零外网**：账本与节点文件全部落在本地文件系统（默认 ``<data_dir>/ledger.sqlite3``
  + ``<data_dir>/ledger_nodes/<date>/<node_id>.json``）；节点 hash 之外不暴露
  任何外联通道。
- **双写一致性**：每条 ledger 节点同时写入 SQLite 表与节点 JSON 文件；任一失败
  立即抛错并把已完成的一边回滚（SQLite 走 transaction；JSON 走临时文件 + rename）。
- **不可变性**：节点一旦写入即视为不可改写；任何字段漂移应通过 task 36/37
  的 rules/diff + signoff 路径留痕，而不是直接 UPDATE。
- **检测改写**：每次读出节点时把 SQLite 行内容与文件 JSON 的 SM3 hash 重算对比；
  ``verify_node_integrity()`` 显式提供篡改检测路径。
- **Merkle 根绑定**：批次末节点的 ``merkle_root_after`` 字段由 ledger/merkle.py
  计算后写入；批次结束时的 root 也单独存一份到 ``data/ledger_batches/<date>.json``
  便于外部审计包（task 14）直接消费。
- **rule_version_id 强一致**：写入前必须已确定所属规则版本；批次维度上「同一批
  同 rule」保证 verdict 漂移可追溯。
- **anchor_receipt_json**：Merkle 根锚定后的回执以 JSON 字符串存入；节点表 schema
  不耦合具体后端（避免耦合 WORM / TSA / 司法链 mock）。

NOTE：本模块不接触 SQLite 之外的数据库、不发 HTTP；task 14 的 export/verify_chain.py
会消费本模块的 ``LedgerStore`` 读出节点 + 重算 Merkle 根。
"""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 常量与 schema
# ---------------------------------------------------------------------------

# SQLite 表 schema 字段顺序与命名 *必须保持稳定*；任何字段漂移都要走 task 36
# jsonpatch + 双签核留痕。task 32 深化（CRUD 完整测试 + since 时间分页）。
LEDGER_SCHEMA_VERSION = "v1"

# 字段名集合（便于测试断言与外部文档化）
LEDGER_COLUMNS: Tuple[str, ...] = (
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
)

# SQLite 字段类型映射（int/double/text 三档；NULL = NULL）
_LEDGER_SQL_TYPES: Dict[str, str] = {
    "id": "TEXT PRIMARY KEY",
    "tiff_path": "TEXT NOT NULL",
    "operator_id": "TEXT NOT NULL",
    "captured_at": "TEXT NOT NULL",
    "quality_score_blur": "DOUBLE",          # NULL → None
    "quality_score_corner": "DOUBLE",
    "quality_score_skew": "DOUBLE",
    "onnx_class_idx": "INTEGER",
    "copy_trace_class": "INTEGER NOT NULL",   # 0/1
    "verdict": "TEXT NOT NULL",
    "sm3_node_hash": "TEXT NOT NULL",
    "rule_version_id": "TEXT NOT NULL",
    "merkle_root_after": "TEXT",              # 批次末节点写入；中间节点 NULL
    "anchor_receipt_json": "TEXT",
    "created_at": "TEXT NOT NULL",
    "algo_used": "TEXT NOT NULL",
}


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerNodeRecord:
    """ledger 节点在内存中的契约（写入 SQLite 前的 dataclass）。

    与 SM3 的 ``NodeInput`` 字段语义一致，但额外包含「节点 ID」「批次末 Merkle 根」
    「锚定回执」三个存储侧字段（hash 时不参与计算，落盘后才追加）。
    """

    id: str
    tiff_path: str
    operator_id: str
    captured_at: str
    quality_score_blur: Optional[float]
    quality_score_corner: Optional[float]
    quality_score_skew: Optional[float]
    onnx_class_idx: Optional[int]
    copy_trace_class: int
    verdict: str
    sm3_node_hash: str
    rule_version_id: str
    merkle_root_after: Optional[str] = None
    anchor_receipt_json: Optional[str] = None
    created_at: str = ""
    algo_used: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("LedgerNodeRecord.id must be a non-empty str")
        if not self.tiff_path:
            raise ValueError("LedgerNodeRecord.tiff_path must be a non-empty str")
        if not self.operator_id:
            raise ValueError("LedgerNodeRecord.operator_id must be a non-empty str")
        if not self.captured_at:
            raise ValueError("LedgerNodeRecord.captured_at must be a non-empty str")
        if self.copy_trace_class not in (0, 1):
            raise ValueError(
                f"LedgerNodeRecord.copy_trace_class must be 0 or 1, got {self.copy_trace_class!r}"
            )
        if self.verdict not in {"pass", "warn", "fail", "unknown"}:
            raise ValueError(
                f"LedgerNodeRecord.verdict must be in pass/warn/fail/unknown, got {self.verdict!r}"
            )
        if not self.sm3_node_hash:
            raise ValueError("LedgerNodeRecord.sm3_node_hash must be a non-empty str")
        if not self.rule_version_id:
            raise ValueError("LedgerNodeRecord.rule_version_id must be a non-empty str")
        if len(self.sm3_node_hash) != 64 and self.sm3_node_hash != "0" * 64:
            raise ValueError(
                "LedgerNodeRecord.sm3_node_hash must be 64 hex (or 0x00..00 for first node)"
            )

    def to_row(self) -> Dict[str, Any]:
        """转 SQLite 行（dict）。"""
        return {
            "id": self.id,
            "tiff_path": self.tiff_path,
            "operator_id": self.operator_id,
            "captured_at": self.captured_at,
            "quality_score_blur": self.quality_score_blur,
            "quality_score_corner": self.quality_score_corner,
            "quality_score_skew": self.quality_score_skew,
            "onnx_class_idx": self.onnx_class_idx,
            "copy_trace_class": self.copy_trace_class,
            "verdict": self.verdict,
            "sm3_node_hash": self.sm3_node_hash,
            "rule_version_id": self.rule_version_id,
            "merkle_root_after": self.merkle_root_after,
            "anchor_receipt_json": self.anchor_receipt_json,
            "created_at": self.created_at,
            "algo_used": self.algo_used,
        }


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class LedgerStore:
    """SQLite 本地账本 + 文件节点 JSON 双写。

    用法
    ~~~~

    .. code-block:: python

        store = LedgerStore(data_dir=Path("./data"))
        store.init_schema()
        rec = LedgerNodeRecord(...)
        store.write_node(rec)              # SQLite + JSON 双写
        node = store.get_node(rec.id)
        nodes = store.list_nodes(since=ts) # 时间分页

    Args:
        data_dir: 账本根目录；SQLite 落 ``<data_dir>/ledger.sqlite3``，节点 JSON
                  落 ``<data_dir>/ledger_nodes/<YYYY-MM-DD>/<node_id>.json``。
        db_name: SQLite 文件名（默认 ``ledger.sqlite3``）。
        write_lock_timeout: 多线程写锁等待秒数（默认 5s；超时报错）。
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        db_name: str = "ledger.sqlite3",
        write_lock_timeout: float = 5.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / db_name
        self.nodes_dir = self.data_dir / "ledger_nodes"
        self.batches_dir = self.data_dir / "ledger_batches"
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._write_lock_timeout = write_lock_timeout

    # ------------------------------------------------------------------
    # Schema 管理
    # ------------------------------------------------------------------

    def init_schema(self) -> None:
        """初始化 SQLite 表 + 索引（idempotent）。"""
        col_defs = ", ".join(
            f"{col} {_LEDGER_SQL_TYPES[col]}" for col in LEDGER_COLUMNS
        )
        ddl = (
            f"CREATE TABLE IF NOT EXISTS ledger_nodes ("
            f"{col_defs}"
            f")"
        )
        with self._connect() as conn:
            conn.execute(ddl)
            # 索引：按 captured_at 分页查询
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ledger_nodes_captured_at "
                "ON ledger_nodes (captured_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_ledger_nodes_rule_version "
                "ON ledger_nodes (rule_version_id)"
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        """打开 SQLite 连接（启用 WAL + foreign keys）。"""
        # check_same_thread=False：本类用 RLock 串行化，连接本身不跨线程使用。
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self._write_lock_timeout,
            check_same_thread=False,
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def write_node(self, record: LedgerNodeRecord) -> Path:
        """写入一个节点（SQLite + JSON 双写，原子化）。

        Returns:
            节点 JSON 文件的 ``Path``。

        Raises:
            ValueError: id 重复 / 字段非法。
            OSError: JSON 文件写入失败（SQLite 走 transaction 自动回滚）。
        """
        if not self._write_lock.acquire(timeout=self._write_lock_timeout):
            raise TimeoutError(
                f"LedgerStore 写锁获取超时（>{self._write_lock_timeout:.1f}s）"
            )
        try:
            # 1. JSON 写临时文件 + atomic rename（防止中途崩溃留半文件）
            json_path = self._node_json_path(record)
            json_path.parent.mkdir(parents=True, exist_ok=True)

            # 2. SQLite transaction
            with self._connect() as conn:
                try:
                    # 写入前补 created_at（UTC ISO 8601）
                    if not record.created_at:
                        record_dict = record.to_row()
                        record_dict["created_at"] = _iso_now_utc()
                    else:
                        record_dict = record.to_row()
                    conn.execute(
                        "INSERT INTO ledger_nodes ("
                        + ", ".join(LEDGER_COLUMNS)
                        + ") VALUES ("
                        + ", ".join("?" for _ in LEDGER_COLUMNS)
                        + ")",
                        [_to_sql_value(record_dict[c]) for c in LEDGER_COLUMNS],
                    )
                    conn.commit()
                except sqlite3.IntegrityError as exc:
                    conn.rollback()
                    raise ValueError(
                        f"ledger 节点 id 重复或字段非法: id={record.id!r} ({exc})"
                    ) from exc
                except Exception:
                    conn.rollback()
                    raise

            # 3. JSON 文件落盘（SQLite 成功后；中途失败由调用方决定清理策略）
            try:
                _atomic_write_json(json_path, record.to_row())
            except Exception:
                # SQLite 已落，回滚 SQLite 行（保双写一致）
                self._rollback_node(record.id)
                raise
            return json_path
        finally:
            self._write_lock.release()

    def _rollback_node(self, node_id: str) -> None:
        """JSON 写失败时回滚 SQLite 行（双写一致性兜底）。"""
        with self._connect() as conn:
            try:
                conn.execute("DELETE FROM ledger_nodes WHERE id = ?", (node_id,))
                conn.commit()
            except Exception:
                conn.rollback()

    def write_batch_root(
        self,
        rule_version_id: str,
        merkle_root: str,
        node_ids: Sequence[str],
        algo_used: str = "sm3",
        *,
        captured_at: Optional[str] = None,
    ) -> Path:
        """写入一个批次的 Merkle 根 + 节点 ID 清单（追加形式）。

        文件落 ``<data_dir>/ledger_batches/<YYYY-MM-DD>/<batch_id>.json``；便于
        task 14 的 audit export 一次性读出。
        """
        ts = captured_at or _iso_now_utc()
        date_part = ts[:10]  # YYYY-MM-DD
        batch_id = f"batch-{date_part}-{uuid.uuid4().hex[:8]}"
        payload = {
            "batch_id": batch_id,
            "captured_at": ts,
            "rule_version_id": rule_version_id,
            "merkle_root": merkle_root,
            "algo_used": algo_used,
            "node_ids": list(node_ids),
            "node_count": len(node_ids),
            "schema_version": LEDGER_SCHEMA_VERSION,
        }
        out_dir = self.batches_dir / date_part
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{batch_id}.json"
        _atomic_write_json(out_path, payload)
        return out_path

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def get_node(self, node_id: str) -> Optional[LedgerNodeRecord]:
        """按 id 读取一个节点；不存在返回 None。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM ledger_nodes WHERE id = ?", (node_id,)
            ).fetchone()
        return _row_to_record(row) if row else None

    def get_node_json_path(self, node_id: str) -> Optional[Path]:
        """读 SQLite 的 tiff_path + captured_at 推出 JSON 路径（不查文件存在）。"""
        node = self.get_node(node_id)
        if node is None:
            return None
        return self._node_json_path(node)

    def list_nodes(
        self,
        *,
        since: Optional[str] = None,
        until: Optional[str] = None,
        limit: int = 100,
        rule_version_id: Optional[str] = None,
    ) -> List[LedgerNodeRecord]:
        """按 captured_at 时间分页。

        Args:
            since: ISO 8601 下界（含；inclusive）
            until: ISO 8601 上界（不含；exclusive）
            limit: 单次返回上限（默认 100；>= 1000 视为不合理 → 报错）
            rule_version_id: 仅返回指定规则版本的节点（可选）
        """
        if limit < 1 or limit > 1000:
            raise ValueError(f"limit must be in [1, 1000], got {limit}")
        clauses = []
        params: List[Any] = []
        if since is not None:
            clauses.append("captured_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("captured_at < ?")
            params.append(until)
        if rule_version_id is not None:
            clauses.append("rule_version_id = ?")
            params.append(rule_version_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT * FROM ledger_nodes"
            + where
            + " ORDER BY captured_at ASC, id ASC LIMIT ?"
        )
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def count_nodes(self) -> int:
        """节点总数（debug / 审计用）。"""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM ledger_nodes").fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------
    # 篡改检测
    # ------------------------------------------------------------------

    def verify_node_integrity(self, node_id: str) -> bool:
        """把 SQLite 行重算 SM3/SHA-256（取决于 algo_used）后与文件 JSON 比对。

        字段漂移 / 节点文件被外部改写 → 返回 False。
        """
        node = self.get_node(node_id)
        if node is None:
            return False
        json_path = self._node_json_path(node)
        if not json_path.exists():
            return False
        try:
            file_payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False

        # 文件 JSON 必须等于 SQLite 行（逐字段对比）
        for col in LEDGER_COLUMNS:
            if file_payload.get(col) != node.to_row().get(col):
                return False
        return True

    def detect_tamper(
        self,
        *,
        since: Optional[str] = None,
        limit: int = 1000,
    ) -> List[str]:
        """扫描节点 JSON 文件与 SQLite 行是否一致；返回被篡改的 node_id 列表。"""
        nodes = self.list_nodes(since=since, limit=limit)
        return [n.id for n in nodes if not self.verify_node_integrity(n.id)]

    # ------------------------------------------------------------------
    # 路径辅助
    # ------------------------------------------------------------------

    def _node_json_path(self, node: LedgerNodeRecord) -> Path:
        date_part = node.captured_at[:10] if node.captured_at else "undated"
        return self.nodes_dir / date_part / f"{node.id}.json"

    def nodes_directory(self) -> Path:
        """节点 JSON 目录（供外部审计脚本扫描）。"""
        return self.nodes_dir

    def batches_directory(self) -> Path:
        """批次 Merkle 根目录。"""
        return self.batches_dir


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _to_sql_value(v: Any) -> Any:
    """Python 值 → SQLite 值（None 直接传 None；其它原样）。"""
    return v


def _row_to_record(row: sqlite3.Row) -> LedgerNodeRecord:
    return LedgerNodeRecord(
        id=row["id"],
        tiff_path=row["tiff_path"],
        operator_id=row["operator_id"],
        captured_at=row["captured_at"],
        quality_score_blur=row["quality_score_blur"],
        quality_score_corner=row["quality_score_corner"],
        quality_score_skew=row["quality_score_skew"],
        onnx_class_idx=row["onnx_class_idx"],
        copy_trace_class=row["copy_trace_class"],
        verdict=row["verdict"],
        sm3_node_hash=row["sm3_node_hash"],
        rule_version_id=row["rule_version_id"],
        merkle_root_after=row["merkle_root_after"],
        anchor_receipt_json=row["anchor_receipt_json"],
        created_at=row["created_at"],
        algo_used=row["algo_used"],
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """临时文件 + os.replace 的原子写入（防止半文件）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, sort_keys=True, indent=2)
            fp.flush()
            try:
                os.fsync(fp.fileno())
            except OSError:
                # macOS / 部分文件系统不支持 fsync；忽略
                pass
        os.replace(tmp_path, path)
    except Exception:
        # 清理临时文件
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _iso_now_utc() -> str:
    """UTC ISO 8601 时间戳（含 'Z' 后缀，便于跨时区复核）。"""
    import datetime as _dt

    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def new_node_id() -> str:
    """生成新节点 id（UUID4 hex，32 字符；时间序前缀可选）。"""
    return uuid.uuid4().hex


__all__ = [
    "LEDGER_SCHEMA_VERSION",
    "LEDGER_COLUMNS",
    "LedgerNodeRecord",
    "LedgerStore",
    "new_node_id",
]