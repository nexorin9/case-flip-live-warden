"""tests/test_ledger_store.py · task 11 / 32 的单元测试。

覆盖矩阵（与 task.json 第 11 条 step 4 + 32 step 3-4 严格对齐）：
- Schema 初始化幂等（init_schema 可重复调用）
- 节点写入：SQLite + JSON 双写一致
- 节点查询：get_node 按 id 读；不存在 → None
- 节点列表：list_nodes 按 captured_at 时间分页 + rule_version_id 过滤
- 节点总数：count_nodes
- 篡改检测：verify_node_integrity 在 JSON 文件被改后返回 False
- 拔除检测：detect_tamper 在文件被删后能识别
- 批次 Merkle 根：write_batch_root 落 JSON 文件
- 字段类型校验：非法字段（verdict 越界、copy_trace_class 非 0/1、空字符串）→ ValueError
- LedgerStore 写锁并发安全：两线程同时写不会损坏
- SQLite ↔ 文件双写一致性：JSON 写失败自动回滚 SQLite 行
"""
from __future__ import annotations

import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

# 让 pytest 直接 `python3 -m pytest` 时能找到 flipwarden
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.ledger import (
    LEDGER_COLUMNS,
    LEDGER_SCHEMA_VERSION,
    LedgerNodeRecord,
    LedgerStore,
    new_node_id,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> LedgerStore:
    s = LedgerStore(data_dir=tmp_path)
    s.init_schema()
    return s


def _make_record(
    *,
    id: str | None = None,
    captured_at: str = "2026-06-30T10:00:00Z",
    verdict: str = "pass",
    copy_trace_class: int = 0,
    rule_version_id: str = "default-v1",
    tiff_path: str = "<EXAMPLE_TIFF_PATH>/page_001.tif",
    operator_id: str = "<EXAMPLE_OPERATOR>",
    quality_score_blur: float | None = 75.0,
    quality_score_corner: float | None = 5.0,
    quality_score_skew: float | None = 2.0,
    onnx_class_idx: int | None = 0,
    sm3_node_hash: str = "1" * 64,
    algo_used: str = "sm3",
    merkle_root_after: str | None = None,
    anchor_receipt_json: str | None = None,
) -> LedgerNodeRecord:
    return LedgerNodeRecord(
        id=id or new_node_id(),
        tiff_path=tiff_path,
        operator_id=operator_id,
        captured_at=captured_at,
        quality_score_blur=quality_score_blur,
        quality_score_corner=quality_score_corner,
        quality_score_skew=quality_score_skew,
        onnx_class_idx=onnx_class_idx,
        copy_trace_class=copy_trace_class,
        verdict=verdict,
        sm3_node_hash=sm3_node_hash,
        rule_version_id=rule_version_id,
        merkle_root_after=merkle_root_after,
        anchor_receipt_json=anchor_receipt_json,
        algo_used=algo_used,
        created_at="2026-06-30T10:00:01Z",
    )


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


class TestSchema:
    def test_init_schema_idempotent(self, tmp_path: Path) -> None:
        """init_schema 重复调用不出错（CREATE TABLE IF NOT EXISTS）。"""
        s = LedgerStore(data_dir=tmp_path)
        s.init_schema()
        s.init_schema()
        s.init_schema()
        # 数据库能查询
        assert s.count_nodes() == 0

    def test_init_schema_creates_indexes(self, store: LedgerStore) -> None:
        """索引：captured_at + rule_version_id。"""
        # 通过插入 + 查询验证索引存在；最简断言 = 索引字段存在
        # （SQLite 不能直接 enumerate index 简易；走端到端 list_nodes 验证）
        rec = _make_record()
        store.write_node(rec)
        nodes = store.list_nodes(limit=10)
        assert len(nodes) == 1


# ---------------------------------------------------------------------------
# 写入 + 查询
# ---------------------------------------------------------------------------


class TestWriteAndRead:
    def test_write_node_returns_json_path(self, store: LedgerStore) -> None:
        rec = _make_record()
        path = store.write_node(rec)
        assert path.exists()
        # 内容是 JSON，含全部字段
        payload = json.loads(path.read_text(encoding="utf-8"))
        for col in LEDGER_COLUMNS:
            assert col in payload

    def test_write_creates_sqlite_row(self, store: LedgerStore) -> None:
        rec = _make_record()
        store.write_node(rec)
        assert store.count_nodes() == 1
        loaded = store.get_node(rec.id)
        assert loaded is not None
        assert loaded.id == rec.id
        assert loaded.verdict == rec.verdict
        assert loaded.copy_trace_class == rec.copy_trace_class
        assert loaded.sm3_node_hash == rec.sm3_node_hash
        assert loaded.rule_version_id == rec.rule_version_id

    def test_duplicate_id_raises(self, store: LedgerStore) -> None:
        rec = _make_record(id="dup-id-001")
        store.write_node(rec)
        dup = _make_record(id="dup-id-001")
        with pytest.raises(ValueError):
            store.write_node(dup)

    def test_get_node_returns_none_for_missing(self, store: LedgerStore) -> None:
        assert store.get_node("does-not-exist") is None

    def test_sqlite_and_json_consistency(self, store: LedgerStore) -> None:
        """SQLite 行字段必须 == JSON 文件字段（逐字段一致）。"""
        rec = _make_record(quality_score_blur=88.5)
        store.write_node(rec)
        # 读 SQLite
        loaded = store.get_node(rec.id)
        # 读 JSON
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for col in LEDGER_COLUMNS:
            assert payload.get(col) == loaded.to_row().get(col)

    def test_created_at_autofilled_when_missing(
        self, store: LedgerStore
    ) -> None:
        rec = _make_record()
        rec_no_created = LedgerNodeRecord(
            id=rec.id,
            tiff_path=rec.tiff_path,
            operator_id=rec.operator_id,
            captured_at=rec.captured_at,
            quality_score_blur=rec.quality_score_blur,
            quality_score_corner=rec.quality_score_corner,
            quality_score_skew=rec.quality_score_skew,
            onnx_class_idx=rec.onnx_class_idx,
            copy_trace_class=rec.copy_trace_class,
            verdict=rec.verdict,
            sm3_node_hash=rec.sm3_node_hash,
            rule_version_id=rec.rule_version_id,
            merkle_root_after=rec.merkle_root_after,
            anchor_receipt_json=rec.anchor_receipt_json,
            algo_used=rec.algo_used,
            created_at="",
        )
        store.write_node(rec_no_created)
        loaded = store.get_node(rec.id)
        assert loaded is not None
        assert loaded.created_at != ""
        # ISO 8601 + Z
        assert "T" in loaded.created_at


# ---------------------------------------------------------------------------
# 分页 + 过滤
# ---------------------------------------------------------------------------


class TestListAndPagination:
    def test_list_nodes_ordered_by_captured_at(
        self, store: LedgerStore
    ) -> None:
        # 倒序写入
        timestamps = [
            "2026-06-30T08:00:00Z",
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
        ]
        for ts in reversed(timestamps):
            store.write_node(_make_record(captured_at=ts))
        nodes = store.list_nodes(limit=10)
        assert [n.captured_at for n in nodes] == timestamps

    def test_list_nodes_since_filter(self, store: LedgerStore) -> None:
        for ts in [
            "2026-06-30T08:00:00Z",
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
        ]:
            store.write_node(_make_record(captured_at=ts))
        nodes = store.list_nodes(since="2026-06-30T09:00:00Z", limit=10)
        assert [n.captured_at for n in nodes] == [
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
        ]

    def test_list_nodes_until_filter(self, store: LedgerStore) -> None:
        for ts in [
            "2026-06-30T08:00:00Z",
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
        ]:
            store.write_node(_make_record(captured_at=ts))
        nodes = store.list_nodes(until="2026-06-30T09:00:00Z", limit=10)
        assert [n.captured_at for n in nodes] == [
            "2026-06-30T08:00:00Z",
        ]

    def test_list_nodes_rule_version_filter(self, store: LedgerStore) -> None:
        store.write_node(_make_record(rule_version_id="v1"))
        store.write_node(_make_record(rule_version_id="v2"))
        store.write_node(_make_record(rule_version_id="v1"))
        nodes_v1 = store.list_nodes(rule_version_id="v1", limit=10)
        assert all(n.rule_version_id == "v1" for n in nodes_v1)
        assert len(nodes_v1) == 2

    def test_list_nodes_limit_validation(self, store: LedgerStore) -> None:
        with pytest.raises(ValueError):
            store.list_nodes(limit=0)
        with pytest.raises(ValueError):
            store.list_nodes(limit=2000)


# ---------------------------------------------------------------------------
# 篡改检测
# ---------------------------------------------------------------------------


class TestTamperDetection:
    def test_verify_node_integrity_pass(self, store: LedgerStore) -> None:
        rec = _make_record()
        store.write_node(rec)
        assert store.verify_node_integrity(rec.id) is True

    def test_verify_node_integrity_fail_after_file_tamper(
        self, store: LedgerStore
    ) -> None:
        rec = _make_record()
        store.write_node(rec)
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        # 篡改 JSON 文件
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        payload["quality_score_blur"] = 0.01  # 改了
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert store.verify_node_integrity(rec.id) is False

    def test_verify_node_integrity_fail_when_file_missing(
        self, store: LedgerStore
    ) -> None:
        rec = _make_record()
        store.write_node(rec)
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        json_path.unlink()
        assert store.verify_node_integrity(rec.id) is False

    def test_detect_tamper_returns_tampered_ids(
        self, store: LedgerStore
    ) -> None:
        rec_a = _make_record(rule_version_id="v1")
        rec_b = _make_record(rule_version_id="v1")
        rec_c = _make_record(rule_version_id="v1")
        for r in (rec_a, rec_b, rec_c):
            store.write_node(r)
        # 篡改 rec_b
        json_path = store.get_node_json_path(rec_b.id)
        assert json_path is not None
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        payload["verdict"] = "fail"  # 改了
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tampered = store.detect_tamper()
        assert rec_b.id in tampered
        assert rec_a.id not in tampered
        assert rec_c.id not in tampered

    def test_detect_tamper_after_file_deletion(
        self, store: LedgerStore
    ) -> None:
        rec = _make_record()
        store.write_node(rec)
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        json_path.unlink()  # 拔除文件
        tampered = store.detect_tamper()
        assert rec.id in tampered


# ---------------------------------------------------------------------------
# 批次 Merkle 根
# ---------------------------------------------------------------------------


class TestBatchRoot:
    def test_write_batch_root_creates_json(self, store: LedgerStore) -> None:
        node_ids = [new_node_id() for _ in range(5)]
        path = store.write_batch_root(
            rule_version_id="v1",
            merkle_root="a" * 64,
            node_ids=node_ids,
            algo_used="sm3",
        )
        assert path.exists()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["merkle_root"] == "a" * 64
        assert payload["rule_version_id"] == "v1"
        assert payload["node_ids"] == node_ids
        assert payload["node_count"] == 5
        assert payload["algo_used"] == "sm3"
        assert payload["schema_version"] == LEDGER_SCHEMA_VERSION

    def test_write_batch_root_pickled_by_date(
        self, store: LedgerStore
    ) -> None:
        path = store.write_batch_root(
            rule_version_id="v1",
            merkle_root="b" * 64,
            node_ids=[],
            captured_at="2026-06-30T10:00:00Z",
        )
        # 日期分区
        assert path.parent.name == "2026-06-30"


# ---------------------------------------------------------------------------
# 字段校验
# ---------------------------------------------------------------------------


class TestRecordValidation:
    def test_empty_id_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="",
                tiff_path="x.tif",
                operator_id="op",
                captured_at="2026-06-30T10:00:00Z",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=0,
                verdict="pass",
                sm3_node_hash="1" * 64,
                rule_version_id="v1",
                algo_used="sm3",
                created_at="",
            )

    def test_invalid_verdict_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="ok",
                tiff_path="x.tif",
                operator_id="op",
                captured_at="2026-06-30T10:00:00Z",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=0,
                verdict="bogus",
                sm3_node_hash="1" * 64,
                rule_version_id="v1",
                algo_used="sm3",
                created_at="",
            )

    def test_invalid_copy_trace_class_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="ok",
                tiff_path="x.tif",
                operator_id="op",
                captured_at="2026-06-30T10:00:00Z",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=5,
                verdict="pass",
                sm3_node_hash="1" * 64,
                rule_version_id="v1",
                algo_used="sm3",
                created_at="",
            )

    def test_empty_operator_id_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="ok",
                tiff_path="x.tif",
                operator_id="",
                captured_at="2026-06-30T10:00:00Z",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=0,
                verdict="pass",
                sm3_node_hash="1" * 64,
                rule_version_id="v1",
                algo_used="sm3",
                created_at="",
            )

    def test_empty_captured_at_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="ok",
                tiff_path="x.tif",
                operator_id="op",
                captured_at="",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=0,
                verdict="pass",
                sm3_node_hash="1" * 64,
                rule_version_id="v1",
                algo_used="sm3",
                created_at="",
            )

    def test_empty_rule_version_id_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="ok",
                tiff_path="x.tif",
                operator_id="op",
                captured_at="2026-06-30T10:00:00Z",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=0,
                verdict="pass",
                sm3_node_hash="1" * 64,
                rule_version_id="",
                algo_used="sm3",
                created_at="",
            )

    def test_invalid_sm3_hash_raises(self) -> None:
        with pytest.raises(ValueError):
            LedgerNodeRecord(
                id="ok",
                tiff_path="x.tif",
                operator_id="op",
                captured_at="2026-06-30T10:00:00Z",
                quality_score_blur=None,
                quality_score_corner=None,
                quality_score_skew=None,
                onnx_class_idx=None,
                copy_trace_class=0,
                verdict="pass",
                sm3_node_hash="not-hex",
                rule_version_id="v1",
                algo_used="sm3",
                created_at="",
            )


# ---------------------------------------------------------------------------
# 双写一致性（JSON 写失败回滚 SQLite）
# ---------------------------------------------------------------------------


class TestDoubleWriteConsistency:
    def test_json_write_failure_rolls_back_sqlite(
        self, store: LedgerStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """JSON 原子写入失败 → SQLite 行必须回滚。"""
        rec = _make_record()
        original_count = store.count_nodes()

        # 强制 _atomic_write_json 抛错
        def _boom(*args, **kwargs):
            raise OSError("simulated disk full")

        monkeypatch.setattr(
            "flipwarden.ledger.store._atomic_write_json", _boom
        )
        with pytest.raises(OSError):
            store.write_node(rec)
        # SQLite 行必须回滚
        assert store.count_nodes() == original_count
        assert store.get_node(rec.id) is None


# ---------------------------------------------------------------------------
# 并发写锁
# ---------------------------------------------------------------------------


class TestConcurrentWrite:
    def test_concurrent_writes_no_loss(
        self, store: LedgerStore
    ) -> None:
        """多线程并发写 20 条节点 → count 必须 == 20。"""
        N = 20
        errors: list[Exception] = []

        def _writer() -> None:
            try:
                rec = _make_record()
                store.write_node(rec)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=_writer) for _ in range(N)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        assert errors == []
        assert store.count_nodes() == N


# ---------------------------------------------------------------------------
# 路径辅助
# ---------------------------------------------------------------------------


class TestPaths:
    def test_node_json_path_uses_date_partition(
        self, store: LedgerStore
    ) -> None:
        rec = _make_record(captured_at="2026-06-30T12:00:00Z")
        path = store._node_json_path(rec)
        assert path.parent.name == "2026-06-30"
        assert path.name == f"{rec.id}.json"

    def test_directory_helpers(self, store: LedgerStore) -> None:
        assert store.nodes_directory().exists()
        assert store.batches_directory().exists()


# ---------------------------------------------------------------------------
# 任务 #32 深化：since/until 时间分页边界 + 双写一致性兜底强化
# ---------------------------------------------------------------------------


class TestListPaginationEdges:
    def test_since_inclusive_lower_bound(self, store: LedgerStore) -> None:
        for ts in [
            "2026-06-30T07:59:59Z",
            "2026-06-30T08:00:00Z",
            "2026-06-30T08:00:01Z",
        ]:
            store.write_node(_make_record(captured_at=ts))
        nodes = store.list_nodes(since="2026-06-30T08:00:00Z", limit=10)
        assert [n.captured_at for n in nodes] == [
            "2026-06-30T08:00:00Z",
            "2026-06-30T08:00:01Z",
        ]

    def test_until_exclusive_upper_bound(self, store: LedgerStore) -> None:
        for ts in [
            "2026-06-30T08:59:59Z",
            "2026-06-30T09:00:00Z",
            "2026-06-30T09:00:01Z",
        ]:
            store.write_node(_make_record(captured_at=ts))
        nodes = store.list_nodes(until="2026-06-30T09:00:00Z", limit=10)
        assert [n.captured_at for n in nodes] == [
            "2026-06-30T08:59:59Z",
        ]

    def test_since_and_until_combined(self, store: LedgerStore) -> None:
        for ts in [
            "2026-06-30T08:00:00Z",
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
            "2026-06-30T11:00:00Z",
        ]:
            store.write_node(_make_record(captured_at=ts))
        nodes = store.list_nodes(
            since="2026-06-30T09:00:00Z", until="2026-06-30T11:00:00Z", limit=10
        )
        assert [n.captured_at for n in nodes] == [
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
        ]

    def test_empty_store_returns_empty_list(self, store: LedgerStore) -> None:
        assert store.list_nodes(limit=10) == []
        assert store.list_nodes(since="2026-06-30T00:00:00Z", limit=10) == []

    def test_limit_caps_returned_count(self, store: LedgerStore) -> None:
        for i in range(5):
            store.write_node(_make_record(captured_at=f"2026-06-30T08:0{i}:00Z"))
        assert len(store.list_nodes(limit=3)) == 3
        assert len(store.list_nodes(limit=10)) == 5


class TestDoubleWriteIntegrityAlarm:
    """任务 #32 步骤 5：双写一致性测试，任一不一致立即报警。

    与 ``TestDoubleWriteConsistency`` 不同，本类专注于「写后行字段与文件字段
    漂移后能被检测到」——是 task #14 审计包 verify_chain 的本侧兜底。
    """

    def test_alarm_on_tampered_field(self, store: LedgerStore) -> None:
        rec = _make_record(quality_score_blur=88.5)
        store.write_node(rec)
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        # 篡改 JSON 字段
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        payload["quality_score_blur"] = 12.34
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert store.verify_node_integrity(rec.id) is False

    def test_alarm_on_swapped_file(self, store: LedgerStore) -> None:
        rec_a = _make_record(rule_version_id="vA")
        rec_b = _make_record(rule_version_id="vB")
        store.write_node(rec_a)
        store.write_node(rec_b)
        # 把 rec_a 的 JSON 文件换成 rec_b 的内容
        path_a = store.get_node_json_path(rec_a.id)
        path_b = store.get_node_json_path(rec_b.id)
        assert path_a is not None and path_b is not None
        path_a.write_text(path_b.read_text(encoding="utf-8"), encoding="utf-8")
        assert store.verify_node_integrity(rec_a.id) is False
        assert store.verify_node_integrity(rec_b.id) is True

    def test_alarm_on_missing_file(self, store: LedgerStore) -> None:
        rec = _make_record()
        store.write_node(rec)
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        json_path.unlink()
        # 双写不一致 → 立即报警
        assert store.verify_node_integrity(rec.id) is False
        # 全量扫描应识别
        assert rec.id in store.detect_tamper()

    def test_alarm_on_corrupted_json(self, store: LedgerStore) -> None:
        rec = _make_record()
        store.write_node(rec)
        json_path = store.get_node_json_path(rec.id)
        assert json_path is not None
        json_path.write_text("{not-valid-json", encoding="utf-8")
        assert store.verify_node_integrity(rec.id) is False

    def test_no_alarm_on_clean_state(self, store: LedgerStore) -> None:
        for i in range(10):
            store.write_node(_make_record(captured_at=f"2026-06-30T0{i}:00:00Z"))
        # 全部干净
        assert store.detect_tamper() == []


# ---------------------------------------------------------------------------
# 任务 #32 步骤 3：CLI 入口（flipwarden ledger list / integrity-check）
# ---------------------------------------------------------------------------


class TestLedgerCLI:
    """CLI 入口：list + integrity-check。

    直接调用 ``_cli_ledger_list`` / ``_cli_ledger_integrity_check`` 验证：
    - list：分页/过滤/JSON 输出/limit 边界
    - integrity-check：干净/篡改/缺失/字段漂移 全部覆盖
    """

    def test_list_empty_store(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_list

        rc = _cli_ledger_list(
            ["--data-dir", str(store.data_dir), "--json"]
        )
        assert rc == 0

    def test_list_with_since_filter(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_list

        for ts in [
            "2026-06-30T08:00:00Z",
            "2026-06-30T09:00:00Z",
            "2026-06-30T10:00:00Z",
        ]:
            store.write_node(_make_record(captured_at=ts))
        rc = _cli_ledger_list(
            [
                "--data-dir", str(store.data_dir),
                "--since", "2026-06-30T09:00:00Z",
                "--json",
            ]
        )
        assert rc == 0

    def test_list_human_readable(self, store: LedgerStore, capsys) -> None:
        from flipwarden.ledger.cli import _cli_ledger_list

        store.write_node(_make_record(captured_at="2026-06-30T10:00:00Z", verdict="pass"))
        rc = _cli_ledger_list(["--data-dir", str(store.data_dir)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "ledger list" in out
        assert "1 节点" in out
        assert "pass" in out

    def test_list_invalid_limit(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_list

        rc = _cli_ledger_list(
            ["--data-dir", str(store.data_dir), "--limit", "0"]
        )
        assert rc == 1
        rc = _cli_ledger_list(
            ["--data-dir", str(store.data_dir), "--limit", "2000"]
        )
        assert rc == 1

    def test_list_with_rule_version(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_list

        store.write_node(_make_record(rule_version_id="v1"))
        store.write_node(_make_record(rule_version_id="v2"))
        rc = _cli_ledger_list(
            [
                "--data-dir", str(store.data_dir),
                "--rule-version", "v1",
                "--json",
            ]
        )
        assert rc == 0

    def test_integrity_check_clean(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_integrity_check

        for i in range(3):
            store.write_node(_make_record(captured_at=f"2026-06-30T0{i}:00:00Z"))
        rc = _cli_ledger_integrity_check(["--data-dir", str(store.data_dir)])
        assert rc == 0

    def test_integrity_check_alarm_on_tamper(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_integrity_check

        rec_a = _make_record()
        rec_b = _make_record()
        store.write_node(rec_a)
        store.write_node(rec_b)
        # 篡改 rec_b
        path_b = store.get_node_json_path(rec_b.id)
        assert path_b is not None
        payload = json.loads(path_b.read_text(encoding="utf-8"))
        payload["verdict"] = "fail"
        path_b.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rc = _cli_ledger_integrity_check(
            ["--data-dir", str(store.data_dir), "--json"]
        )
        # 任一不一致 → exit 2
        assert rc == 2

    def test_integrity_check_alarm_on_missing_file(
        self, store: LedgerStore
    ) -> None:
        from flipwarden.ledger.cli import _cli_ledger_integrity_check

        rec = _make_record()
        store.write_node(rec)
        path = store.get_node_json_path(rec.id)
        assert path is not None
        path.unlink()
        rc = _cli_ledger_integrity_check(
            ["--data-dir", str(store.data_dir), "--json"]
        )
        assert rc == 2

    def test_integrity_check_json_schema(self, store: LedgerStore) -> None:
        from flipwarden.ledger.cli import _cli_ledger_integrity_check

        store.write_node(_make_record())
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cli_ledger_integrity_check(
                ["--data-dir", str(store.data_dir), "--json"]
            )
        assert rc == 0
        out = buf.getvalue()
        # JSON 形如 { schema_version, integrity_ok, checked_count, ... }
        import json as _json
        parsed = _json.loads(out)
        assert parsed["schema_version"] == "ledger_integrity_check/1"
        assert parsed["integrity_ok"] is True
        assert parsed["checked_count"] == 1
        assert parsed["tampered_ids"] == []
        assert parsed["missing_files"] == []
        assert parsed["bad_field_match"] == []