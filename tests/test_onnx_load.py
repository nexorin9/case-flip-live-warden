"""ONNX 模型加载（task 25 · 模块 ②）专项测试。

本文件**只**关注 ``load_model`` 的契约与边界，**不**重复
``tests/test_onnx_classifier.py`` 已覆盖的 predict() 推理与基准。

测试矩阵
--------

A. scripts/gen_mock_onnx.py 生成器契约
   1. ``build_mock_graph`` 输出合法 ONNX 模型（onnx.checker.check_model 通过）
   2. 模型大小 < 10 MB（mock 实际 < 1 KB）
   3. 模型 size / input_shape / output_shape 与契约一致（1,3,224,224 → 1,5）
   4. 固定种子 → 输出可复现（同 seed → 同 weight hash）
   5. write_model 写 ONNX + .meta.json sidecar
   6. ``CLASS_LABELS`` 严格 5 类：clear/blur/corner/skew/copy

B. load_model() 主入口契约
   7. 加载 mock 模型 → 返回 Classifier 实例
   8. Classifier 暴露 input_name / output_name / model_path / model_kind /
      model_sha256_short 五个属性
   9. predict() 输出 shape = (1, 5) ∈ float32
   10. SHA-256 hash 与 .meta.json 中 weight_hash_sha256 不同字段但同源
   11. ONNX 缺失 + allow_mock_fallback=True → kind='mock_fallback'
   12. ONNX 缺失 + allow_mock_fallback=False → 返回 None
   13. onnxruntime 缺失 → load_model 返回 None（不抛错）

C. ledger model_load 留痕（task 25 核心差异化）
   14. ``record_model_load_from_classifier`` 写入 ledger
   15. ledger_node_id 回填 Classifier
   16. ``list_model_load_events`` 列出最近事件
   17. model_load 节点 tiff_path = "model_load://<sha256_short>"
   18. 同 SHA-256 二次加载 → 仍记录新事件（幂等按 event_id，不按 SHA）
   19. data_dir 不存在 → 自动创建
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

# 把项目根加进 sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gen_mock_onnx import (  # noqa: E402
    CLASS_LABELS as GEN_CLASS_LABELS,
    DEFAULT_SEED,
    NUM_CLASSES,
    build_mock_graph,
    write_model,
)
from flipwarden.quality.onnx_classifier import (  # noqa: E402
    CLASS_LABELS,
    DEFAULT_MOCK_MODEL_PATH,
    NUM_CLASSES as CLS_NUM_CLASSES,
    Classifier,
    OnnxClassifyResult,
    _sha256_short,
    has_onnxruntime,
    load_model,
)
from flipwarden.ledger.model_load import (  # noqa: E402
    ModelLoadEvent,
    build_model_load_event,
    list_model_load_events,
    record_model_load_from_classifier,
    write_model_load_to_ledger,
)

FIXTURES = ROOT / "tests" / "fixtures"
RULES = ROOT / "rules"


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ensure_mock_model() -> Path:
    """保证 mock 模型存在（不存在就生成）。"""
    if DEFAULT_MOCK_MODEL_PATH.exists():
        return DEFAULT_MOCK_MODEL_PATH

    if not has_onnxruntime():
        pytest.skip("onnxruntime 未安装，跳过 ONNX load_model 测试")

    import onnx

    model, meta = build_mock_graph(seed=DEFAULT_SEED)
    onnx.checker.check_model(model)
    write_model(model, DEFAULT_MOCK_MODEL_PATH, meta)
    return DEFAULT_MOCK_MODEL_PATH


@pytest.fixture(scope="module")
def classifier_instance(ensure_mock_model) -> Classifier:
    """session 级 Classifier 实例。"""
    cls = load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
    if cls is None:
        pytest.skip("mock 模型加载失败（onnxruntime 可能不可用）")
    return cls


# ---------------------------------------------------------------------------
# A. scripts/gen_mock_onnx.py 生成器契约
# ---------------------------------------------------------------------------


class TestMockGeneratorContract:
    """A1-A6: gen_mock_onnx 契约。"""

    def test_A1_build_legal_onnx(self, ensure_mock_model):
        """onnx.checker.check_model 必须通过。"""
        import onnx

        model, _meta = build_mock_graph(seed=DEFAULT_SEED)
        onnx.checker.check_model(model)  # 任何异常即 fail

    def test_A2_model_size_under_10mb(self, ensure_mock_model):
        """mock < 10 MB（实际 < 1 KB）。"""
        size_mb = ensure_mock_model.stat().st_size / 1024 / 1024
        assert size_mb < 10.0, f"mock 模型过大 {size_mb:.2f}MB"

    def test_A3_io_shape_contract(self, ensure_mock_model):
        """input=[1,3,224,224], output=[1,5]"""
        import onnx

        model, meta = build_mock_graph(seed=DEFAULT_SEED)
        assert meta["input_shape"] == [1, 3, 224, 224]
        assert meta["output_shape"] == [1, NUM_CLASSES]

        # 从 ONNX 模型本身也校验
        in_meta = model.graph.input[0]
        out_meta = model.graph.output[0]
        # dim 形如 ['N', 3, 224, 224]
        in_dims = [d.dim_value for d in in_meta.type.tensor_type.shape.dim]
        assert in_dims == [1, 3, 224, 224]
        out_dims = [d.dim_value for d in out_meta.type.tensor_type.shape.dim]
        assert out_dims == [1, NUM_CLASSES]

    def test_A4_seed_reproducibility(self):
        """同 seed → 同 weight hash。"""
        _, meta_a = build_mock_graph(seed=42)
        _, meta_b = build_mock_graph(seed=42)
        assert meta_a["weight_hash_sha256"] == meta_b["weight_hash_sha256"]

        _, meta_c = build_mock_graph(seed=43)
        assert meta_a["weight_hash_sha256"] != meta_c["weight_hash_sha256"]

    def test_A5_write_model_sidecar(self, tmp_path):
        """write_model 同时写 .onnx + .onnx.meta.json。"""
        model, meta = build_mock_graph(seed=DEFAULT_SEED)
        out = tmp_path / "mock_test.onnx"
        write_model(model, out, meta)
        assert out.exists()
        meta_path = out.with_suffix(out.suffix + ".meta.json")
        assert meta_path.exists()

        meta_loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta_loaded["kind"] == "mock"
        assert meta_loaded["num_classes"] == 5

    def test_A6_class_labels_strict(self):
        """5 类标签严格：clear/blur/corner/skew/copy。"""
        assert GEN_CLASS_LABELS == ("clear", "blur", "corner", "skew", "copy")
        assert NUM_CLASSES == 5
        assert CLASS_LABELS == GEN_CLASS_LABELS
        assert CLS_NUM_CLASSES == 5


# ---------------------------------------------------------------------------
# B. load_model() 主入口契约
# ---------------------------------------------------------------------------


class TestLoadModelContract:
    """B7-B13: load_model 接口契约。"""

    def test_B7_returns_classifier(self, classifier_instance):
        """load_model → Classifier。"""
        assert isinstance(classifier_instance, Classifier)
        assert classifier_instance.is_mock is True

    def test_B8_attributes_exposed(self, classifier_instance):
        """5 个属性齐全：input_name / output_name / model_path / model_kind / model_sha256_short。"""
        assert classifier_instance.input_name == "input"
        assert classifier_instance.output_name == "output"
        assert isinstance(classifier_instance.model_path, Path)
        assert classifier_instance.model_kind == "mock"
        # SHA-256 截 12 字符
        assert len(classifier_instance.model_sha256_short) == 12
        assert re.fullmatch(r"[0-9a-f]{12}", classifier_instance.model_sha256_short)

    def test_B9_predict_output_shape(self, classifier_instance):
        """predict → output shape (1, 5)。"""
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        assert files
        res = classifier_instance.predict(files[0])
        assert isinstance(res, OnnxClassifyResult)
        assert len(res.probs) == NUM_CLASSES
        assert abs(sum(res.probs) - 1.0) < 1e-3
        # model_sha256_short 已写入 result（task 25 留痕）
        assert res.model_sha256_short == classifier_instance.model_sha256_short
        assert res.model_path == str(classifier_instance.model_path)
        assert res.model_kind == "mock"

    def test_B10_sha256_consistency(self, classifier_instance, ensure_mock_model):
        """load_model 算的 SHA-256 与文件重新算一致。"""
        expected = hashlib.sha256(ensure_mock_model.read_bytes()).hexdigest()[:12]
        assert classifier_instance.model_sha256_short == expected

    def test_B11_fallback_when_missing(self, tmp_path):
        """目标路径不存在 + allow_mock_fallback=True → mock_fallback。"""
        if not has_onnxruntime():
            pytest.skip("onnxruntime 未安装")
        nonexistent = tmp_path / "no_model.onnx"
        cls = load_model(nonexistent, allow_mock_fallback=True)
        if cls is None:
            pytest.skip("mock fallback 不可用（默认 mock 模型未生成）")
        assert cls.model_kind == "mock_fallback"

    def test_B12_no_fallback_returns_none(self, tmp_path):
        """allow_mock_fallback=False → None。"""
        if not has_onnxruntime():
            pytest.skip("onnxruntime 未安装")
        nonexistent = tmp_path / "no_model.onnx"
        cls = load_model(
            nonexistent,
            allow_mock_fallback=False,
            mock_path=tmp_path / "also_no.onnx",
        )
        assert cls is None

    def test_B13_missing_onnxruntime(self, monkeypatch):
        """onnxruntime 不可用 → load_model 返回 None。"""
        if not has_onnxruntime():
            pytest.skip("onnxruntime 未安装")
        import flipwarden.quality.onnx_classifier as mod

        monkeypatch.setattr(mod, "_HAS_ONNXRUNTIME", False)
        cls = mod.load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
        assert cls is None


# ---------------------------------------------------------------------------
# C. ledger model_load 留痕（task 25 核心差异化）
# ---------------------------------------------------------------------------


class TestModelLoadLedger:
    """B14-B19: model_load 事件 ledger 留痕。"""

    def test_C14_record_model_load_to_ledger(
        self, classifier_instance, tmp_path, monkeypatch
    ):
        """record_model_load_from_classifier → 写入 ledger。"""
        # 强制 FLIPWARDEN_DATA_DIR 设为 tmp_path
        monkeypatch.setenv("FLIPWARDEN_DATA_DIR", str(tmp_path))

        json_path = record_model_load_from_classifier(classifier_instance)
        assert json_path is not None
        assert json_path.exists()

        # SQLite 表应有一行 model_load
        from flipwarden.ledger.store import LedgerStore

        store = LedgerStore(data_dir=tmp_path)
        store.init_schema()
        events = list_model_load_events(tmp_path)
        assert len(events) == 1
        e = events[0]
        assert e["model_sha256_short"] == classifier_instance.model_sha256_short
        assert e["model_kind"] == "mock"
        assert e["model_size_bytes"] == classifier_instance.model_path.stat().st_size

    def test_C15_ledger_node_id_in_event(self, classifier_instance, tmp_path, monkeypatch):
        """build_model_load_event 后 ledger_node_id 被回填。"""
        monkeypatch.setenv("FLIPWARDEN_DATA_DIR", str(tmp_path))

        event = build_model_load_event(
            model_path=classifier_instance.model_path,
            model_sha256_short=classifier_instance.model_sha256_short,
            model_kind=classifier_instance.kind,
            model_size_bytes=classifier_instance.model_path.stat().st_size,
        )
        assert event.ledger_node_id is None  # 写入前
        json_path = write_model_load_to_ledger(event, data_dir=tmp_path)
        assert json_path is not None
        assert event.ledger_node_id is not None
        assert len(event.self_hash) >= 32  # SM3/SHA-256 hex 长度

    def test_C16_list_model_load_events(self, classifier_instance, tmp_path, monkeypatch):
        """list_model_load_events 列出最近事件。"""
        monkeypatch.setenv("FLIPWARDEN_DATA_DIR", str(tmp_path))

        for i in range(3):
            event = build_model_load_event(
                model_path=classifier_instance.model_path,
                model_sha256_short=classifier_instance.model_sha256_short,
                model_kind=classifier_instance.kind,
                model_size_bytes=classifier_instance.model_path.stat().st_size,
            )
            write_model_load_to_ledger(event, data_dir=tmp_path)

        events = list_model_load_events(tmp_path)
        assert len(events) == 3
        for e in events:
            assert e["model_path"] == str(classifier_instance.model_path)
            assert e["model_kind"] == "mock"
            assert e["node_id"] is not None

    def test_C17_tiff_path_marker_format(
        self, classifier_instance, tmp_path, monkeypatch
    ):
        """model_load 节点 tiff_path = model_load://<sha256_short>。"""
        monkeypatch.setenv("FLIPWARDEN_DATA_DIR", str(tmp_path))

        json_path = record_model_load_from_classifier(classifier_instance)
        assert json_path is not None

        from flipwarden.ledger.store import LedgerStore

        store = LedgerStore(data_dir=tmp_path)
        store.init_schema()
        nodes = store.list_nodes(limit=10)
        assert len(nodes) >= 1
        # 找到 model_load 节点
        ml_nodes = [n for n in nodes if n.tiff_path.startswith("model_load://")]
        assert len(ml_nodes) == 1
        node = ml_nodes[0]
        assert node.tiff_path == f"model_load://{classifier_instance.model_sha256_short}"
        # verdict 固定 pass
        assert node.verdict == "pass"
        # operator_id 是 system loader
        assert node.operator_id == "system:onnx_loader"
        # rule_version_id 含 sha256_short
        assert node.rule_version_id == f"model_load:{classifier_instance.model_sha256_short}"

    def test_C18_idempotency_event_id(self, classifier_instance, tmp_path, monkeypatch):
        """同 SHA-256 二次加载 → 仍记录新事件（按 event_id 幂等，不按 SHA）。"""
        monkeypatch.setenv("FLIPWARDEN_DATA_DIR", str(tmp_path))

        e1 = build_model_load_event(
            model_path=classifier_instance.model_path,
            model_sha256_short=classifier_instance.model_sha256_short,
            model_kind=classifier_instance.kind,
            model_size_bytes=classifier_instance.model_path.stat().st_size,
        )
        e2 = build_model_load_event(
            model_path=classifier_instance.model_path,
            model_sha256_short=classifier_instance.model_sha256_short,
            model_kind=classifier_instance.kind,
            model_size_bytes=classifier_instance.model_path.stat().st_size,
        )
        # event_id 不同
        assert e1.event_id != e2.event_id
        write_model_load_to_ledger(e1, data_dir=tmp_path)
        write_model_load_to_ledger(e2, data_dir=tmp_path)
        events = list_model_load_events(tmp_path)
        assert len(events) == 2

    def test_C19_data_dir_created_automatically(self, classifier_instance, tmp_path):
        """data_dir 不存在 → 自动创建。"""
        data_dir = tmp_path / "auto_created_data"
        assert not data_dir.exists()

        json_path = record_model_load_from_classifier(
            classifier_instance, data_dir=data_dir
        )
        assert json_path is not None
        assert data_dir.exists()
        assert (data_dir / "ledger.sqlite3").exists()


# ---------------------------------------------------------------------------
# D. 契约稳定性：5 类标签与索引互逆
# ---------------------------------------------------------------------------


class TestContractStability:
    """契约稳定：CLASS_LABELS / NUM_CLASSES 与 gen_mock_onnx 一致。"""

    def test_class_labels_match_across_modules(self):
        """onnx_classifier / gen_mock_onnx 共享 5 类标签契约。"""
        assert CLASS_LABELS == GEN_CLASS_LABELS
        assert NUM_CLASSES == CLS_NUM_CLASSES == 5

    def test_sha256_short_helper(self, ensure_mock_model):
        """_sha256_short 截 12 字符 hex。"""
        s = _sha256_short(ensure_mock_model)
        assert len(s) == 12
        assert re.fullmatch(r"[0-9a-f]{12}", s)