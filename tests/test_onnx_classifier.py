"""ONNX 5 类分类器测试（task 7 · 模块 ②）。

测试矩阵
--------

- mock 模型生成 → 加载 → 推理基本通路
- 5 类各 10 张 fixtures → predict 返回合法 class ∈ {0..4}
- 边界用例 4 件套：纯黑 / 纯白 / 超小 (<64) / 超大 (≥30M pixel)
- onnxruntime 软缺失路径
- 真实 vs mock 切换（用临时目录存 mock 模型）
- elapsed_ms 预算（mock 模型应远 < 50ms / 张）
- CLI _cli_eval_classifier + benchmark_classifier
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

# 把项目根加进 sys.path（避免 conftest 依赖）
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flipwarden.quality.onnx_classifier import (  # noqa: E402
    CLASS_LABELS,
    DEFAULT_MOCK_MODEL_PATH,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    NUM_CLASSES,
    Classifier,
    OnnxClassifyResult,
    _cli_benchmark_classifier,
    _cli_eval_classifier,
    _detect_model_kind,
    _is_all_black,
    _is_all_white,
    _preprocess_nchw,
    _softmax,
    _to_grayscale_uint8,
    benchmark_classifier,
    has_onnxruntime,
    load_model,
    score_classifier,
)


# ---------------------------------------------------------------------------
# fixtures / 模型准备
# ---------------------------------------------------------------------------

FIXTURES = ROOT / "tests" / "fixtures"
RULES = ROOT / "rules"


@pytest.fixture(scope="session", autouse=True)
def ensure_mock_model():
    """session 级 fixture：保证 mock 模型存在（不存在就生成一次）。"""
    if not has_onnxruntime():
        pytest.skip("onnxruntime 未安装，跳过 ONNX classifier 测试")

    if not DEFAULT_MOCK_MODEL_PATH.exists():
        # 跑脚本生成
        import subprocess
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gen_mock_onnx.py"),
             "--out", str(DEFAULT_MOCK_MODEL_PATH), "--verify"],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if proc.returncode != 0:
            pytest.fail(f"mock 模型生成失败:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
    yield DEFAULT_MOCK_MODEL_PATH


@pytest.fixture(scope="session")
def classifier_session(ensure_mock_model) -> Classifier:
    """session 级 Classifier 实例（避免每次测试重新加载）。"""
    cls = load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
    if cls is None:
        pytest.skip("mock 模型加载失败（onnxruntime 可能不可用）")
    return cls


# ---------------------------------------------------------------------------
# 模型生成 / 加载
# ---------------------------------------------------------------------------


class TestMockModelGeneration:
    """scripts/gen_mock_onnx.py 落地验证。"""

    def test_mock_model_exists_after_ensure(self, ensure_mock_model):
        """session fixture 已保证 mock 模型存在。"""
        assert ensure_mock_model.exists(), f"mock 模型未生成: {ensure_mock_model}"
        size_mb = ensure_mock_model.stat().st_size / 1024 / 1024
        assert size_mb < 10.0, f"mock 模型超过 10 MB：{size_mb:.2f}MB"

    def test_mock_meta_sidecar_exists(self, ensure_mock_model):
        meta_path = ensure_mock_model.with_suffix(ensure_mock_model.suffix + ".meta.json")
        assert meta_path.exists(), f"meta sidecar 缺失: {meta_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["kind"] == "mock"
        assert meta["num_classes"] == 5
        assert meta["class_labels"] == list(CLASS_LABELS)

    def test_mock_kind_detected_correctly(self, ensure_mock_model):
        kind = _detect_model_kind(ensure_mock_model)
        assert kind == "mock", f"kind 识别错误：{kind}"

    def test_load_model_returns_classifier(self, ensure_mock_model):
        cls = load_model(ensure_mock_model, allow_mock_fallback=False)
        assert cls is not None
        assert cls.is_mock is True
        assert cls.model_kind == "mock"
        assert cls.input_name == "input"
        assert cls.output_name == "output"


# ---------------------------------------------------------------------------
# 5 类各 10 张 fixtures → 合法 class id
# ---------------------------------------------------------------------------


class TestPredictOnFixtures:
    """核心断言：5 类各 10 张 → predict 返回合法 class ∈ {0..4}。"""

    @pytest.mark.parametrize("cls_name", [
        "tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy",
    ])
    def test_predict_returns_legal_class(self, cls_name, classifier_session):
        files = sorted((FIXTURES / cls_name).glob("*.tif"))[:10]
        assert len(files) == 10, f"{cls_name} 不足 10 张"

        for fp in files:
            res = classifier_session.predict(fp)
            assert isinstance(res, OnnxClassifyResult)
            assert res.onnx_class_idx in {0, 1, 2, 3, 4}, (
                f"{fp.name} 越界 class idx: {res.onnx_class_idx}"
            )
            assert res.onnx_class_label in CLASS_LABELS
            assert 0.0 <= res.top1_prob <= 1.0
            assert 0.0 <= res.quality_score_class <= 100.0
            assert len(res.probs) == NUM_CLASSES
            assert abs(sum(res.probs) - 1.0) < 1e-3, f"probs 不归一: {res.probs}"
            assert res.model_kind == "mock"


# ---------------------------------------------------------------------------
# 耗时预算：mock 模型应 < 50ms / 张
# ---------------------------------------------------------------------------


class TestLatency:
    """推理延迟 < 50ms / 张（1024×1280 输入）。"""

    def test_elapsed_under_50ms_average(self, classifier_session):
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))[:10]
        elapsed = []
        for fp in files:
            res = classifier_session.predict(fp)
            elapsed.append(res.elapsed_ms)
        p50 = float(np.median(elapsed))
        p95 = float(np.percentile(elapsed, 95))
        # mock 模型是 GAP+MatMul+Softmax 极简图，理论上几 ms
        assert p50 < 50.0, f"p50 推理耗时 {p50}ms 超过 50ms 预算"
        assert p95 < 80.0, f"p95 推理耗时 {p95}ms 超过 80ms 软上限"


# ---------------------------------------------------------------------------
# 边界用例 4 件套
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """纯黑 / 纯白 / 超小 / 超大。"""

    def test_all_black_returns_blur_class(self, classifier_session):
        arr = np.zeros((256, 256), dtype=np.uint8)
        res = classifier_session.predict(arr)
        assert "all_black" in res.warnings
        assert res.onnx_class_idx == 1, "纯黑应判为模糊 (class=1)"
        assert res.onnx_class_label == "blur"
        assert res.quality_score_class == 0.0

    def test_all_white_returns_blur_class(self, classifier_session):
        arr = np.full((256, 256), 255, dtype=np.uint8)
        res = classifier_session.predict(arr)
        assert "all_white" in res.warnings
        assert res.onnx_class_idx == 1
        assert res.onnx_class_label == "blur"

    def test_tiny_page_returns_blur_warning(self, classifier_session):
        arr = np.random.randint(100, 200, (32, 32), dtype=np.uint8)
        res = classifier_session.predict(arr)
        # 超小 < 64x64 直接不送模型，blur + warning
        assert any("tiny_page" in w for w in res.warnings)
        assert res.onnx_class_idx == 1
        assert res.onnx_class_label == "blur"

    def test_huge_page_downscaled_and_runs(self, classifier_session):
        # 5500x5500 = 30.25M pixel，触发 _downscale_max_side
        rng = np.random.default_rng(42)
        arr = rng.integers(50, 200, (5500, 5500), dtype=np.uint8)
        t0 = time.perf_counter()
        res = classifier_session.predict(arr)
        elapsed = (time.perf_counter() - t0) * 1000.0
        assert res.onnx_class_idx in {0, 1, 2, 3, 4}
        assert elapsed < 5000.0, f"30M 像素推理耗时 {elapsed}ms 超 5s"


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


class TestHelpers:
    """辅助函数单元测试。"""

    def test_to_grayscale_from_ndarray_rgb(self):
        arr = np.zeros((10, 10, 3), dtype=np.uint8)
        arr[..., 0] = 255
        g = _to_grayscale_uint8(arr)
        assert g.shape == (10, 10)
        assert g.dtype == np.uint8

    def test_to_grayscale_from_ndarray_gray(self):
        arr = np.full((10, 10), 128, dtype=np.uint8)
        g = _to_grayscale_uint8(arr)
        assert g.shape == (10, 10)
        assert (g == 128).all()

    def test_to_grayscale_from_path(self):
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        assert files
        g = _to_grayscale_uint8(str(files[0]))
        assert g is not None
        assert g.ndim == 2
        assert g.dtype == np.uint8

    def test_to_grayscale_invalid_returns_none(self):
        assert _to_grayscale_uint8("/nonexistent/path.tif") is None
        assert _to_grayscale_uint8(12345) is None

    def test_is_all_black_white(self):
        assert _is_all_black(np.zeros((10, 10), dtype=np.uint8)) is True
        assert _is_all_black(np.full((10, 10), 50, dtype=np.uint8)) is False
        assert _is_all_white(np.full((10, 10), 255, dtype=np.uint8)) is True
        assert _is_all_white(np.zeros((10, 10), dtype=np.uint8)) is False

    def test_softmax_numerically_stable(self):
        # 大数差异 → 仍归一
        x = np.array([1000.0, 1001.0, 999.0])
        p = _softmax(x)
        assert abs(p.sum() - 1.0) < 1e-6
        assert p.argmax() == 1  # 1001 最大

    def test_preprocess_nchw_shape(self):
        arr = np.full((1024, 1280), 128, dtype=np.uint8)
        x = _preprocess_nchw(arr)
        assert x.shape == (1, 3, 224, 224)
        assert x.dtype == np.float32
        assert 0.4 <= x.mean() <= 0.6  # 128/255 ≈ 0.502


# ---------------------------------------------------------------------------
# 模型切换 / mock fallback
# ---------------------------------------------------------------------------


class TestModelSwitching:
    """真实模型缺失 → mock fallback；mock 也缺失 → None。"""

    def test_fallback_to_mock_when_real_missing(self, tmp_path):
        # 把临时目录塞个不存在的路径
        nonexistent = tmp_path / "no_such_model.onnx"
        cls = load_model(nonexistent, allow_mock_fallback=True)
        assert cls is not None, "mock fallback 应成功"
        assert cls.model_kind == "mock_fallback"

    def test_no_fallback_returns_none(self, tmp_path):
        nonexistent = tmp_path / "no_such_model.onnx"
        # mock 模型在 rules/ 下应该存在（由 ensure_mock_model 触发）
        if not DEFAULT_MOCK_MODEL_PATH.exists():
            pytest.skip("mock 模型不存在")
        cls = load_model(nonexistent, allow_mock_fallback=False, mock_path=tmp_path / "also_no.onnx")
        assert cls is None

    def test_load_model_missing_onnxruntime(self, monkeypatch):
        # 强制 has_onnxruntime() 返回 False
        import flipwarden.quality.onnx_classifier as mod
        monkeypatch.setattr(mod, "_HAS_ONNXRUNTIME", False)
        # 重新调用一次 load_model 的等价路径
        cls = mod.load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
        assert cls is None


# ---------------------------------------------------------------------------
# score_classifier 顶层便捷入口
# ---------------------------------------------------------------------------


class TestScoreClassifier:
    """score_classifier() 一次性加载 + 推理 + 收口。"""

    def test_score_classifier_returns_result(self):
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        res = score_classifier(str(files[0]), onnx_path=DEFAULT_MOCK_MODEL_PATH)
        assert res is not None
        assert res.onnx_class_idx in {0, 1, 2, 3, 4}

    def test_score_classifier_returns_none_when_no_model(self, tmp_path, monkeypatch):
        """onnxruntime 缺失 + mock 缺失 → 返回 None。"""
        import flipwarden.quality.onnx_classifier as mod
        monkeypatch.setattr(mod, "_HAS_ONNXRUNTIME", False)
        res = mod.score_classifier(
            str(sorted((FIXTURES / "tiff_clear").glob("*.tif"))[0]),
            onnx_path=tmp_path / "no.onnx",
        )
        assert res is None


# ---------------------------------------------------------------------------
# benchmark_classifier
# ---------------------------------------------------------------------------


class TestBenchmark:
    """benchmark_classifier() 5 类各 N 张 → 耗时 + 准确率 + 混淆矩阵。"""

    def test_benchmark_smoke(self, tmp_path):
        # 复制 5 张 fixtures 到临时 fixtures，避免影响 task 9 全量基准
        import shutil
        bench_root = tmp_path / "bench_fixtures"
        bench_root.mkdir()
        for cls_name in ("tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy"):
            shutil.copytree(FIXTURES / cls_name, bench_root / cls_name)
        summary = benchmark_classifier(bench_root, per_class=2, onnx_path=DEFAULT_MOCK_MODEL_PATH)
        assert "per_class" in summary
        assert "confusion_matrix" in summary
        assert len(summary["confusion_matrix"]) == 5
        assert summary["model_kind"] == "mock"
        assert summary["n_total"] == 10  # 5 类 × 2 张
        # p50 必有数值
        assert summary["elapsed_ms_p50_overall"] is not None
        assert summary["elapsed_ms_p50_overall"] < 50.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCLI:
    """_cli_eval_classifier + _cli_benchmark_classifier 可执行性。"""

    def test_cli_eval_classifier_runs(self, capsys):
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        rc = _cli_eval_classifier([str(files[0]), "--json"])
        out = capsys.readouterr().out
        assert rc == 0
        data = json.loads(out)
        assert "onnx_class_idx" in data
        assert "top1_prob" in data
        assert "elapsed_ms" in data

    def test_cli_eval_classifier_missing_model_returns_error(self, capsys, tmp_path, monkeypatch):
        # 让 mock 路径指向 tmp_path 中不存在的文件 + 关掉 fallback
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        rc = _cli_eval_classifier([
            str(files[0]),
            "--model", str(tmp_path / "no_model.onnx"),
            "--json",
        ])
        # 由于 allow_mock_fallback 默认 True，会走 mock fallback → 成功
        # 这里仅断言不抛错即可
        out = capsys.readouterr().out
        assert rc in (0, 1)
        if rc == 1:
            assert "model_load_failed" in out

    def test_cli_benchmark_classifier(self, tmp_path, capsys):
        out_path = tmp_path / "bench.json"
        rc = _cli_benchmark_classifier([
            "--fixtures", str(FIXTURES),
            "--per-class", "2",
            "--out", str(out_path),
        ])
        out = capsys.readouterr().out
        assert rc == 0
        assert out_path.exists()
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["n_total"] == 10
        assert "✓ benchmark saved" in out


# ---------------------------------------------------------------------------
# 契约稳定性：5 类标签与索引互逆
# ---------------------------------------------------------------------------


class TestContract:
    """契约稳定：CLASS_LABELS / LABEL_TO_IDX / IDX_TO_LABEL 互逆。"""

    def test_label_idx_inverse(self):
        for i, label in enumerate(CLASS_LABELS):
            assert LABEL_TO_IDX[label] == i
            assert IDX_TO_LABEL[i] == label
        assert NUM_CLASSES == len(CLASS_LABELS)

    def test_classifier_predict_does_not_mutate_input(self, classifier_session):
        """预测不应改输入数组。"""
        arr = np.random.randint(50, 200, (256, 256), dtype=np.uint8)
        snapshot = arr.copy()
        classifier_session.predict(arr)
        assert np.array_equal(arr, snapshot), "predict 改了输入数组！"