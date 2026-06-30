"""ONNX 推理 5 类分类 + 边界用例（task 26 · 深化 task 7 · 模块 ②）。

测试矩阵
--------

A. predict() 接口契约（5 类各 10 张 fixtures）
   A1. 5 类各抽 10 张 → predict 返回 OnnxClassifyResult
   A2. 返回字段契约：onnx_class_idx ∈ {0..4} / onnx_class_label ∈ CLASS_LABELS
   A3. 概率和归一（sum(probs) ≈ 1.0）
   A4. 5 类各 10 张耗时分布 p50 / p95（mock < 50ms / 张）
   A5. 输入 1024×1280 → 单张推理 p95 < 80ms 软上限
   A6. predict 不修改入参 ndarray

B. 边界用例
   B1. 纯黑页 → onnx_class_idx == 1 (blur) + 'all_black' in warnings
   B2. 纯白页 → onnx_class_idx == 1 (blur) + 'all_white' in warnings
   B3. 超小 < 64×64 → Classifier.predict 返回结构化结果（含 tiny_page warning）
   B4. 超小 < 64×64 → score_classifier() 顶层返回 None（task 26 显式要求）
   B5. 超大 ≥ 30M pixel → downscale 后跑通，p95 < 5s
   B6. 解码失败（非法路径） → Classifier.predict 返回结构化结果（warnings 含 decode_failed）

C. warmup() 预热
   C1. 预热 3 次 → 返回 dict 含 elapsed_ms_per_run / mean / total
   C2. 预热后首次推理耗时 < 50ms（验证抖动被消除）
   C3. n_dummy_runs < 1 → 抛 ValueError
   C4. dummy_shape 非法 → 抛 ValueError
   C5. warmup_classifier() 便捷入口可用

D. score_classifier 顶层收口
   D1. 正常 TIFF → 返回 OnnxClassifyResult
   D2. 超小 < 64×64 → 返回 None（task 26 收口）
   D3. 加载失败 → 返回 None
   D4. return_none_on_tiny=False → 超小也返回结构化结果

E. 替换路径（task 26 末段强调「真实模型可替换，接口契约不变」）
   E1. 不同 onnx 路径可切换；predict 接口签名一致
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pytest

# 把项目根加进 sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flipwarden.quality.onnx_classifier import (  # noqa: E402
    CLASS_LABELS,
    DEFAULT_MOCK_MODEL_PATH,
    NUM_CLASSES,
    Classifier,
    OnnxClassifyResult,
    has_onnxruntime,
    load_model,
    score_classifier,
    warmup_classifier,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

FIXTURES = ROOT / "tests" / "fixtures"


@pytest.fixture(scope="module", autouse=True)
def ensure_mock_model():
    """module 级 fixture：保证 mock 模型存在。"""
    if not has_onnxruntime():
        pytest.skip("onnxruntime 未安装，跳过 ONNX inference 测试")
    if not DEFAULT_MOCK_MODEL_PATH.exists():
        import subprocess

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "gen_mock_onnx.py"),
                "--out",
                str(DEFAULT_MOCK_MODEL_PATH),
                "--verify",
            ],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        if proc.returncode != 0:
            pytest.fail(f"mock 模型生成失败:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
    yield DEFAULT_MOCK_MODEL_PATH


@pytest.fixture(scope="module")
def classifier_instance(ensure_mock_model) -> Classifier:
    """module 级 Classifier 实例（warmup 后复用，避免每次重新加载）。"""
    cls = load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
    if cls is None:
        pytest.skip("mock 模型加载失败")
    cls.warmup(n_dummy_runs=3)
    return cls


# ---------------------------------------------------------------------------
# A. predict() 接口契约（5 类各 10 张）
# ---------------------------------------------------------------------------


class TestPredictInterface:
    """A1–A6：predict() 接口契约。"""

    @pytest.mark.parametrize("cls_name", [
        "tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy",
    ])
    def test_A1_predict_returns_onnx_classify_result(self, cls_name, classifier_instance):
        """A1：5 类各 10 张 → predict 返回 OnnxClassifyResult。"""
        files = sorted((FIXTURES / cls_name).glob("*.tif"))[:10]
        assert len(files) == 10, f"{cls_name} 不足 10 张"

        for fp in files:
            res = classifier_instance.predict(fp)
            assert res is not None, f"{fp.name}: predict 应返回结构化结果"
            assert isinstance(res, OnnxClassifyResult)

    @pytest.mark.parametrize("cls_name", [
        "tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy",
    ])
    def test_A2_class_idx_in_legal_range(self, cls_name, classifier_instance):
        """A2：onnx_class_idx ∈ {0..4} + label ∈ CLASS_LABELS。"""
        files = sorted((FIXTURES / cls_name).glob("*.tif"))[:10]
        assert len(files) == 10

        for fp in files:
            res = classifier_instance.predict(fp)
            assert res.onnx_class_idx in {0, 1, 2, 3, 4}, (
                f"{fp.name}: 越界 class idx={res.onnx_class_idx}"
            )
            assert res.onnx_class_label in CLASS_LABELS

    @pytest.mark.parametrize("cls_name", [
        "tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy",
    ])
    def test_A3_probs_sum_to_one(self, cls_name, classifier_instance):
        """A3：softmax 后 sum(probs) ≈ 1.0。"""
        files = sorted((FIXTURES / cls_name).glob("*.tif"))[:10]
        for fp in files:
            res = classifier_instance.predict(fp)
            assert len(res.probs) == NUM_CLASSES
            assert abs(sum(res.probs) - 1.0) < 1e-3, (
                f"{fp.name}: probs 不归一 sum={sum(res.probs)}"
            )

    def test_A4_latency_under_50ms_p50(self, classifier_instance):
        """A4：mock 模型 5 类各抽 10 张 → p50 < 50ms / 张。"""
        elapsed: List[float] = []
        for cls_name in ("tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy"):
            files = sorted((FIXTURES / cls_name).glob("*.tif"))[:10]
            for fp in files:
                res = classifier_instance.predict(fp)
                if res is not None:
                    elapsed.append(res.elapsed_ms)
        assert len(elapsed) >= 50  # 5 类 × 10 张
        p50 = float(np.median(elapsed))
        p95 = float(np.percentile(elapsed, 95))
        assert p50 < 50.0, f"p50 {p50:.2f}ms 超 50ms 预算"
        assert p95 < 80.0, f"p95 {p95:.2f}ms 超 80ms 软上限"

    def test_A5_input_1024x1280_under_50ms(self, classifier_instance):
        """A5：1024×1280 输入 → 单张推理 p95 < 50ms 硬预算。"""
        rng = np.random.default_rng(2026)
        # 模拟实际翻拍尺寸
        sizes = [(1024, 1280), (1280, 1024), (1024, 1280), (1024, 1280)]
        elapsed: List[float] = []
        for h, w in sizes:
            arr = rng.integers(50, 200, (h, w), dtype=np.uint8)
            res = classifier_instance.predict(arr)
            assert res is not None
            elapsed.append(res.elapsed_ms)
        p95 = float(np.percentile(elapsed, 95))
        assert p95 < 50.0, f"1024×1280 p95 {p95:.2f}ms 超 50ms 预算"

    def test_A6_predict_does_not_mutate_input(self, classifier_instance):
        """A6：predict 不修改入参 ndarray。"""
        arr = np.random.randint(50, 200, (256, 256), dtype=np.uint8)
        snapshot = arr.copy()
        classifier_instance.predict(arr)
        assert np.array_equal(arr, snapshot), "predict 修改了输入数组"


# ---------------------------------------------------------------------------
# B. 边界用例
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """B1–B6：纯黑/纯白/超小/超大/解码失败。"""

    def test_B1_all_black_returns_blur(self, classifier_instance):
        """B1：纯黑页 → onnx_class_idx == 1 (blur) + 'all_black' in warnings。"""
        arr = np.zeros((256, 256), dtype=np.uint8)
        res = classifier_instance.predict(arr)
        assert res is not None
        assert "all_black" in res.warnings
        assert res.onnx_class_idx == 1
        assert res.onnx_class_label == "blur"
        assert res.quality_score_class == 0.0

    def test_B2_all_white_returns_blur(self, classifier_instance):
        """B2：纯白页 → onnx_class_idx == 1 (blur) + 'all_white' in warnings。"""
        arr = np.full((256, 256), 255, dtype=np.uint8)
        res = classifier_instance.predict(arr)
        assert res is not None
        assert "all_white" in res.warnings
        assert res.onnx_class_idx == 1
        assert res.onnx_class_label == "blur"
        assert res.quality_score_class == 0.0

    def test_B3_tiny_page_classifier_predict_returns_structured_result(self, classifier_instance):
        """B3：超小 < 64×64 → Classifier.predict 返回结构化结果（含 tiny_page warning）。

        task 26：score_classifier 顶层收口 None，但 Classifier.predict 本身保留
        结构化结果便于内部测试与 debug。
        """
        arr = np.random.randint(100, 200, (32, 32), dtype=np.uint8)
        res = classifier_instance.predict(arr)
        assert res is not None, "Classifier.predict 仍应返回结构化结果"
        assert any("tiny_page" in w for w in res.warnings)
        assert res.onnx_class_idx == 1
        assert res.onnx_class_label == "blur"

    def test_B4_tiny_page_score_classifier_returns_none(self, ensure_mock_model):
        """B4：超小 < 64×64 → score_classifier() 顶层返回 None（task 26 显式要求）。"""
        # score_classifier 内部 load + warmup 不复用 Classifier（每次新 load）
        # 但本测试仅关注「tiny_page → None」收口行为
        from flipwarden.quality.onnx_classifier import score_classifier
        arr = np.random.randint(100, 200, (32, 32), dtype=np.uint8)
        res = score_classifier(arr, onnx_path=DEFAULT_MOCK_MODEL_PATH)
        assert res is None, (
            "score_classifier 应在 tiny_page 时收口为 None "
            "(上层 verdict / ledger / API 把「图像太小」视为无法评估)"
        )

    def test_B5_huge_page_downscaled_and_runs(self, classifier_instance):
        """B5：超大 ≥ 30M pixel → downscale 后跑通。"""
        rng = np.random.default_rng(42)
        arr = rng.integers(50, 200, (5500, 5500), dtype=np.uint8)  # 30.25M pixel
        t0 = time.perf_counter()
        res = classifier_instance.predict(arr)
        elapsed = (time.perf_counter() - t0) * 1000.0
        assert res is not None
        assert res.onnx_class_idx in {0, 1, 2, 3, 4}
        assert elapsed < 5000.0, f"30M 像素推理耗时 {elapsed:.2f}ms 超 5s"

    def test_B6_decode_failed_returns_structured(self, classifier_instance):
        """B6：解码失败（非法路径）→ Classifier.predict 返回结构化结果（含 decode_failed warning）。"""
        res = classifier_instance.predict("/nonexistent/path_12345.tif")
        assert res is not None, "predict 不应返回 None（解码失败时仍返回结构化）"
        assert "decode_failed" in res.warnings
        # 默认 class=blur
        assert res.onnx_class_idx == 1


# ---------------------------------------------------------------------------
# C. warmup() 预热
# ---------------------------------------------------------------------------


class TestWarmup:
    """C1–C5：warmup() 预热 + 抖动消除。"""

    def test_C1_warmup_returns_dict(self, classifier_instance):
        """C1：warmup 3 次 → 返回 dict 含 elapsed_ms_per_run / mean / total。"""
        result = classifier_instance.warmup(n_dummy_runs=3)
        assert isinstance(result, dict)
        assert result["n_dummy_runs"] == 3
        assert len(result["elapsed_ms_per_run"]) == 3
        assert result["total_elapsed_ms"] is not None
        assert result["mean_elapsed_ms"] is not None
        assert all(t >= 0 for t in result["elapsed_ms_per_run"])
        assert result["model_kind"] == "mock"

    def test_C2_warmup_then_predict_stable(self, ensure_mock_model):
        """C2：warmup 后首次推理耗时 < 50ms（验证抖动被消除）。"""
        cls = load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
        if cls is None:
            pytest.skip("mock 模型加载失败")
        # 不预热，直接跑：可能较慢（cold start）
        cls.warmup(n_dummy_runs=3)
        # 预热后再推理 → 稳定
        rng = np.random.default_rng(7)
        arr = rng.integers(50, 200, (1024, 1280), dtype=np.uint8)
        first = cls.predict(arr)
        assert first is not None
        assert first.elapsed_ms < 50.0, (
            f"预热后首次推理 {first.elapsed_ms:.2f}ms 超 50ms（warmup 未生效？）"
        )

    def test_C3_warmup_invalid_n_raises(self, classifier_instance):
        """C3：n_dummy_runs < 1 → 抛 ValueError。"""
        with pytest.raises(ValueError, match="n_dummy_runs"):
            classifier_instance.warmup(n_dummy_runs=0)
        with pytest.raises(ValueError, match="n_dummy_runs"):
            classifier_instance.warmup(n_dummy_runs=-1)

    def test_C4_warmup_invalid_dummy_shape_raises(self, classifier_instance):
        """C4：dummy_shape 非法 → 抛 ValueError。"""
        with pytest.raises(ValueError, match="dummy_shape"):
            classifier_instance.warmup(n_dummy_runs=1, dummy_shape=(1,))  # 不是 2-tuple
        with pytest.raises(ValueError, match="dummy_shape"):
            classifier_instance.warmup(n_dummy_runs=1, dummy_shape=(0, 224))

    def test_C5_warmup_classifier_helper(self, ensure_mock_model):
        """C5：warmup_classifier() 便捷入口可用。"""
        result = warmup_classifier(
            DEFAULT_MOCK_MODEL_PATH, n_dummy_runs=2
        )
        assert result is not None
        assert result["n_dummy_runs"] == 2
        assert "mean_elapsed_ms" in result


# ---------------------------------------------------------------------------
# D. score_classifier 顶层收口
# ---------------------------------------------------------------------------


class TestScoreClassifierTopLevel:
    """D1–D4：score_classifier() 顶层收口行为。"""

    def test_D1_normal_tiff_returns_result(self):
        """D1：正常 TIFF → 返回 OnnxClassifyResult。"""
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        assert files
        res = score_classifier(
            str(files[0]), onnx_path=DEFAULT_MOCK_MODEL_PATH
        )
        assert res is not None
        assert isinstance(res, OnnxClassifyResult)
        assert res.onnx_class_idx in {0, 1, 2, 3, 4}

    def test_D2_tiny_tiff_top_level_returns_none(self):
        """D2：超小 → score_classifier() 返回 None（task 26 收口）。"""
        arr = np.random.randint(100, 200, (32, 32), dtype=np.uint8)
        res = score_classifier(
            arr, onnx_path=DEFAULT_MOCK_MODEL_PATH
        )
        assert res is None

    def test_D3_load_failure_returns_none(self, tmp_path, monkeypatch):
        """D3：加载失败 → 返回 None。"""
        import flipwarden.quality.onnx_classifier as mod
        monkeypatch.setattr(mod, "_HAS_ONNXRUNTIME", False)
        res = mod.score_classifier(
            str(sorted((FIXTURES / "tiff_clear").glob("*.tif"))[0]),
            onnx_path=tmp_path / "no.onnx",
        )
        assert res is None

    def test_D4_return_none_on_tiny_false_keeps_structured(self):
        """D4：return_none_on_tiny=False → 超小也返回结构化结果。"""
        arr = np.random.randint(100, 200, (32, 32), dtype=np.uint8)
        res = score_classifier(
            arr,
            onnx_path=DEFAULT_MOCK_MODEL_PATH,
            return_none_on_tiny=False,
        )
        assert res is not None
        assert any("tiny_page" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# E. 替换路径（接口契约稳定）
# ---------------------------------------------------------------------------


class TestModelSwapContract:
    """E1：不同 onnx 路径可切换，predict 接口签名一致。"""

    def test_E1_swap_classifier_keeps_predict_signature(self, ensure_mock_model):
        """E1：mock 模型路径切换不破坏 predict 接口契约。"""
        cls1 = load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
        assert cls1 is not None
        cls2 = load_model(DEFAULT_MOCK_MODEL_PATH, allow_mock_fallback=False)
        assert cls2 is not None
        # 同一张图两个实例预测签名一致
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        assert files
        r1 = cls1.predict(str(files[0]))
        r2 = cls2.predict(str(files[0]))
        assert isinstance(r1, OnnxClassifyResult)
        assert isinstance(r2, OnnxClassifyResult)
        # 关键字段类型一致
        for attr in ("onnx_class_idx", "onnx_class_label", "top1_prob",
                     "quality_score_class", "probs", "elapsed_ms", "warnings"):
            assert type(getattr(r1, attr)) == type(getattr(r2, attr))


# ---------------------------------------------------------------------------
# 契约稳定性回归：与 task 25 / test_onnx_classifier 共存
# ---------------------------------------------------------------------------


class TestContractStability:
    """与 task 25 / test_onnx_classifier 重复的契约稳定性回归。"""

    def test_class_labels_tuple(self):
        assert CLASS_LABELS == ("clear", "blur", "corner", "skew", "copy")
        assert NUM_CLASSES == 5

    def test_predict_returns_dataclass_with_to_dict(self, classifier_instance):
        """OnnxClassifyResult.to_dict() 可序列化（API 留痕需要）。"""
        files = sorted((FIXTURES / "tiff_clear").glob("*.tif"))
        res = classifier_instance.predict(str(files[0]))
        assert res is not None
        d = res.to_dict()
        # 字段全 JSON-friendly
        json.dumps(d, ensure_ascii=False)
        assert "onnx_class_idx" in d
        assert "elapsed_ms" in d
        assert "warnings" in d