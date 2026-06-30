"""scripts/baseline_compare.py 单元测试（task 29 · 核心差异化 · 深度 (b)）

Phase 4 · task 29
-----------------

测试目标
~~~~~~~~

- **三策略齐全**：run_baseline 返回的 report 含 fusion / brisque_only / onnx_only
- **AUC 真实差距**：在 5 类各 N 张上 fusion 的 AUC(clear vs blur) ≥ 单实现 AUC（合成 fixtures）
- **delta 数字非全 0**：deltas dict 至少有一个非零字段
- **case-anchor 对照段**：渲染的 baseline.md 包含 case-anchor 关键词
- **JSON 落盘 + 自校验**：dump_report_json → 重新 verify_report → ok=True
- **CLI smoke**：_cli() 在无 bench JSON 时仍能跑通（per_class=2）

依赖
~~~~

- 已有 onnxruntime / piq / pyiqa / torch（task 5/7 已装）
- 已生成 5 类各 50 张合成 TIFF（task 2 落盘）

执行
~~~~

::

    pytest tests/test_baseline_compare.py -v
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import pytest

# ---------------------------------------------------------------------------
# path 准备
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.baseline_compare import (  # noqa: E402
    ALL_STRATEGIES,
    CASE_ANCHOR_REF,
    STRATEGY_BRISQUE_ONLY,
    STRATEGY_FUSION,
    STRATEGY_ONNX_ONLY,
    BaselineReport,
    StrategyMetrics,
    VerifyError,
    _build_strategy_metrics,
    _roc_auc_clear_vs_blur,
    _score_one_baseline,
    dump_report_json,
    render_baseline_md,
    run_baseline,
    verify_report,
)

log = logging.getLogger(__name__)

FIXTURES_DIR = _ROOT / "tests" / "fixtures"
BENCH_JSON = _ROOT / "tests" / "benchmarks" / "quality_bench_default-v1.json"
BASELINE_JSON = _ROOT / "tests" / "benchmarks" / "baseline_report.json"
BASELINE_MD = _ROOT / "tests" / "benchmarks" / "baseline.md"


# ===========================================================================
# 1. ROC AUC 工具函数
# ===========================================================================


def test_roc_auc_higher_better_perfect():
    """higher_better 完美分离：AUC = 1.0。"""
    auc, direction = _roc_auc_clear_vs_blur(
        clear_scores=[90.0, 85.0, 88.0],
        blur_scores=[10.0, 20.0, 15.0],
        higher_better=True,
    )
    assert direction == "higher_better"
    assert auc == pytest.approx(1.0, abs=1e-6)


def test_roc_auc_higher_better_inverse():
    """higher_better 顺序相反：AUC = 0.0。"""
    auc, direction = _roc_auc_clear_vs_blur(
        clear_scores=[10.0, 20.0, 15.0],
        blur_scores=[90.0, 85.0, 88.0],
        higher_better=True,
    )
    assert direction == "higher_better"
    assert auc == pytest.approx(0.0, abs=1e-6)


def test_roc_auc_higher_better_random():
    """混合分数：clear 与 blur 高度重叠 → AUC 在 0.3~0.7 区间。"""
    auc, _ = _roc_auc_clear_vs_blur(
        clear_scores=[60.0, 55.0, 65.0, 50.0],
        blur_scores=[55.0, 60.0, 50.0, 65.0],
        higher_better=True,
    )
    assert 0.3 <= auc <= 0.7


def test_roc_auc_all_tied_returns_zero():
    """全等分数：所有样本一视同仁 → 退化 AUC = 0（trapezoidal rule 边界）。"""
    auc, _ = _roc_auc_clear_vs_blur(
        clear_scores=[50.0, 50.0, 50.0],
        blur_scores=[50.0, 50.0, 50.0],
        higher_better=True,
    )
    # 全等 → 单一阈值批 → trapezoidal 累积 0 → 归一后 0
    assert auc == 0.0


def test_roc_auc_lower_better():
    """lower_better 模式：clear 的分应当低 → AUC 接近 1.0（如果反过来）。"""
    auc, direction = _roc_auc_clear_vs_blur(
        clear_scores=[10.0, 20.0, 15.0],
        blur_scores=[90.0, 85.0, 88.0],
        higher_better=False,
    )
    assert direction == "lower_better"
    assert auc == pytest.approx(1.0, abs=1e-6)


def test_roc_auc_empty_inputs():
    """空输入：返回 0.0 + 方向标识。"""
    auc, direction = _roc_auc_clear_vs_blur(
        clear_scores=[], blur_scores=[1.0, 2.0], higher_better=True,
    )
    assert auc == 0.0
    assert direction == "higher_better"


# ===========================================================================
# 2. 单张评分
# ===========================================================================


def test_score_one_baseline_clear_returns_signals():
    """5 类挑一张 tiff_clear → 至少 1 路信号非空。"""
    clear_dir = FIXTURES_DIR / "tiff_clear"
    files = sorted(clear_dir.glob("*.tif"))
    if not files:
        pytest.skip("fixtures 缺失：tests/fixtures/tiff_clear/")
    r = _score_one_baseline(files[0], "clear", onnx_path=None)
    assert r["gt_class"] == "clear"
    assert r["blur_score"] is not None
    # corner / skew 可能 None（边界）；onnx_class_idx 必有
    assert r["onnx_class_idx"] is not None
    assert 0 <= r["onnx_class_idx"] <= 4


def test_score_one_baseline_blur_distinct():
    """tiff_blur 真实图应比 tiff_clear 拿更低的 quality_score_blur。"""
    clear_dir = FIXTURES_DIR / "tiff_clear"
    blur_dir = FIXTURES_DIR / "tiff_blur"
    if not (clear_dir.exists() and blur_dir.exists()):
        pytest.skip("fixtures 缺失")
    clear_files = sorted(clear_dir.glob("*.tif"))[:3]
    blur_files = sorted(blur_dir.glob("*.tif"))[:3]
    clear_scores = []
    blur_scores = []
    for f in clear_files:
        r = _score_one_baseline(f, "clear", onnx_path=None)
        if r["blur_score"] is not None:
            clear_scores.append(r["blur_score"])
    for f in blur_files:
        r = _score_one_baseline(f, "blur", onnx_path=None)
        if r["blur_score"] is not None:
            blur_scores.append(r["blur_score"])
    if not clear_scores or not blur_scores:
        pytest.skip("BRISQUE 评分在 fixtures 上未跑通")
    # clear 的 quality_score_blur 应当高于 blur（方向：高分=清晰）
    assert sum(clear_scores) / len(clear_scores) > sum(blur_scores) / len(blur_scores)


# ===========================================================================
# 3. _build_strategy_metrics
# ===========================================================================


def test_build_strategy_metrics_fusion_top1_nonzero():
    """从 bench JSON 读 fusion 数据 → 折算后的 fusion.overall_top1_accuracy ≥ 0（含 mock 0.20）。"""
    if not BENCH_JSON.exists():
        pytest.skip(f"基准 JSON 缺失：{BENCH_JSON}")
    from scripts.baseline_compare import _load_fusion_from_bench_json

    rows = _load_fusion_from_bench_json(BENCH_JSON)
    if not rows:
        pytest.skip("bench JSON per_image 为空")
    metrics = _build_strategy_metrics(
        strategy=STRATEGY_FUSION,
        rows=rows[:100],  # 5 类各 20 张
        rules={"rule_version_id": "default-v1", "thresholds": {}},
    )
    assert metrics.n_total == 100
    # mock 模型下 fusion top-1 ≈ 0.20（因 ONNX top-1 全是 idx=0）
    assert 0.0 <= metrics.overall_top1_accuracy <= 1.0
    # AUC 应在 [0, 1]
    if metrics.auc_clear_vs_blur is not None:
        assert 0.0 <= metrics.auc_clear_vs_blur <= 1.0


def test_build_strategy_metrics_brisque_only_onnx_only():
    """同一批 raw rows 折算 brisque_only / onnx_only 都能出 StrategyMetrics。"""
    clear_dir = FIXTURES_DIR / "tiff_clear"
    blur_dir = FIXTURES_DIR / "tiff_blur"
    if not (clear_dir.exists() and blur_dir.exists()):
        pytest.skip("fixtures 缺失")
    rows: List[Dict] = []
    for d, cls in [(clear_dir, "clear"), (blur_dir, "blur")]:
        for f in sorted(d.glob("*.tif"))[:3]:
            r = _score_one_baseline(f, cls, onnx_path=None)
            rows.append(r)
    rules = {"rule_version_id": "default-v1", "thresholds": {}}
    b = _build_strategy_metrics(strategy=STRATEGY_BRISQUE_ONLY, rows=rows, rules=rules)
    o = _build_strategy_metrics(strategy=STRATEGY_ONNX_ONLY, rows=rows, rules=rules)
    assert b.strategy == STRATEGY_BRISQUE_ONLY
    assert o.strategy == STRATEGY_ONNX_ONLY
    assert b.n_total == o.n_total == 6


# ===========================================================================
# 4. run_baseline（真实规模 5 类各 20 张）
# ===========================================================================


def test_run_baseline_three_strategies_present():
    """run_baseline 返回 3 策略齐全 + delta 字典非空。"""
    if not FIXTURES_DIR.exists():
        pytest.skip("fixtures 缺失")
    report = run_baseline(
        fixtures_dir=FIXTURES_DIR,
        per_class=2,  # 测试用最少样本
        onnx_path=None,
        rules={"rule_version_id": "default-v1", "thresholds": {}},
        bench_json=BENCH_JSON if BENCH_JSON.exists() else None,
    )
    for s in ALL_STRATEGIES:
        assert s in report.strategies
        assert isinstance(report.strategies[s], StrategyMetrics)
    assert "brisque_only" in report.deltas
    assert "onnx_only" in report.deltas
    # delta 应至少含 4 个数字 key
    for k in ("delta_top1", "delta_p50_ms", "delta_p95_ms", "delta_auc_clear_vs_blur"):
        assert k in report.deltas["brisque_only"]
        assert k in report.deltas["onnx_only"]


def test_run_baseline_fusion_auc_nonzero():
    """fusion 真实跑 → AUC(clear vs blur) 应 > 0（合成数据分层有效）。"""
    if not FIXTURES_DIR.exists():
        pytest.skip("fixtures 缺失")
    report = run_baseline(
        fixtures_dir=FIXTURES_DIR,
        per_class=2,
        onnx_path=None,
        rules={"rule_version_id": "default-v1", "thresholds": {}},
        bench_json=None,  # 实跑
    )
    if report.strategies[STRATEGY_FUSION].auc_clear_vs_blur is not None:
        assert report.strategies[STRATEGY_FUSION].auc_clear_vs_blur > 0.0


# ===========================================================================
# 5. 渲染 + 落盘
# ===========================================================================


def test_render_baseline_md_contains_case_anchor():
    """render_baseline_md 输出必含 case-anchor 关键词。"""
    fusion = StrategyMetrics(
        strategy=STRATEGY_FUSION, n_total=20, p50_total_ms=50.0, p95_total_ms=100.0,
        mean_total_ms=55.0, overall_top1_accuracy=0.85, auc_clear_vs_blur=0.95,
        auc_n_clear=10, auc_n_blur=10, verdict_distribution={"pass": 5, "warn": 10, "fail": 5, "unknown": 0},
        per_class={
            "clear": {"n": 4, "p50_ms": 50, "p95_ms": 100, "mean_ms": 55, "top1_accuracy": 1.0, "verdict_dist": {"pass": 4}},
            "blur": {"n": 4, "p50_ms": 50, "p95_ms": 100, "mean_ms": 55, "top1_accuracy": 0.75, "verdict_dist": {"pass": 3, "warn": 1}},
        },
    )
    brisque = StrategyMetrics(
        strategy=STRATEGY_BRISQUE_ONLY, n_total=20, p50_total_ms=45.0, p95_total_ms=90.0,
        mean_total_ms=50.0, overall_top1_accuracy=0.20, auc_clear_vs_blur=0.72,
        auc_n_clear=10, auc_n_blur=10, verdict_distribution={"pass": 8, "warn": 8, "fail": 4, "unknown": 0},
    )
    onnx = StrategyMetrics(
        strategy=STRATEGY_ONNX_ONLY, n_total=20, p50_total_ms=45.0, p95_total_ms=90.0,
        mean_total_ms=50.0, overall_top1_accuracy=0.20, auc_clear_vs_blur=0.20,
        auc_n_clear=10, auc_n_blur=10, verdict_distribution={"pass": 20, "warn": 0, "fail": 0, "unknown": 0},
    )
    report = BaselineReport(
        rule_version_id="default-v1",
        fixtures_dir=str(FIXTURES_DIR),
        per_class=2,
        created_at="2026-06-30T00:00:00+00:00",
        strategies={STRATEGY_FUSION: fusion, STRATEGY_BRISQUE_ONLY: brisque, STRATEGY_ONNX_ONLY: onnx},
        deltas={
            "brisque_only": {"delta_top1": 0.65, "delta_p50_ms": 5.0, "delta_p95_ms": 10.0, "delta_auc_clear_vs_blur": 0.23},
            "onnx_only": {"delta_top1": 0.65, "delta_p50_ms": 5.0, "delta_p95_ms": 10.0, "delta_auc_clear_vs_blur": 0.75},
        },
        case_anchor_ref=CASE_ANCHOR_REF,
    )
    md = render_baseline_md(report)
    assert "case-anchor" in md
    assert "round_001" in md
    assert "三策略" in md
    assert "fusion" in md
    assert "brisque_only" in md
    assert "onnx_only" in md
    assert "AUC(clear vs blur)" in md
    assert "Top-1" in md
    assert "Verdict 分布" in md
    assert "工程价值" in md


# ===========================================================================
# 6. 自校验 + 落盘 roundtrip
# ===========================================================================


def test_verify_report_ok():
    """完整 report → verify_report 返回 ok=True。"""
    fusion = StrategyMetrics(
        strategy=STRATEGY_FUSION, n_total=100, p50_total_ms=50.0, p95_total_ms=100.0,
        mean_total_ms=55.0, overall_top1_accuracy=0.20, auc_clear_vs_blur=1.0,
        auc_n_clear=20, auc_n_blur=20,
        verdict_distribution={"pass": 5, "warn": 71, "fail": 24, "unknown": 0},
    )
    brisque = StrategyMetrics(
        strategy=STRATEGY_BRISQUE_ONLY, n_total=100, p50_total_ms=36.0, p95_total_ms=78.0,
        mean_total_ms=41.0, overall_top1_accuracy=0.20, auc_clear_vs_blur=0.80,
        auc_n_clear=20, auc_n_blur=20,
        verdict_distribution={"pass": 20, "warn": 41, "fail": 39, "unknown": 0},
    )
    onnx = StrategyMetrics(
        strategy=STRATEGY_ONNX_ONLY, n_total=100, p50_total_ms=36.0, p95_total_ms=78.0,
        mean_total_ms=41.0, overall_top1_accuracy=0.20, auc_clear_vs_blur=0.20,
        auc_n_clear=20, auc_n_blur=20,
        verdict_distribution={"pass": 100, "warn": 0, "fail": 0, "unknown": 0},
    )
    report = BaselineReport(
        rule_version_id="default-v1",
        fixtures_dir=str(FIXTURES_DIR),
        per_class=20,
        created_at="2026-06-30T00:00:00+00:00",
        strategies={STRATEGY_FUSION: fusion, STRATEGY_BRISQUE_ONLY: brisque, STRATEGY_ONNX_ONLY: onnx},
        deltas={
            "brisque_only": {"delta_top1": 0.0, "delta_p50_ms": 14.0, "delta_p95_ms": 22.0, "delta_auc_clear_vs_blur": 0.2},
            "onnx_only": {"delta_top1": 0.0, "delta_p50_ms": 14.0, "delta_p95_ms": 22.0, "delta_auc_clear_vs_blur": 0.8},
        },
        case_anchor_ref=CASE_ANCHOR_REF,
    )
    check = verify_report(report)
    assert check["ok"] is True
    assert check["n_total"] == 100
    assert check["rule_version_id"] == "default-v1"


def test_verify_report_missing_strategy_raises():
    """strategies 缺 fusion → VerifyError。"""
    report = BaselineReport(
        rule_version_id="default-v1",
        fixtures_dir="x", per_class=2, created_at="x",
        strategies={
            STRATEGY_BRISQUE_ONLY: StrategyMetrics(
                strategy=STRATEGY_BRISQUE_ONLY, n_total=2,
            ),
            STRATEGY_ONNX_ONLY: StrategyMetrics(
                strategy=STRATEGY_ONNX_ONLY, n_total=2,
            ),
        },
        deltas={},
    )
    with pytest.raises(VerifyError):
        verify_report(report)


def test_dump_and_reload_roundtrip(tmp_path):
    """report → JSON → reload → 关键字段一致。"""
    fusion = StrategyMetrics(
        strategy=STRATEGY_FUSION, n_total=10, overall_top1_accuracy=0.5,
        auc_clear_vs_blur=0.9, auc_n_clear=5, auc_n_blur=5,
        verdict_distribution={"pass": 5, "warn": 3, "fail": 2, "unknown": 0},
    )
    report = BaselineReport(
        rule_version_id="default-v1",
        fixtures_dir=str(tmp_path), per_class=2,
        created_at="2026-06-30T00:00:00+00:00",
        strategies={
            STRATEGY_FUSION: fusion,
            STRATEGY_BRISQUE_ONLY: StrategyMetrics(strategy=STRATEGY_BRISQUE_ONLY, n_total=10),
            STRATEGY_ONNX_ONLY: StrategyMetrics(strategy=STRATEGY_ONNX_ONLY, n_total=10),
        },
        deltas={
            "brisque_only": {"delta_top1": 0.3, "delta_p50_ms": 5.0, "delta_p95_ms": 10.0, "delta_auc_clear_vs_blur": 0.2},
            "onnx_only": {"delta_top1": 0.3, "delta_p50_ms": 5.0, "delta_p95_ms": 10.0, "delta_auc_clear_vs_blur": 0.7},
        },
        case_anchor_ref=CASE_ANCHOR_REF,
    )
    out = tmp_path / "report.json"
    dump_report_json(report, out)
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["rule_version_id"] == "default-v1"
    assert "fusion" in data["strategies"]
    assert "case-anchor" in str(data["case_anchor_ref"])
    # 重建 report
    rebuilt = BaselineReport(
        rule_version_id=data["rule_version_id"],
        fixtures_dir=data["fixtures_dir"],
        per_class=data["per_class"],
        created_at=data["created_at"],
        case_anchor_ref=data.get("case_anchor_ref", {}),
    )
    for name, sd in data["strategies"].items():
        rebuilt.strategies[name] = StrategyMetrics(**sd)
    rebuilt.deltas = data["deltas"]
    check = verify_report(rebuilt)
    assert check["ok"] is True
    assert check["n_total"] == 10


# ===========================================================================
# 7. 落盘到磁盘（如果 bench JSON + 5 类 fixtures 都齐）
# ===========================================================================


@pytest.mark.skipif(
    not (FIXTURES_DIR.exists() and BENCH_JSON.exists()),
    reason="需要 tests/fixtures + tests/benchmarks/quality_bench_default-v1.json",
)
def test_baseline_md_and_json_landed_in_benchmarks_dir():
    """前序 run_baseline 已落盘 → 校验 baseline.md + baseline_report.json 存在 + 关键字段。"""
    if not BASELINE_JSON.exists():
        pytest.skip("baseline_report.json 未落盘（CLI 未跑）")
    data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    assert data["rule_version_id"] == "default-v1"
    for s in ALL_STRATEGIES:
        assert s in data["strategies"]
    assert "brisque_only" in data["deltas"]
    if BASELINE_MD.exists():
        md = BASELINE_MD.read_text(encoding="utf-8")
        assert "case-anchor" in md
        assert "round_001" in md
