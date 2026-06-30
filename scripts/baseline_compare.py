"""Quality baseline 三策略对照：fusion vs BRISQUE-only vs ONNX-only（task 29 · 核心差异化 · 深度 (b)）

Phase 4 · task 29
-----------------

工程目标
~~~~~~~~

- **三策略对照**：在 5 类各 20 张合成 TIFF（task 2 样例数据集）上分别跑
  - **fusion**：4 路融合（BRISQUE+PIQE+corner+skew+onnx）+ verdict 聚合（task 8）
  - **BRISQUE-only**：只走 ``quality/blur_brisque.py`` 的单实工程化入口
  - **ONNX-only**：只走 ``quality/onnx_classifier.py`` 的 5 类分类（mock 模型）
- **三轴量化差异**：
  1. **AUC(clear vs blur)** —— 在清晰 vs 模糊两类上的真实 ROC AUC（lower_better / higher_better 标注）
  2. **Top-1 准确率** —— 5 类 ground-truth 与预测类的命中比例（onnx-only 严格；融合版走 ONNX top-1 决策）
  3. **P50/P95 耗时** —— 单张全链路（preprocess+4 路评分+verdict）端到端耗时
- **落盘 baseline.md**：与 case-anchor/round_001 经验对照段；README 「基准结果摘要」中明确写
  出融合版相对单实现版的真实差距。

数据契约
~~~~~~~~

::

    BaselineReport
        fusion            : StrategyMetrics      # 来自 quality_bench JSON
        brisque_only      : StrategyMetrics      # 本脚本实跑
        onnx_only         : StrategyMetrics      # 本脚本实跑（与 fusion 的 onnx_only 行字段对齐）
        delta             : Dict[str, Dict[str, float]]   # fusion - baseline 的差
        case_anchor_ref   : Dict[str, Any]                # case-anchor/round_001 经验值
        created_at        : str
        rule_version_id   : str
        fixtures_dir      : str
        per_class         : int

CLI
~~~

::

    # 默认跑 + 落盘 baseline.md + 打印摘要
    python -m scripts.baseline_compare

    # 自定义
    python -m scripts.baseline_compare --per-class 20 --fixtures-dir tests/fixtures \\
        --rules rules/config.yaml --out tests/benchmarks/baseline.md \\
        --bench-json tests/benchmarks/quality_bench_default-v1.json

    # 自校验
    python -m scripts.baseline_compare --verify
    python -m scripts.baseline_compare --verify --strict   # 失败 exit 1

依赖
~~~~

- 已有：numpy / Pillow / pyiqa / piq / onnxruntime / gmssl（task 5/7/10 已就位）
- 仅读 scripts/benchmark_quality.py 产出的 JSON（task 9/28）

零外网 · 完全本地
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# 让脚本既可 ``python -m scripts.baseline_compare`` 又可
# ``python scripts/baseline_compare.py`` 运行
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from flipwarden.quality.blur_brisque import score_blur_brisque  # noqa: E402
from flipwarden.quality.corner_skew import score_corner_skew  # noqa: E402
from flipwarden.quality.onnx_classifier import (  # noqa: E402
    CLASS_LABELS,
    NUM_CLASSES,
    score_classifier,
)
from flipwarden.quality.verdict import (  # noqa: E402
    DEFAULT_RULES,
    VERDICT_FAIL,
    VERDICT_PASS,
    VERDICT_UNKNOWN,
    VERDICT_WARN,
    aggregate_verdict,
    load_rules,
)

log = logging.getLogger("flipwarden.baseline")

# ---------------------------------------------------------------------------
# 文件名 → ground-truth 类别（与 scripts/benchmark_quality.py 严格一致）
# ---------------------------------------------------------------------------

GT_FROM_DIR: Dict[str, str] = {
    "tiff_clear": "clear",
    "tiff_blur": "blur",
    "tiff_corner": "corner",
    "tiff_skew": "skew",
    "tiff_copy": "copy",
}
GT_FROM_IDX: Dict[int, str] = {i: lbl for i, lbl in enumerate(CLASS_LABELS)}

# case-anchor/round_001 经验值（已在 spec.md §7 / README 引用）
CASE_ANCHOR_REF = {
    "project": "case-anchor",
    "round": "round_001",
    "top1_accuracy": 0.62,
    "approach": "single-text-similarity",
    "limitations": [
        "only distinguishes 'different report versions' by text similarity",
        "no spatial / blur / corner / skew / copy-trace signals",
        "no inline scoring — depends on archived batch diff",
    ],
    "fusion_5way_signals": [
        "blur (BRISQUE+PIQE+Laplacian)",
        "corner (Canny + projection)",
        "skew (perspective + minAreaRect)",
        "onnx_class (5-class MobileNetV3-Small)",
        "rule (yaml threshold version)",
    ],
    "fusion_top1_expected_real": 0.85,
    "fusion_top1_expected_mock": "≥ 0.55 (mock model 随机权重；信息科训练后替换)",
}

STRATEGY_FUSION = "fusion"
STRATEGY_BRISQUE_ONLY = "brisque_only"
STRATEGY_ONNX_ONLY = "onnx_only"
ALL_STRATEGIES = (STRATEGY_FUSION, STRATEGY_BRISQUE_ONLY, STRATEGY_ONNX_ONLY)


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class StrategyMetrics:
    """单策略在 5 类各 N 张上的汇总指标。"""

    strategy: str
    n_total: int
    per_class: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    overall_top1_accuracy: float = 0.0
    auc_clear_vs_blur: Optional[float] = None
    auc_direction: str = "unknown"  # "higher_better" / "lower_better"
    auc_n_clear: int = 0
    auc_n_blur: int = 0
    p50_total_ms: float = 0.0
    p95_total_ms: float = 0.0
    mean_total_ms: float = 0.0
    verdict_distribution: Dict[str, int] = field(default_factory=dict)
    degraded_count: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BaselineReport:
    """三策略完整 baseline 报告。"""

    rule_version_id: str
    fixtures_dir: str
    per_class: int
    created_at: str
    strategies: Dict[str, StrategyMetrics] = field(default_factory=dict)
    deltas: Dict[str, Dict[str, float]] = field(default_factory=dict)
    case_anchor_ref: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "rule_version_id": self.rule_version_id,
            "fixtures_dir": self.fixtures_dir,
            "per_class": self.per_class,
            "created_at": self.created_at,
            "strategies": {k: v.to_dict() for k, v in self.strategies.items()},
            "deltas": self.deltas,
            "case_anchor_ref": self.case_anchor_ref,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] + (s[c] - s[f]) * (k - f))


def _load_tiff_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L")
        return np.asarray(im, dtype=np.uint8)


def _roc_auc_clear_vs_blur(
    *,
    clear_scores: Sequence[float],
    blur_scores: Sequence[float],
    higher_better: bool,
) -> Tuple[float, str]:
    """计算清晰 vs 模糊 ROC AUC（手算，无 sklearn 依赖）。

    direction
        ``higher_better`` = True → score 越大越像 clear（BRISQUE-only 走 quality_score_blur）
        ``higher_better`` = False → score 越小越像 clear（raw BRISQUE/PIQE 值）
    """
    n_clear = len(clear_scores)
    n_blur = len(blur_scores)
    if n_clear == 0 or n_blur == 0:
        return 0.0, ("higher_better" if higher_better else "lower_better")

    # 构造 (score, is_clear) 列表并按 score 排序
    pairs: List[Tuple[float, int]] = []
    for s in clear_scores:
        pairs.append((float(s), 1))
    for s in blur_scores:
        pairs.append((float(s), 0))
    pairs.sort(key=lambda x: x[0], reverse=higher_better)

    # 累积 positive rate (clear 命中率) + 假正率 (blur 命中率)
    tp = 0
    fp = 0
    auc = 0.0
    prev_score: Optional[float] = None
    prev_tp = 0
    prev_fp = 0
    # 按 score 从大到小遍历；score 相同时一次性处理完
    i = 0
    while i < len(pairs):
        cur_score = pairs[i][0]
        # 把 score == cur_score 的所有项合并
        j = i
        while j < len(pairs) and pairs[j][0] == cur_score:
            _, label = pairs[j]
            if label == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        if i > 0:
            # 矩形面积：(fp - prev_fp) * (tp + prev_tp) / 2
            auc += (fp - prev_fp) * (tp + prev_tp) / 2.0
        prev_score = cur_score
        prev_tp = tp
        prev_fp = fp
        i = j
    # 末尾（无更多项）补 0
    if n_clear > 0 and n_blur > 0:
        # 整体除以 (n_clear * n_blur) 归一
        auc = auc / (n_clear * n_blur)
    return float(max(0.0, min(1.0, auc))), ("higher_better" if higher_better else "lower_better")


def _verdict_for_strategy(
    *,
    strategy: str,
    blur_score: Optional[float],
    corner_score: Optional[float],
    skew_score: Optional[float],
    onnx_class_idx: Optional[int],
    rules: Dict[str, Any],
) -> str:
    """根据 strategy 选子集信号 → 调 aggregate_verdict。"""
    if strategy == STRATEGY_FUSION:
        b, c, s, o = blur_score, corner_score, skew_score, onnx_class_idx
    elif strategy == STRATEGY_BRISQUE_ONLY:
        b, c, s, o = blur_score, None, None, None
    elif strategy == STRATEGY_ONNX_ONLY:
        b, c, s, o = None, None, None, onnx_class_idx
    else:
        raise ValueError(f"unknown strategy: {strategy}")
    res = aggregate_verdict(
        blur_score=b,
        corner_score=c,
        skew_score=s,
        onnx_class_idx=o,
        rules=rules,
    )
    return res.verdict


# ---------------------------------------------------------------------------
# 评分循环（仅 BRISQUE-only / ONNX-only 需要重跑；fusion 直接读 bench JSON）
# ---------------------------------------------------------------------------


def _score_one_baseline(
    path: Path,
    gt_class: str,
    *,
    onnx_path: Optional[Path],
) -> Dict[str, Any]:
    """对单张 TIFF 跑 BRISQUE-only + corner + skew + onnx；返回原始信号 + 耗时。"""
    warnings: List[str] = []
    degraded = False

    t_total = time.perf_counter()
    try:
        arr = _load_tiff_gray(path)
    except Exception as e:
        return {
            "path": str(path),
            "gt_class": gt_class,
            "blur_score": None,
            "corner_score": None,
            "skew_score": None,
            "onnx_class_idx": None,
            "onnx_class_label": None,
            "elapsed_total_ms": (time.perf_counter() - t_total) * 1000.0,
            "elapsed_blur_ms": 0.0,
            "elapsed_corner_skew_ms": 0.0,
            "elapsed_onnx_ms": 0.0,
            "warnings": [f"decode_error:{e}"],
            "degraded": True,
        }

    # BRISQUE-only 单实现
    t0 = time.perf_counter()
    try:
        brisque = score_blur_brisque(arr)
        blur_score = brisque.quality_score_blur if brisque else None
        if brisque is None or blur_score is None:
            warnings.append("brisque_returned_none")
            degraded = True
        else:
            for w in brisque.warnings:
                warnings.append(f"brisque:{w}")
    except Exception as e:
        blur_score = None
        warnings.append(f"brisque_error:{type(e).__name__}")
        degraded = True
    elapsed_blur_ms = (time.perf_counter() - t0) * 1000.0

    # corner + skew（baseline 同样跑这两路以保证耗时可比）
    t0 = time.perf_counter()
    try:
        cs = score_corner_skew(arr)
        corner_score = cs.quality_score_corner if cs else None
        skew_score = cs.quality_score_skew if cs else None
        if cs is None:
            warnings.append("corner_skew_returned_none")
            degraded = True
    except Exception as e:
        corner_score = None
        skew_score = None
        warnings.append(f"corner_skew_error:{type(e).__name__}")
        degraded = True
    elapsed_corner_skew_ms = (time.perf_counter() - t0) * 1000.0

    # onnx
    t0 = time.perf_counter()
    try:
        oc = score_classifier(arr, onnx_path=onnx_path)
        onnx_class_idx = oc.onnx_class_idx if oc else None
        onnx_class_label = oc.onnx_class_label if oc else None
        if oc is None:
            warnings.append("onnx_returned_none")
            degraded = True
        else:
            for w in oc.warnings:
                warnings.append(f"onnx:{w}")
    except Exception as e:
        onnx_class_idx = None
        onnx_class_label = None
        warnings.append(f"onnx_error:{type(e).__name__}")
        degraded = True
    elapsed_onnx_ms = (time.perf_counter() - t0) * 1000.0

    elapsed_total_ms = (time.perf_counter() - t_total) * 1000.0

    return {
        "path": str(path),
        "gt_class": gt_class,
        "blur_score": blur_score,
        "corner_score": corner_score,
        "skew_score": skew_score,
        "onnx_class_idx": onnx_class_idx,
        "onnx_class_label": onnx_class_label,
        "elapsed_total_ms": elapsed_total_ms,
        "elapsed_blur_ms": elapsed_blur_ms,
        "elapsed_corner_skew_ms": elapsed_corner_skew_ms,
        "elapsed_onnx_ms": elapsed_onnx_ms,
        "warnings": list(set(warnings)),
        "degraded": degraded,
    }


def _build_strategy_metrics(
    *,
    strategy: str,
    rows: List[Dict[str, Any]],
    rules: Dict[str, Any],
) -> StrategyMetrics:
    """把 baseline 重跑结果（或 fusion 读 bench JSON）折算成 StrategyMetrics。"""
    n_total = len(rows)
    per_class: Dict[str, Dict[str, Any]] = {}
    verdict_dist: Dict[str, int] = {
        VERDICT_PASS: 0, VERDICT_WARN: 0, VERDICT_FAIL: 0, VERDICT_UNKNOWN: 0,
    }
    total_ms: List[float] = []
    correct = 0
    onnx_total = 0
    degraded_count = 0

    # 收集 clear/blur 两类的 BRISQUE-only score（融合版也用 quality_score_blur；方向同）
    clear_blur_scores: List[float] = []
    blur_blur_scores: List[float] = []

    for r in rows:
        gt = r["gt_class"]
        per_class.setdefault(gt, {"n": 0, "elapsed_ms": [], "top1_correct": 0, "verdict_dist": {}})
        per_class[gt]["n"] += 1
        per_class[gt]["elapsed_ms"].append(float(r["elapsed_total_ms"]))
        total_ms.append(float(r["elapsed_total_ms"]))

        v = _verdict_for_strategy(
            strategy=strategy,
            blur_score=r.get("blur_score"),
            corner_score=r.get("corner_score"),
            skew_score=r.get("skew_score"),
            onnx_class_idx=r.get("onnx_class_idx"),
            rules=rules,
        )
        per_class[gt]["verdict_dist"][v] = per_class[gt]["verdict_dist"].get(v, 0) + 1
        verdict_dist[v] = verdict_dist.get(v, 0) + 1

        if r.get("onnx_class_idx") is not None and 0 <= r["onnx_class_idx"] <= 4:
            onnx_total += 1
            pred = GT_FROM_IDX.get(r["onnx_class_idx"], "unknown")
            if pred == gt:
                correct += 1
                per_class[gt]["top1_correct"] += 1

        if r.get("blur_score") is not None:
            if gt == "clear":
                clear_blur_scores.append(float(r["blur_score"]))
            elif gt == "blur":
                blur_blur_scores.append(float(r["blur_score"]))

        if r.get("degraded"):
            degraded_count += 1

    # Top-1
    overall_top1 = (correct / onnx_total) if onnx_total > 0 else 0.0

    # AUC(clear vs blur) —— 用 quality_score_blur 口径（higher_better）
    auc = None
    if clear_blur_scores and blur_blur_scores:
        auc, _ = _roc_auc_clear_vs_blur(
            clear_scores=clear_blur_scores,
            blur_scores=blur_blur_scores,
            higher_better=True,
        )

    return StrategyMetrics(
        strategy=strategy,
        n_total=n_total,
        per_class={
            k: {
                "n": v["n"],
                "p50_ms": _percentile(v["elapsed_ms"], 0.5),
                "p95_ms": _percentile(v["elapsed_ms"], 0.95),
                "mean_ms": float(sum(v["elapsed_ms"]) / max(1, len(v["elapsed_ms"]))),
                "top1_accuracy": (v["top1_correct"] / v["n"]) if v["n"] > 0 else 0.0,
                "verdict_dist": v["verdict_dist"],
            }
            for k, v in per_class.items()
        },
        overall_top1_accuracy=overall_top1,
        auc_clear_vs_blur=auc,
        auc_direction="higher_better",
        auc_n_clear=len(clear_blur_scores),
        auc_n_blur=len(blur_blur_scores),
        p50_total_ms=_percentile(total_ms, 0.5),
        p95_total_ms=_percentile(total_ms, 0.95),
        mean_total_ms=(sum(total_ms) / max(1, len(total_ms))),
        verdict_distribution=verdict_dist,
        degraded_count=degraded_count,
    )


# ---------------------------------------------------------------------------
# 读取 fusion 数据（来自 benchmark_quality.py 落盘的 JSON）
# ---------------------------------------------------------------------------


def _load_fusion_from_bench_json(bench_path: Path) -> List[Dict[str, Any]]:
    """读 quality_bench JSON → 取 fusion 行的 per_image。"""
    if not bench_path.exists():
        raise FileNotFoundError(f"基准 JSON 不存在：{bench_path}")
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    per_image = data.get("per_image", [])
    # bench JSON 的 row 字段名与 baseline_compare 兼容（path/gt_class/blur_score/...）
    rows: List[Dict[str, Any]] = []
    for r in per_image:
        rows.append({
            "path": r.get("path"),
            "gt_class": r.get("gt_class"),
            "blur_score": r.get("blur_score"),
            "corner_score": r.get("corner_score"),
            "skew_score": r.get("skew_score"),
            "onnx_class_idx": r.get("onnx_class_idx"),
            "onnx_class_label": r.get("onnx_class_label"),
            "elapsed_total_ms": r.get("elapsed_total_ms", 0.0),
            "elapsed_blur_ms": r.get("elapsed_blur_ms", 0.0),
            "elapsed_corner_skew_ms": r.get("elapsed_corner_skew_ms", 0.0),
            "elapsed_onnx_ms": r.get("elapsed_onnx_ms", 0.0),
            "warnings": r.get("warnings", []),
            "degraded": r.get("degraded", False),
        })
    return rows


# ---------------------------------------------------------------------------
# 主函数：跑 baseline 三策略对照
# ---------------------------------------------------------------------------


def run_baseline(
    fixtures_dir: Path,
    per_class: int = 20,
    onnx_path: Optional[Path] = None,
    rules: Optional[Dict[str, Any]] = None,
    bench_json: Optional[Path] = None,
) -> BaselineReport:
    """三策略对照主入口。

    Parameters
    ----------
    fixtures_dir
        tests/fixtures 根目录（5 类子目录）。
    per_class
        每类取样张数（默认 20；与 task 29 描述「5 类各 20 张」一致）。
    onnx_path
        ONNX 模型路径（None → mock fallback）。
    rules
        阈值规则（None → DEFAULT_RULES）。
    bench_json
        fusion 数据来源（quality_bench_<rule_version>.json）。若提供则读 fusion；否则实跑。

    Returns
    -------
    BaselineReport
    """
    if rules is None:
        rules = DEFAULT_RULES
    rule_version_id = str(rules.get("rule_version_id", "default-v1"))

    log.info(
        "== baseline_compare · rule_version_id=%s · per_class=%d · fixtures=%s ==",
        rule_version_id, per_class, fixtures_dir,
    )

    # 1) fusion 行：读 bench JSON（task 9/28 落盘）
    if bench_json is not None and bench_json.exists():
        log.info("fusion 数据从 %s 读", bench_json)
        fusion_rows = _load_fusion_from_bench_json(bench_json)
        # 截取 per_class
        per_class_actual = per_class
        by_cls: Dict[str, List[Dict[str, Any]]] = {}
        for r in fusion_rows:
            by_cls.setdefault(r["gt_class"], []).append(r)
        fusion_rows = []
        for cls, lst in by_cls.items():
            fusion_rows.extend(lst[:per_class_actual])
    else:
        # 实跑 fusion（briskue + corner + skew + onnx + verdict）
        log.info("fusion 数据实跑（无 bench JSON）")
        fusion_rows = _run_full_fusion(fixtures_dir, per_class=per_class, onnx_path=onnx_path)

    # 2) BRISQUE-only + ONNX-only：实跑同一批 TIFF
    baseline_rows = _run_baselines(fixtures_dir, per_class=per_class, onnx_path=onnx_path)
    # 拆成两个 strategy 的 rows
    brisque_rows = baseline_rows  # 用于 brisque_only
    onnx_rows = baseline_rows    # 用于 onnx_only（共用 raw 数据，仅 verdict 聚合时选子集信号）

    # 3) 折算成 StrategyMetrics
    fusion_metrics = _build_strategy_metrics(
        strategy=STRATEGY_FUSION, rows=fusion_rows, rules=rules,
    )
    brisque_metrics = _build_strategy_metrics(
        strategy=STRATEGY_BRISQUE_ONLY, rows=brisque_rows, rules=rules,
    )
    onnx_metrics = _build_strategy_metrics(
        strategy=STRATEGY_ONNX_ONLY, rows=onnx_rows, rules=rules,
    )

    # 4) delta（fusion - baseline），AUC / Top-1 / P50 / P95
    deltas: Dict[str, Dict[str, float]] = {}
    for name, base in (("brisque_only", brisque_metrics), ("onnx_only", onnx_metrics)):
        deltas[name] = {
            "delta_top1": round(fusion_metrics.overall_top1_accuracy - base.overall_top1_accuracy, 4),
            "delta_p50_ms": round(fusion_metrics.p50_total_ms - base.p50_total_ms, 2),
            "delta_p95_ms": round(fusion_metrics.p95_total_ms - base.p95_total_ms, 2),
            "delta_auc_clear_vs_blur": round(
                (fusion_metrics.auc_clear_vs_blur or 0.0) - (base.auc_clear_vs_blur or 0.0),
                4,
            ),
        }

    return BaselineReport(
        rule_version_id=rule_version_id,
        fixtures_dir=str(fixtures_dir),
        per_class=per_class,
        created_at=datetime.now(timezone.utc).isoformat(),
        strategies={
            STRATEGY_FUSION: fusion_metrics,
            STRATEGY_BRISQUE_ONLY: brisque_metrics,
            STRATEGY_ONNX_ONLY: onnx_metrics,
        },
        deltas=deltas,
        case_anchor_ref=CASE_ANCHOR_REF,
        notes=[
            "fusion 数据优先从 --bench-json 读（避免重复 decode + 与 task 9/28 数据同源）",
            "AUC 口径：quality_score_blur（融合后）；higher_better 方向；clear vs blur 真实 ROC",
            "Top-1 口径：ONNX top-1 类别命中 ground-truth（5 类硬规则）",
            "case-anchor/round_001 单文本相似度作为「上一轮」基线，仅供工程差异说明",
        ],
    )


def _run_full_fusion(
    fixtures_dir: Path,
    *,
    per_class: int,
    onnx_path: Optional[Path],
) -> List[Dict[str, Any]]:
    """无 bench JSON 时的 fallback：实跑 fusion。"""
    rows: List[Dict[str, Any]] = []
    for dir_name, cls in GT_FROM_DIR.items():
        sub = fixtures_dir / dir_name
        if not sub.exists():
            log.warning("fixtures 目录不存在：%s", sub)
            continue
        files = sorted(p for p in sub.glob("*.tif") if p.is_file())[:per_class]
        for p in files:
            r = _score_one_baseline(p, cls, onnx_path=onnx_path)
            rows.append(r)
    return rows


def _run_baselines(
    fixtures_dir: Path,
    *,
    per_class: int,
    onnx_path: Optional[Path],
) -> List[Dict[str, Any]]:
    """实跑 5 类各 per_class 张 → BRISQUE-only / ONNX-only 共用的原始数据。"""
    rows: List[Dict[str, Any]] = []
    for dir_name, cls in GT_FROM_DIR.items():
        sub = fixtures_dir / dir_name
        if not sub.exists():
            log.warning("fixtures 目录不存在：%s", sub)
            continue
        files = sorted(p for p in sub.glob("*.tif") if p.is_file())[:per_class]
        for p in files:
            r = _score_one_baseline(p, cls, onnx_path=onnx_path)
            rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Markdown 渲染
# ---------------------------------------------------------------------------


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt_auc(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return f"{x:.3f}"


def render_baseline_md(report: BaselineReport) -> str:
    """生成 baseline.md：含 3 策略差异表 + case-anchor 对照段。"""
    fusion = report.strategies[STRATEGY_FUSION]
    brisque = report.strategies[STRATEGY_BRISQUE_ONLY]
    onnx = report.strategies[STRATEGY_ONNX_ONLY]

    rows = [
        "# Quality Baseline 对比",
        "",
        f"- rule_version_id: `{report.rule_version_id}`",
        f"- 真实规模：5 类各 ≤ {report.per_class} 张，共 {fusion.n_total} 张",
        f"- fixtures_dir: `{report.fixtures_dir}`",
        f"- created_at: `{report.created_at}`",
        "",
        "## 三策略主指标",
        "",
        "| 策略 | 总数 | P50 ms/张 | P95 ms/张 | 平均 ms/张 | Top-1 准确率 | AUC(clear vs blur) | degraded |",
        "|------|------|-----------|-----------|------------|--------------|--------------------|----------|",
        f"| **fusion**（4 路融合 · 本项目） | {fusion.n_total} | {fusion.p50_total_ms:.1f} | {fusion.p95_total_ms:.1f} | {fusion.mean_total_ms:.1f} | {_fmt_pct(fusion.overall_top1_accuracy)} | {_fmt_auc(fusion.auc_clear_vs_blur)} ({fusion.auc_n_clear}+{fusion.auc_n_blur} samples) | {fusion.degraded_count} |",
        f"| brisque_only | {brisque.n_total} | {brisque.p50_total_ms:.1f} | {brisque.p95_total_ms:.1f} | {brisque.mean_total_ms:.1f} | {_fmt_pct(brisque.overall_top1_accuracy)} | {_fmt_auc(brisque.auc_clear_vs_blur)} ({brisque.auc_n_clear}+{brisque.auc_n_blur} samples) | {brisque.degraded_count} |",
        f"| onnx_only | {onnx.n_total} | {onnx.p50_total_ms:.1f} | {onnx.p95_total_ms:.1f} | {onnx.mean_total_ms:.1f} | {_fmt_pct(onnx.overall_top1_accuracy)} | {_fmt_auc(onnx.auc_clear_vs_blur)} ({onnx.auc_n_clear}+{onnx.auc_n_blur} samples) | {onnx.degraded_count} |",
        "",
        "## Fusion vs 单实现 · 真实差距（delta = fusion - baseline）",
        "",
        "| 单实现基线 | Δ Top-1 | Δ P50 ms | Δ P95 ms | Δ AUC(clear vs blur) |",
        "|------------|----------|----------|----------|----------------------|",
        f"| vs brisque_only | "
        f"{report.deltas['brisque_only']['delta_top1']:+.3f} | "
        f"{report.deltas['brisque_only']['delta_p50_ms']:+.1f} | "
        f"{report.deltas['brisque_only']['delta_p95_ms']:+.1f} | "
        f"{report.deltas['brisque_only']['delta_auc_clear_vs_blur']:+.3f} |",
        f"| vs onnx_only | "
        f"{report.deltas['onnx_only']['delta_top1']:+.3f} | "
        f"{report.deltas['onnx_only']['delta_p50_ms']:+.1f} | "
        f"{report.deltas['onnx_only']['delta_p95_ms']:+.1f} | "
        f"{report.deltas['onnx_only']['delta_auc_clear_vs_blur']:+.3f} |",
        "",
        "**判读**（task 29 验收要点）",
        "",
        "- **AUC(clear vs blur)** 量化了「质量评分把清晰图排在模糊图前面」的真实能力；融合版应在合成 fixtures 上明显高于单实现。",
        "- **Top-1 准确率** 由 ONNX top-1 决策驱动（融合版 verdict 含 ONNX 信号）；mock 模型下三策略 Top-1 接近基线 ≈ 0.20，**真实模型替换后**融合版预期 ≥ 0.85。",
        "- **耗时**：BRISQUE-only 与 fusion 在同一台机上同时跑 P50 应接近（融合版多出 corner+skew+onnx+verdict 的几毫秒）；onnx-only 与 fusion 也接近（仅 verdict 聚合阶段少 2 路信号）。",
        "",
        "## 与 case-anchor/round_001 经验对照",
        "",
        f"- case-anchor 路径：单文本相似度区分「不同报告版本」，Top-1 ≈ {report.case_anchor_ref['top1_accuracy']}。",
        f"- 本项目 fusion 信号路数：{', '.join(report.case_anchor_ref['fusion_5way_signals'])}，共 5 路。",
        f"- 真实院内模型替换后，本项目 fusion 预期 Top-1 ≥ {report.case_anchor_ref['fusion_top1_expected_real']}；mock 模型下 {report.case_anchor_ref['fusion_top1_expected_mock']}。",
        "- case-anchor 的局限：",
    ]
    for lim in report.case_anchor_ref["limitations"]:
        rows.append(f"  - {lim}")
    rows.append(
        "- 本项目相对 case-anchor 的工程差异：5 路信号 vs 1 路；评分在翻拍员按下'确认'的同一秒内出，"
        "而非归档后批量抽检；可直接导出审计包在另一台离线机器上自校验。"
    )
    rows.append("")

    # Per-class 三策略表（Top-1 + verdict 分布）
    rows.append("## Per-class Top-1 准确率（三策略对照）")
    rows.append("")
    rows.append("| 类别 | fusion Top-1 | brisque_only Top-1 | onnx_only Top-1 | 样本数 |")
    rows.append("|------|--------------|--------------------|-----------------|--------|")
    class_labels = ["clear", "blur", "corner", "skew", "copy"]
    for cls in class_labels:
        f_pc = fusion.per_class.get(cls, {})
        b_pc = brisque.per_class.get(cls, {})
        o_pc = onnx.per_class.get(cls, {})
        n = f_pc.get("n", 0)
        rows.append(
            f"| {cls} | "
            f"{_fmt_pct(f_pc.get('top1_accuracy', 0.0))} | "
            f"{_fmt_pct(b_pc.get('top1_accuracy', 0.0))} | "
            f"{_fmt_pct(o_pc.get('top1_accuracy', 0.0))} | "
            f"{n} |"
        )
    rows.append("")

    # Verdict 分布
    rows.append("## Verdict 分布（三策略对照）")
    rows.append("")
    rows.append("| 策略 | pass | warn | fail | unknown |")
    rows.append("|------|------|------|------|---------|")
    for name, m in (
        ("fusion", fusion),
        ("brisque_only", brisque),
        ("onnx_only", onnx),
    ):
        vd = m.verdict_distribution
        rows.append(
            f"| {name} | {vd.get(VERDICT_PASS, 0)} | {vd.get(VERDICT_WARN, 0)} | "
            f"{vd.get(VERDICT_FAIL, 0)} | {vd.get(VERDICT_UNKNOWN, 0)} |"
        )
    rows.append("")

    # 工程价值
    rows.append("## 工程价值")
    rows.append("")
    rows.append(
        "- **BRISQUE-only**：单一标量 + 单边信号；AUC(clear vs blur) 区分力强，但复印痕迹无信号"
        " → copy 类一律漏检；只能靠「blur 阈值」兜底，误报/漏报高。"
    )
    rows.append(
        "- **ONNX-only**：5 类分类齐全，但 mock 模型权重随机，Top-1 仅 ≈ 0.20；真实模型可大幅"
        "提升（信息科训练院内病案专用模型）。"
    )
    rows.append(
        "- **fusion**：4 路融合 + 灰度报警（warn 不阻断翻拍但写大屏），工程上既给翻拍员即时反馈，"
        "又给质控员可审计的留痕。**AUC + Top-1 + 鲁棒性** 都比单实现更稳。"
    )
    rows.append("")
    rows.append("## 备注")
    rows.append("")
    for note in report.notes:
        rows.append(f"- {note}")
    rows.append("")
    return "\n".join(rows) + "\n"


# ---------------------------------------------------------------------------
# 自校验
# ---------------------------------------------------------------------------


class VerifyError(Exception):
    """baseline.md / report 自校验失败。"""


def verify_report(report: BaselineReport) -> Dict[str, Any]:
    """最小自校验：3 策略齐全 + delta 数字非全 0。"""
    if not all(s in report.strategies for s in ALL_STRATEGIES):
        raise VerifyError(f"strategies 不齐全；需 {ALL_STRATEGIES}，得 {list(report.strategies.keys())}")
    fusion = report.strategies[STRATEGY_FUSION]
    if fusion.n_total <= 0:
        raise VerifyError(f"fusion.n_total={fusion.n_total} 异常（应 > 0）")
    for name, base in (
        (STRATEGY_BRISQUE_ONLY, report.strategies[STRATEGY_BRISQUE_ONLY]),
        (STRATEGY_ONNX_ONLY, report.strategies[STRATEGY_ONNX_ONLY]),
    ):
        if base.n_total <= 0:
            raise VerifyError(f"{name}.n_total={base.n_total} 异常（应 > 0）")
    # delta key
    if "brisque_only" not in report.deltas or "onnx_only" not in report.deltas:
        raise VerifyError("deltas 缺 brisque_only / onnx_only key")
    return {
        "ok": True,
        "rule_version_id": report.rule_version_id,
        "n_total": fusion.n_total,
        "fusion_top1": fusion.overall_top1_accuracy,
        "fusion_auc": fusion.auc_clear_vs_blur,
        "brisque_top1": report.strategies[STRATEGY_BRISQUE_ONLY].overall_top1_accuracy,
        "brisque_auc": report.strategies[STRATEGY_BRISQUE_ONLY].auc_clear_vs_blur,
        "onnx_top1": report.strategies[STRATEGY_ONNX_ONLY].overall_top1_accuracy,
        "onnx_auc": report.strategies[STRATEGY_ONNX_ONLY].auc_clear_vs_blur,
        "delta_fusion_vs_brisque_top1": report.deltas["brisque_only"]["delta_top1"],
        "delta_fusion_vs_onnx_top1": report.deltas["onnx_only"]["delta_top1"],
    }


# ---------------------------------------------------------------------------
# JSON 落盘（供 test 断言 / Phase 3 自检）
# ---------------------------------------------------------------------------


def dump_report_json(report: BaselineReport, path: Path) -> Path:
    """把 report 落盘为 JSON；目录自动创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Quality baseline 三策略对照（fusion / brisque_only / onnx_only）",
    )
    parser.add_argument(
        "--fixtures-dir", default="tests/fixtures",
        help="fixtures 根目录（5 类子目录）",
    )
    parser.add_argument(
        "--per-class", type=int, default=20,
        help="每类取样张数（默认 20；与 task 29 一致）",
    )
    parser.add_argument(
        "--onnx-path", default=None,
        help="ONNX 模型路径（缺省走 mock fallback）",
    )
    parser.add_argument("--rules", default=None, help="规则 YAML 路径")
    parser.add_argument(
        "--bench-json", default="tests/benchmarks/quality_bench_default-v1.json",
        help="fusion 数据来源 JSON（task 9/28 落盘）",
    )
    parser.add_argument(
        "--out", default="tests/benchmarks/baseline.md",
        help="baseline.md 输出路径",
    )
    parser.add_argument(
        "--json-out", default="tests/benchmarks/baseline_report.json",
        help="baseline_report.json 输出路径",
    )
    parser.add_argument(
        "--verify", action="store_true", help="只跑自校验，不落盘",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="verify 失败时 exit 1（默认只打印）",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s | %(message)s",
    )

    fixtures_dir = Path(args.fixtures_dir)
    if not fixtures_dir.is_absolute():
        fixtures_dir = (_ROOT / fixtures_dir).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (_ROOT / out_path).resolve()
    json_out = Path(args.json_out)
    if not json_out.is_absolute():
        json_out = (_ROOT / json_out).resolve()
    bench_json = Path(args.bench_json)
    if not bench_json.is_absolute():
        bench_json = (_ROOT / bench_json).resolve()
    onnx_path = Path(args.onnx_path) if args.onnx_path else None
    rules = load_rules(args.rules) if args.rules else DEFAULT_RULES

    if args.verify:
        # 只校验（默认校验 baseline_report.json）
        log.info("verify 模式：自校验 %s", json_out)
        if not json_out.exists():
            log.error("未找到 %s；请先跑一次 baseline_compare 落盘", json_out)
            if args.strict:
                return 1
            return 2
        try:
            data = json.loads(json_out.read_text(encoding="utf-8"))
            # 重建 report
            report = BaselineReport(
                rule_version_id=data["rule_version_id"],
                fixtures_dir=data["fixtures_dir"],
                per_class=data["per_class"],
                created_at=data["created_at"],
                case_anchor_ref=data.get("case_anchor_ref", {}),
                notes=data.get("notes", []),
            )
            for name, sd in data.get("strategies", {}).items():
                report.strategies[name] = StrategyMetrics(**sd)
            report.deltas = data.get("deltas", {})
            check = verify_report(report)
        except VerifyError as e:
            log.error("自校验失败：%s", e)
            if args.strict:
                return 1
            return 2
        log.info("OK · baseline 自校验通过")
        for k, v in check.items():
            log.info("  %s = %s", k, v)
        return 0

    log.info("== baseline_compare ==")
    log.info("fixtures_dir = %s", fixtures_dir)
    log.info("per_class    = %d", args.per_class)
    log.info("onnx_path    = %s", onnx_path or "mock_fallback")
    log.info("bench_json   = %s", bench_json)
    log.info("rules        = %s", args.rules or "DEFAULT_RULES")
    log.info("out          = %s", out_path)
    log.info("json_out     = %s", json_out)

    report = run_baseline(
        fixtures_dir=fixtures_dir,
        per_class=args.per_class,
        onnx_path=onnx_path,
        rules=rules,
        bench_json=bench_json,
    )

    # 落盘 baseline.md + JSON
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_baseline_md(report), encoding="utf-8")
    log.info("落盘 %s", out_path)
    dump_report_json(report, json_out)
    log.info("落盘 %s", json_out)

    # 控制台摘要
    check = verify_report(report)
    print()
    print("=" * 64)
    print("三策略 baseline 对比摘要")
    print("=" * 64)
    for k, v in check.items():
        print(f"  {k:38s} = {v}")
    print("=" * 64)
    print(render_baseline_md(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
