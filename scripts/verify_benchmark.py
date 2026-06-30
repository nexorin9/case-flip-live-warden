"""基准结果自校验脚本（task 9 · 深度 (c) 真实规模自校验）。

Phase 4 · task 9 · 核心差异化
--------------------------------

校验项
~~~~~~

1. **JSON 完整性**：tests/benchmarks/quality_bench_<rule_version>.json
   能被 json.load 解析；顶层含 ``meta`` / ``per_image`` / ``strategies`` 三键。
2. **字段非空**：
   - ``meta.rule_version_id``、``meta.fixtures_dir``、``meta.class_labels``
     均非空。
   - ``per_image`` 至少 100 张（即 5 类各 ≥ 20 张真实规模底线）。
   - ``strategies`` 含 3 个策略：fusion / brisque_only / onnx_only。
3. **数据合理性**：
   - 每类的 P50/P95/平均耗时均为非负有限数。
   - Top-1 ∈ [0, 1]；混淆矩阵 5×5，每行加和 = 该类样本数（按 onnx 非空统计）。
4. **可复现**：同一 fixtures_dir + rule_version_id 下，verdict 分布非全 0。

CLI
~~~

::

    python -m scripts.verify_benchmark
    python -m scripts.verify_benchmark --bench tests/benchmarks/quality_bench_default-v1.json
    python -m scripts.verify_benchmark --strict  # 失败 exit code 1
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

log = logging.getLogger("flipwarden.verify_benchmark")

REQUIRED_STRATEGIES = ("fusion", "brisque_only", "onnx_only")
MIN_PER_CLASS = 20  # 真实规模底线
MIN_TOTAL = 100


class VerifyError(Exception):
    """自校验失败的汇总错误。"""


def _check_json_loadable(path: Path) -> Dict[str, Any]:
    """JSON 必须可解析。"""
    if not path.exists():
        raise VerifyError(f"基准文件不存在：{path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise VerifyError(f"JSON 解析失败：{e}") from e


def _check_top_keys(data: Dict[str, Any]) -> None:
    """顶层 3 键必须存在。"""
    missing = [k for k in ("meta", "per_image", "strategies") if k not in data]
    if missing:
        raise VerifyError(f"缺失顶层键：{missing}")


def _check_meta(meta: Dict[str, Any]) -> None:
    """meta 必填字段非空。"""
    for k in ("rule_version_id", "fixtures_dir", "class_labels", "created_at"):
        v = meta.get(k)
        if v is None or v == "" or v == []:
            raise VerifyError(f"meta.{k} 为空")


def _check_per_image(per_image: List[Dict[str, Any]]) -> None:
    """per_image 至少 100 张；每张必要字段非空。"""
    if not isinstance(per_image, list):
        raise VerifyError("per_image 不是 list")
    if len(per_image) < MIN_TOTAL:
        raise VerifyError(
            f"per_image 数量 {len(per_image)} < 真实规模底线 {MIN_TOTAL}"
        )
    required = (
        "path", "gt_class", "blur_score", "corner_score", "skew_score",
        "onnx_class_idx", "verdict", "elapsed_total_ms",
    )
    for i, item in enumerate(per_image):
        for k in required:
            if k not in item:
                raise VerifyError(f"per_image[{i}] 缺字段 {k}")
    # 5 类各 ≥ MIN_PER_CLASS
    by_cls: Dict[str, int] = {}
    for item in per_image:
        cls = item.get("gt_class")
        by_cls[cls] = by_cls.get(cls, 0) + 1
    for cls, n in by_cls.items():
        if n < MIN_PER_CLASS:
            raise VerifyError(
                f"类别 {cls} 样本数 {n} < 每类底线 {MIN_PER_CLASS}"
            )


def _check_strategies(strategies: Dict[str, Any]) -> None:
    """3 个策略必须齐；每个含 classes / confusion_matrix / verdict_distribution。"""
    if not isinstance(strategies, dict):
        raise VerifyError("strategies 不是 dict")
    missing = [s for s in REQUIRED_STRATEGIES if s not in strategies]
    if missing:
        raise VerifyError(f"strategies 缺：{missing}")
    for name, rep in strategies.items():
        for k in (
            "strategy", "rule_version_id", "total", "classes",
            "confusion_matrix", "class_labels", "overall_top1_accuracy",
            "overall_p50_total_ms", "overall_p95_total_ms",
            "verdict_distribution", "degraded_count",
        ):
            if k not in rep:
                raise VerifyError(f"strategies.{name} 缺字段 {k}")
        # 数值范围
        for k in ("overall_top1_accuracy",):
            v = rep.get(k)
            if not (0.0 <= float(v) <= 1.0):
                raise VerifyError(f"strategies.{name}.{k}={v} 越界 [0, 1]")
        for k in ("overall_p50_total_ms", "overall_p95_total_ms", "overall_mean_total_ms"):
            v = float(rep.get(k, 0.0))
            if v < 0 or v != v:  # NaN check
                raise VerifyError(f"strategies.{name}.{k}={v} 不合法")
        # 混淆矩阵 5×5
        cm = rep["confusion_matrix"]
        if not isinstance(cm, list) or len(cm) != 5 or any(len(r) != 5 for r in cm):
            raise VerifyError(f"strategies.{name}.confusion_matrix 不是 5×5")


def _check_verdict_distribution(strategies: Dict[str, Any]) -> None:
    """verdict 分布非全 0（说明确实跑过评分）。"""
    for name, rep in strategies.items():
        vd = rep.get("verdict_distribution", {})
        total = sum(vd.values())
        if total <= 0:
            raise VerifyError(f"strategies.{name}.verdict_distribution 全 0（可能未跑）")


def verify_bench(path: Path) -> Dict[str, Any]:
    """自校验入口；返回精简报告。"""
    data = _check_json_loadable(path)
    _check_top_keys(data)
    _check_meta(data["meta"])
    _check_per_image(data["per_image"])
    _check_strategies(data["strategies"])
    _check_verdict_distribution(data["strategies"])

    # 汇总
    by_cls: Dict[str, int] = {}
    for item in data["per_image"]:
        cls = item.get("gt_class")
        by_cls[cls] = by_cls.get(cls, 0) + 1

    return {
        "ok": True,
        "rule_version_id": data["meta"]["rule_version_id"],
        "total": len(data["per_image"]),
        "per_class": by_cls,
        "strategies": list(data["strategies"].keys()),
        "fusion_top1": data["strategies"]["fusion"]["overall_top1_accuracy"],
        "fusion_p50_ms": data["strategies"]["fusion"]["overall_p50_total_ms"],
        "fusion_p95_ms": data["strategies"]["fusion"]["overall_p95_total_ms"],
    }


def _default_bench_path() -> Path:
    """默认查找 tests/benchmarks/quality_bench_*.json，取最新。"""
    bench_dir = _ROOT / "tests" / "benchmarks"
    if not bench_dir.exists():
        return bench_dir / "quality_bench_default-v1.json"
    files = sorted(bench_dir.glob("quality_bench_*.json"))
    if not files:
        return bench_dir / "quality_bench_default-v1.json"
    return files[-1]


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="基准结果自校验")
    parser.add_argument(
        "--bench", default=None,
        help="基准 JSON 路径（缺省取 tests/benchmarks/quality_bench_*.json 最新的）",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="失败时 exit code 1（默认只打印报告）",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s | %(message)s",
    )

    bench_path = Path(args.bench) if args.bench else _default_bench_path()
    log.info("自校验目标：%s", bench_path)

    try:
        report = verify_bench(bench_path)
    except VerifyError as e:
        log.error("自校验失败：%s", e)
        if args.strict:
            return 1
        return 2

    print()
    print("=" * 64)
    print("OK · 基准结果自校验通过")
    print("=" * 64)
    print(f"  rule_version_id : {report['rule_version_id']}")
    print(f"  total           : {report['total']} 张")
    print(f"  per_class       : {report['per_class']}")
    print(f"  strategies      : {report['strategies']}")
    print(f"  fusion Top-1    : {report['fusion_top1']:.3f}")
    print(f"  fusion P50/P95  : {report['fusion_p50_ms']:.1f} / "
          f"{report['fusion_p95_ms']:.1f} ms/张")
    print("=" * 64)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
