"""真实规模基准的 pytest 端到端验证（task 9 · 核心差异化 · 深度 b/c）。

Phase 4 · task 9
-----------------

测试两个层次：

1. **基准脚本可跑通**：
   - ``scripts/benchmark_quality.py`` 跑完后在
     ``tests/benchmarks/quality_bench_default-v1.json`` 落盘 250+ 张结果。
2. **自校验通过**：
   - ``scripts/verify_benchmark.py`` 能通过 JSON 完整性 + 字段非空检查。
3. **结论合理性**：
   - 整体 P50 耗时 < 500ms / 张（真实规模下边缘盒不能慢于翻拍节奏）。
   - 3 个策略都存在；fusion 比「仅 ONNX」在 verdict 分布上更分散
     （证明融合价值）。

降级兼容：若仓库尚未跑过 benchmark（首次拉代码），本测试会先跑一次
``benchmark_quality.py --per-class 5``（小规模）以产生 JSON，再做自校验。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# 仓库根目录
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_BENCH_DIR = _ROOT / "tests" / "benchmarks"
_SCRIPTS_DIR = _ROOT / "scripts"


def _latest_bench() -> Path | None:
    if not _BENCH_DIR.exists():
        return None
    files = sorted(_BENCH_DIR.glob("quality_bench_*.json"))
    return files[-1] if files else None


def _ensure_bench_exists(per_class: int = 5) -> Path:
    """若没有 bench JSON，跑一次小规模基准再返回路径。"""
    bench = _latest_bench()
    if bench is not None:
        return bench
    _BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(
        [sys.executable, "-m", "scripts.benchmark_quality",
         "--per-class", str(per_class),
         "--out-dir", str(_BENCH_DIR)],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if out.returncode != 0:
        pytest.fail(
            f"benchmark_quality 失败 (exit={out.returncode})\n"
            f"STDOUT: {out.stdout[-2000:]}\n"
            f"STDERR: {out.stderr[-2000:]}"
        )
    bench = _latest_bench()
    if bench is None:
        pytest.fail("benchmark 跑完但 tests/benchmarks 下无 JSON 落盘")
    return bench


def test_benchmark_full_run_250() -> None:
    """完整 5x50=250 张基准（task 9 主体）。"""
    bench = _ensure_bench_exists(per_class=50)
    data = json.loads(bench.read_text(encoding="utf-8"))

    # 1) 顶层 + 数量
    assert "per_image" in data and len(data["per_image"]) >= 250
    by_cls: dict[str, int] = {}
    for item in data["per_image"]:
        by_cls[item["gt_class"]] = by_cls.get(item["gt_class"], 0) + 1
    for cls in ("clear", "blur", "corner", "skew", "copy"):
        assert by_cls.get(cls, 0) >= 50, f"类别 {cls} 样本 {by_cls.get(cls)} < 50"

    # 2) 3 个策略都在
    strategies = data["strategies"]
    for name in ("fusion", "brisque_only", "onnx_only"):
        assert name in strategies, f"strategy 缺失 {name}"

    # 3) 整体 P50 耗时 < 500ms（真实规模下边缘盒可接受的延迟上限）
    fusion = strategies["fusion"]
    assert fusion["overall_p50_total_ms"] < 500.0
    assert fusion["overall_p95_total_ms"] < 2000.0

    # 4) 0 degraded（5 类评分引擎在 fixture 上都能跑通）
    assert fusion["degraded_count"] == 0

    # 5) verdict 分布非全 0
    vd = fusion["verdict_distribution"]
    assert sum(vd.values()) == 250

    # 6) 混淆矩阵 5×5
    cm = fusion["confusion_matrix"]
    assert len(cm) == 5 and all(len(r) == 5 for r in cm)


def test_benchmark_fusion_value() -> None:
    """融合版 vs 仅 ONNX：verdict 分布应更分散（融合价值证据）。"""
    bench = _ensure_bench_exists(per_class=50)
    data = json.loads(bench.read_text(encoding="utf-8"))
    fusion_vd = data["strategies"]["fusion"]["verdict_distribution"]
    onnx_vd = data["strategies"]["onnx_only"]["verdict_distribution"]

    # ONNX-only 在 mock 模型下 verdict 几乎全是 pass（mock 把所有都预测为 clear）
    # 融合版至少含 1 个非 pass verdict（corner/skew 标量评分触发 warn/fail）
    onnx_nonzero = sum(v for k, v in onnx_vd.items() if k != "pass")
    fusion_nonzero = sum(v for k, v in fusion_vd.items() if k != "pass")
    assert fusion_nonzero > onnx_nonzero, (
        f"融合版非 pass verdict 数 {fusion_nonzero} 应 > ONNX-only {onnx_nonzero}"
    )


def test_verify_benchmark_runs() -> None:
    """verify_benchmark.py 自校验通过。"""
    _ensure_bench_exists(per_class=5)
    out = subprocess.run(
        [sys.executable, "-m", "scripts.verify_benchmark", "--strict"],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, (
        f"verify_benchmark 失败 (exit={out.returncode})\n"
        f"STDOUT: {out.stdout}\nSTDERR: {out.stderr}"
    )
    assert "OK · 基准结果自校验通过" in out.stdout
