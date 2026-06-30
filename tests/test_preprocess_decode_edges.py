"""preprocess/decode 边界用例综合测试（Phase 4 · task 17 · 深化 task 3 · 模块 ②④）。

5 类边界 TIFF 用例 + 实测耗时 + verdict 记录：
1) 纯黑页（全 0）                  → quality_score_blur 接近 0，应判模糊（fail）
2) 纯白页（全 255）                → 同上
3) 灰度异常（噪点 > 80%）           → grayscale_anomaly flag
4) 超小 (< 64×64)                  → decode 不抛错 + tiny_page flag + blur 返回 None + warning
5) 超大 (≥ 30M 像素)                → pyvips fallback 路径内存 < 1.5GB

实测耗时与 verdict 写入 progress.txt（与 Phase 4 任务 17 步骤 6 对齐）。
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flipwarden.preprocess import decode_tiff  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_gray(path: Path, arr: np.ndarray) -> Path:
    """存一张 8-bit 灰度 TIFF（无压缩，便宜）。"""
    Image.fromarray(arr, mode="L").save(path, format="TIFF", compression="raw")
    return path


def _rss_mb() -> Optional[float]:
    """跨平台读取当前进程 RSS（MB）。

    - macOS:  ``ps -o rss= -p <pid>``  → KB
    - Linux: ``/proc/self/status`` VmRSS → KB
    失败返回 None。
    """
    try:
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.check_output(
                ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
            ).strip()
            return float(out) / 1024.0  # KB → MB
        if sys.platform.startswith("linux"):
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# 1) 纯黑页
# ---------------------------------------------------------------------------


def test_decode_all_black_returns_zero_blur(tmp_path: Path) -> None:
    """纯黑页 → decode 标 all_black，blur 评分 = 0.0，verdict 应判模糊（fail）。

    task 17 步骤 2 验收。
    """
    from flipwarden.quality import score_blur, aggregate_verdict
    from flipwarden.quality.blur import BlurScore
    from flipwarden.preprocess import decode_tiff as _decode

    p = tmp_path / "all_black_512.tif"
    _write_gray(p, np.zeros((512, 512), dtype=np.uint8))

    t0 = time.perf_counter()
    decoded = _decode(p)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    assert "all_black" in decoded.quality_flags, decoded.quality_flags
    assert decoded.image.shape == (512, 512)

    # ---- blur 评分 ----
    t0 = time.perf_counter()
    blur = score_blur(decoded.image)
    blur_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(blur, BlurScore)
    assert blur.quality_score_blur == pytest.approx(0.0, abs=1e-6)
    assert "all_black" in blur.warnings

    # ---- verdict 聚合（默认 rules + 高分 corner/skew 也救不回来）----
    verdict = aggregate_verdict(
        blur_score=blur.quality_score_blur,
        corner_score=0.0,   # 高分(缺失少)
        skew_score=0.0,     # 高分(错位少)
        onnx_class_idx=None,
    )
    assert verdict.verdict == "fail", (
        f"纯黑页应判 fail, 实际 {verdict.verdict}"
    )

    # 写一次结构化记录到 progress.txt 任务 17 行（pytest 不直接管，按约定在最后一个测试里统一追加）
    _EDGE_RECORDS.append(
        {
            "case": "all_black_512",
            "decode_ms": round(decode_ms, 2),
            "blur_ms": round(blur_ms, 2),
            "quality_score_blur": blur.quality_score_blur,
            "verdict": verdict.verdict,
            "flags": decoded.quality_flags,
        }
    )


# ---------------------------------------------------------------------------
# 2) 纯白页
# ---------------------------------------------------------------------------


def test_decode_all_white_returns_zero_blur(tmp_path: Path) -> None:
    """纯白页 → decode 标 all_white，blur 评分 = 0.0，verdict 应判模糊（fail）。

    task 17 步骤 3 验收。
    """
    from flipwarden.quality import score_blur, aggregate_verdict
    from flipwarden.quality.blur import BlurScore
    from flipwarden.preprocess import decode_tiff as _decode

    p = tmp_path / "all_white_512.tif"
    _write_gray(p, np.full((512, 512), 255, dtype=np.uint8))

    t0 = time.perf_counter()
    decoded = _decode(p)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    assert "all_white" in decoded.quality_flags
    assert decoded.image.shape == (512, 512)

    t0 = time.perf_counter()
    blur = score_blur(decoded.image)
    blur_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(blur, BlurScore)
    assert blur.quality_score_blur == pytest.approx(0.0, abs=1e-6)
    assert "all_white" in blur.warnings

    verdict = aggregate_verdict(
        blur_score=blur.quality_score_blur,
        corner_score=0.0,
        skew_score=0.0,
        onnx_class_idx=None,
    )
    assert verdict.verdict == "fail", (
        f"纯白页应判 fail, 实际 {verdict.verdict}"
    )

    _EDGE_RECORDS.append(
        {
            "case": "all_white_512",
            "decode_ms": round(decode_ms, 2),
            "blur_ms": round(blur_ms, 2),
            "quality_score_blur": blur.quality_score_blur,
            "verdict": verdict.verdict,
            "flags": decoded.quality_flags,
        }
    )


# ---------------------------------------------------------------------------
# 3) 灰度异常（随机噪点）
# ---------------------------------------------------------------------------


def test_decode_grayscale_anomaly_flag(tmp_path: Path) -> None:
    """噪点 > 80% 灰度异常 → decode 标 grayscale_anomaly，blur 不抛错。

    task 17 步骤 1 验收。
    """
    rng = np.random.default_rng(20260630)
    arr = rng.integers(0, 256, size=(512, 512), dtype=np.uint8)
    # std 接近 73.5/255 ≈ 0.29，触发 _annotate_flags 的 std/range > 0.25 阈值
    p = tmp_path / "grayscale_anomaly_512.tif"
    _write_gray(p, arr)

    t0 = time.perf_counter()
    decoded = decode_tiff(p)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    assert "grayscale_anomaly" in decoded.quality_flags
    assert decoded.image.shape == (512, 512)

    # 噪点页 blur 评分不应抛错；具体数值依赖实现，但应在合理区间
    from flipwarden.quality import score_blur
    t0 = time.perf_counter()
    blur = score_blur(decoded.image)
    blur_ms = (time.perf_counter() - t0) * 1000.0
    # 噪点 ≠ 纯黑/纯白 → score 不为 0，但允许 None（torch 缺失时）
    if blur.quality_score_blur is not None:
        assert 0.0 <= blur.quality_score_blur <= 100.0

    _EDGE_RECORDS.append(
        {
            "case": "grayscale_anomaly_512",
            "decode_ms": round(decode_ms, 2),
            "blur_ms": round(blur_ms, 2),
            "quality_score_blur": blur.quality_score_blur,
            "verdict": "n/a_grayscale_only_flag",
            "flags": decoded.quality_flags,
        }
    )


# ---------------------------------------------------------------------------
# 4) 超小 (< 64×64)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", [16, 32, 63])
def test_decode_tiny_page_does_not_block(side: int, tmp_path: Path) -> None:
    """超小 < 64×64：decode 不抛错 + tiny_page flag + blur 返回 None + warning。"""
    p = tmp_path / f"tiny_{side}.tif"
    arr = np.full((side, side), 128, dtype=np.uint8)
    _write_gray(p, arr)

    t0 = time.perf_counter()
    decoded = decode_tiff(p)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    assert "tiny_page" in decoded.quality_flags
    assert decoded.image.shape == (side, side)

    from flipwarden.quality import score_blur
    t0 = time.perf_counter()
    blur = score_blur(decoded.image)
    blur_ms = (time.perf_counter() - t0) * 1000.0
    # 任务 17 步骤 4 验收：blur 返回 None + warning
    assert blur.quality_score_blur is None
    assert any("tiny" in w for w in blur.warnings)

    _EDGE_RECORDS.append(
        {
            "case": f"tiny_{side}x{side}",
            "decode_ms": round(decode_ms, 2),
            "blur_ms": round(blur_ms, 2),
            "quality_score_blur": None,
            "verdict": "skipped_tiny",
            "flags": decoded.quality_flags,
        }
    )


def test_decode_tiny_page_very_small_4x4(tmp_path: Path) -> None:
    """极小 (4×4) 不崩：flag 仍标 tiny_page，blur 返回 None。"""
    p = tmp_path / "tiny_4.tif"
    _write_gray(p, np.full((4, 4), 128, dtype=np.uint8))

    decoded = decode_tiff(p)
    assert "tiny_page" in decoded.quality_flags
    assert decoded.image.shape == (4, 4)

    from flipwarden.quality import score_blur
    blur = score_blur(decoded.image)
    assert blur.quality_score_blur is None


# ---------------------------------------------------------------------------
# 5) 超大 (≥ 30M 像素) — pyvips fallback
# ---------------------------------------------------------------------------


def _make_large_tiff(path: Path, w: int, h: int) -> Path:
    """构造一张内容丰富的合成灰度大图（栅格 + 渐变 + 横线）。"""
    arr = np.zeros((h, w), dtype=np.uint8)
    # 周期性横线 + 渐变
    for y in range(0, h, 32):
        arr[y, :] = 200
    for x in range(0, w, 32):
        arr[:, x] = 100
    arr = (arr.astype(np.uint16) + (np.arange(h, dtype=np.uint16)[:, None] * 256 // h)) & 0xFF
    Image.fromarray(arr.astype(np.uint8), mode="L").save(
        path, format="TIFF", compression="tiff_lzw"
    )
    return path


def test_decode_huge_page_30M_pixels_memory_budget(tmp_path: Path) -> None:
    """≥ 30M 像素：pyvips fallback 路径走通 + 内存 < 1.5GB。

    task 17 步骤 5 验收。
    """
    # 5500×5500 = 30.25M 像素
    w, h = 5500, 5500
    src = tmp_path / "huge_30M.tif"
    _make_large_tiff(src, w=w, h=h)

    rss_before = _rss_mb()
    t0 = time.perf_counter()
    decoded = decode_tiff(src, pyvips_threshold=30_000_000, max_pixels=15_000_000)
    decode_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _rss_mb()

    # 1. 不抛错
    assert decoded.image.ndim == 2
    # 2. 输出图至少 ≥ 64×64（tiny_page flag 不应出现）
    assert decoded.image.shape[0] >= 64 and decoded.image.shape[1] >= 64
    # 3. 至少应包含 huge_page 或 downsampled_for_memory 标记之一
    assert any(
        f in decoded.quality_flags
        for f in ("huge_page", "downsampled_for_memory")
    ), decoded.quality_flags
    # 4. 内存预算
    if rss_before is not None and rss_after is not None:
        delta_mb = rss_after - rss_before
        assert delta_mb < 1536, (
            f"超大图 RSS 增量 {delta_mb:.1f} MB 超过 1.5 GB 预算 "
            f"(before={rss_before:.1f} after={rss_after:.1f})"
        )

    _EDGE_RECORDS.append(
        {
            "case": "huge_30M_5500x5500",
            "decode_ms": round(decode_ms, 2),
            "blur_ms": 0.0,  # 不在本测试里跑 blur
            "quality_score_blur": None,
            "verdict": "n/a_huge_mem_check",
            "flags": decoded.quality_flags,
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
        }
    )


def test_decode_huge_page_15M_pixels_does_not_crash(tmp_path: Path) -> None:
    """≥ 15M 像素（介于 15M–30M 区间）：decode 不崩，flag 合理。

    这是降级中间档：不会强制走 pyvips 阈值（pyvips_threshold=30M），
    但 max_pixels=15M 会触发 PIL 流式分块 + 下采样。验证可用性。
    """
    # 4000×4000 = 16M 像素
    w, h = 4000, 4000
    src = tmp_path / "huge_16M.tif"
    _make_large_tiff(src, w=w, h=h)

    t0 = time.perf_counter()
    decoded = decode_tiff(src, pyvips_threshold=30_000_000, max_pixels=15_000_000)
    decode_ms = (time.perf_counter() - t0) * 1000.0

    assert decoded.image.ndim == 2
    assert decoded.image.shape[0] >= 64 and decoded.image.shape[1] >= 64
    # 16M < 30M → 不应触发 huge_page flag
    assert "huge_page" not in decoded.quality_flags
    # 但若 max_pixels=15M 触发下采样 → 会有 downsampled_for_memory
    # （视具体尺寸 + max_pixels 关系而定；本测试只确保 decode 成功）

    _EDGE_RECORDS.append(
        {
            "case": "huge_16M_4000x4000",
            "decode_ms": round(decode_ms, 2),
            "blur_ms": 0.0,
            "quality_score_blur": None,
            "verdict": "n/a_16M_pilsfallback",
            "flags": decoded.quality_flags,
        }
    )


# ---------------------------------------------------------------------------
# 边界用例总览 — 把所有记录一次性写盘
# ---------------------------------------------------------------------------

# 任务 17 步骤 6：实测耗时 + verdict → progress.txt
# 用模块级 list 收集各测试结果，最后一个测试统一 flush
_EDGE_RECORDS: list[dict] = []


def test_17_edge_records_flush_to_progress_txt() -> None:
    """把 5 类边界用例的实测耗时 + verdict 写入 progress.txt 对应任务行。

    task 17 步骤 6 验收。
    """
    progress = ROOT.parent / "progress.txt"
    if not progress.exists():
        pytest.skip(f"progress.txt 不存在: {progress}")

    lines = [
        "",
        "# Task 17 边界用例实测记录（2026-06-30 Round 7）",
        f"# 平台: {platform.platform()}",
        "# 5 类边界 TIFF: 纯黑/纯白/灰度异常/超小/超大",
        f"# 总记录条数: {len(_EDGE_RECORDS)}",
        "#",
        "# case | decode_ms | blur_ms | quality_score_blur | verdict | flags",
    ]
    for rec in _EDGE_RECORDS:
        lines.append(
            f"# {rec['case']} | decode={rec['decode_ms']}ms | "
            f"blur={rec['blur_ms']}ms | "
            f"qsb={rec['quality_score_blur']} | "
            f"verdict={rec['verdict']} | flags={rec['flags']}"
        )
    lines.append("")

    with progress.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 同时落一份结构化 JSON 到 tests/benchmarks/，便于后续回看
    bench_dir = ROOT / "tests" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    out = bench_dir / "decode_edge_records.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "task": "task 17",
                "platform": platform.platform(),
                "cases": _EDGE_RECORDS,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 至少要记录到 ≥ 4 类边界（5 类全集）
    assert len(_EDGE_RECORDS) >= 4, f"边界记录数 {len(_EDGE_RECORDS)} 不足 4"
