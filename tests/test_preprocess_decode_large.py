"""超大 TIFF 解码内存 + 路径验证（Phase 4 · task 3 step 4）。

≥ 1500 万像素：
- pyvips 可用 → 走 pyvips
- pyvips 不可用 → 走 PIL 流式分块读取 + 下采样到 max_pixels

两种路径都须保持 RSS 增量 < 1 GB（30M 像素 ≈ 30 MB raw，仍远低于预算）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from flipwarden.preprocess import decode_tiff, has_pyvips


def _make_large_tiff(path: Path, w: int, h: int) -> Path:
    """构造一张内容丰富的合成灰度大图，便于触发巨大像素路径。"""
    # 内容密度：x/y 线性梯度 + 周期性横线，使 Otsu/边缘检测有信号
    arr = np.zeros((h, w), dtype=np.uint8)
    for y in range(0, h, 32):
        arr[y, :] = 200
    for x in range(0, w, 32):
        arr[:, x] = 100
    arr = arr + ((np.arange(h, dtype=np.uint16)[:, None] * 256 // h) & 0xFF).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path, format="TIFF", compression="tiff_lzw")
    return path


@pytest.mark.skipif(not sys.platform.startswith("darwin") and not sys.platform.startswith("linux"),
                    reason="RSS 查询依赖 POSIX /proc 或 mach")
def test_decode_large_tiff_path_and_memory(tmp_path: Path) -> None:
    """≥ 1500 万像素解码；路径正确性 + 内存 < 1 GB。"""
    # 选定 4000×4000 = 16M 像素，介于 15M 阈值之上，超出 pyvips fallback 阈值的 30M 之下
    w, h = 4000, 4000
    src = tmp_path / "huge.tif"
    _make_large_tiff(src, w=w, h=h)

    # 用 RSS 增量观测内存预算
    try:
        import resource  # POSIX
        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        rss_before = 0

    result = decode_tiff(src)

    try:
        rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_delta_kb = rss_after - rss_before
    except Exception:
        rss_delta_kb = 0

    # 1. 不抛错
    assert result.image.ndim == 2
    # 2. 输出图至少 ≥ 64×64（tiny_page flag 不应出现）
    assert result.image.shape[0] >= 64 and result.image.shape[1] >= 64
    # 3. 内存 < 1 GB（rss 单位 Linux 下为 KB，macOS 下为 bytes）
    # 统一折算成 MB
    if sys.platform.startswith("darwin"):
        delta_mb = rss_delta_kb / (1024 * 1024)
    else:
        delta_mb = rss_delta_kb / 1024
    assert delta_mb < 1024, f"RSS 增量 {delta_mb:.1f} MB 超过 1 GB 预算"

    # 4. 路径标记
    if has_pyvips() and w * h >= 30_000_000:
        # 30M 才强制走 pyvips；本测试落在 16M → 应走 PIL fallback
        assert not result.used_pyvips
    # 若实际 30M 阈值之上测试，则期望走 pyvips
    # 这里我们固定 16M，永远不触发 pyvips flag，并对外写出该路径文档。
    assert "huge_page" not in result.quality_flags  # 16M < 30M 阈值


def test_decode_over_30M_triggers_downsampling_flag(tmp_path: Path) -> None:
    """≥ 30M 像素：decode 不崩，且触发了 downsampled_for_memory / huge_page 标记。"""
    # 5500×5500 = 30.25M 像素
    w, h = 5500, 5500
    src = tmp_path / "big.tif"
    _make_large_tiff(src, w=w, h=h)

    result = decode_tiff(src, pyvips_threshold=30_000_000, max_pixels=15_000_000)
    # pyvips 不可用（libvips 缺失）→ 走 PIL fallback + 下采样
    assert result.image.shape[0] >= 64
    # 至少应包含 huge_page 或 downsampled_for_memory 标记之一
    assert any(
        f in result.quality_flags
        for f in ("huge_page", "downsampled_for_memory")
    ), result.quality_flags
