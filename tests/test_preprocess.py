"""preprocess 模块单元测试（Phase 4 · task 3 step 3）。

覆盖：
- happy-path：decode_tiff + write_meta/read_meta 圆环读取
- 纯黑页（全 0）
- 全白页（全 255）
- 灰度异常页（噪点 > 80%）
- 超小 (< 64×64)
"""

from __future__ import annotations

import io
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from flipwarden.preprocess import (
    CapturedMeta,
    build_meta,
    decode_tiff,
    read_meta,
    write_meta,
)

# 项目根目录：tests/ 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
CLEAR_DIR = FIXTURES / "tiff_clear"


# ---------------------------------------------------------------------------
# happy-path：端到端解包 → 写 meta → 读回 → 断言三字段一致
# ---------------------------------------------------------------------------


def test_end_to_end_happy_path(tmp_path: Path) -> None:
    """抽样 3 张清晰页 → 解包 → 写 meta → 读回 → 断言三字段一致。"""
    samples = sorted(CLEAR_DIR.glob("tiff_clear_*.tif"))[:3]
    assert len(samples) >= 3, "fixtures 中清晰页不足 3 张"

    meta = build_meta(operator_id="<EXAMPLE_OPERATOR_A>")

    for src in samples:
        # 1. 解包
        result = decode_tiff(src)
        assert result.image.ndim == 2, f"{src.name} 非 2D 灰度: {result.image.shape}"
        assert result.image.dtype == np.uint8
        assert result.image.size > 0
        # 2. 写 meta（in_place）
        dst = tmp_path / f"{src.stem}_meta.tif"
        out = write_meta(src, meta, dst_path=dst)
        assert out.exists()
        # 3. 读回
        back = read_meta(out)
        assert back is not None
        assert back.operator_id == meta.operator_id
        assert back.device_fingerprint == meta.device_fingerprint
        assert back.captured_at == meta.captured_at
        # 4. 验时间戳是 ISO 8601
        # eg. 2026-06-30T05:25:00+00:00
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", back.captured_at)


def test_decode_clear_sample() -> None:
    """单张清晰页 decode 不抛错且 flags 不含 all_black/all_white。"""
    samples = sorted(CLEAR_DIR.glob("tiff_clear_*.tif"))
    assert samples, "fixtures/tiff_clear 为空"
    src = samples[0]
    result = decode_tiff(src)
    assert result.image.shape[0] >= 64 and result.image.shape[1] >= 64
    assert "all_black" not in result.quality_flags
    assert "all_white" not in result.quality_flags


# ---------------------------------------------------------------------------
# 异常用例
# ---------------------------------------------------------------------------


def _write_gray(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr, mode="L").save(path, format="TIFF", compression="raw")
    return path


def test_decode_all_black(tmp_path: Path) -> None:
    p = tmp_path / "all_black.tif"
    _write_gray(p, np.zeros((512, 512), dtype=np.uint8))
    result = decode_tiff(p)
    assert "all_black" in result.quality_flags
    # 不抛错，image 仍可用
    assert result.image.shape == (512, 512)


def test_decode_all_white(tmp_path: Path) -> None:
    p = tmp_path / "all_white.tif"
    _write_gray(p, np.full((512, 512), 255, dtype=np.uint8))
    result = decode_tiff(p)
    assert "all_white" in result.quality_flags
    assert result.image.shape == (512, 512)


def test_decode_grayscale_anomaly(tmp_path: Path) -> None:
    """灰度异常：随机噪点 std/255 > 0.8。"""
    rng = np.random.default_rng(20260630)
    arr = rng.integers(0, 256, size=(512, 512), dtype=np.uint8)
    p = tmp_path / "noise.tif"
    _write_gray(p, arr)
    result = decode_tiff(p)
    assert "grayscale_anomaly" in result.quality_flags
    assert result.image.shape == (512, 512)


def test_decode_tiny_page(tmp_path: Path) -> None:
    """超小 < 64×64 应不抛错，且带 tiny_page flag。"""
    p = tmp_path / "tiny.tif"
    _write_gray(p, np.full((32, 32), 128, dtype=np.uint8))
    result = decode_tiff(p)
    assert "tiny_page" in result.quality_flags
    # image 仍可消费
    assert result.image.shape == (32, 32)


def test_meta_overwrite_persists(tmp_path: Path) -> None:
    """连写两次，第二次应覆盖第一次（不同 operator_id）。"""
    src = next(iter(sorted(CLEAR_DIR.glob("tiff_clear_*.tif"))))
    a = build_meta(operator_id="<EXAMPLE_OPERATOR_A>")
    b = build_meta(operator_id="<EXAMPLE_OPERATOR_B>")
    p1 = tmp_path / "step1.tif"
    write_meta(src, a, dst_path=p1)
    p2 = tmp_path / "step2.tif"
    write_meta(p1, b, dst_path=p2)
    back = read_meta(p2)
    assert back is not None
    assert back.operator_id == "<EXAMPLE_OPERATOR_B>"


def test_meta_missing_fields_returns_none(tmp_path: Path) -> None:
    """完全裸 TIFF（无自定义 tag）→ read_meta 返回 None。"""
    src = next(iter(sorted(CLEAR_DIR.glob("tiff_clear_*.tif"))))
    p = tmp_path / "naked.tif"
    Image.open(src).save(p, format="TIFF", compression="raw")
    back = read_meta(p)
    assert back is None
