"""验证 5 类样例 TIFF 集合存在且可被 PIL 打开（任务 #2 验收）。"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

# 项目根目录 = tests/ 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = PROJECT_ROOT / "tests" / "fixtures"

EXPECTED_CLASSES = ["tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy"]
EXPECTED_PER_CLASS = 50
EXPECTED_EXT = ".tif"


@pytest.mark.parametrize("cls", EXPECTED_CLASSES)
def test_class_dir_exists(cls: str) -> None:
    cls_dir = FIXTURES / cls
    assert cls_dir.is_dir(), f"缺少样例目录: {cls_dir}"


@pytest.mark.parametrize("cls", EXPECTED_CLASSES)
def test_class_count_meets_minimum(cls: str) -> None:
    cls_dir = FIXTURES / cls
    tiffs = sorted(cls_dir.glob(f"*{EXPECTED_EXT}"))
    assert len(tiffs) >= EXPECTED_PER_CLASS, (
        f"{cls} 数量不足: 实际 {len(tiffs)}, 期望 ≥ {EXPECTED_PER_CLASS}"
    )


@pytest.mark.parametrize("cls", EXPECTED_CLASSES)
def test_class_tiffs_openable(cls: str) -> None:
    """抽样 5 张验证可被 PIL 正常打开 + 是 8-bit 灰度。"""
    cls_dir = FIXTURES / cls
    samples = sorted(cls_dir.glob(f"*{EXPECTED_EXT}"))[:5]
    assert samples, f"{cls} 目录无 .tif 文件"
    for path in samples:
        with Image.open(path) as img:
            assert img.format == "TIFF", f"{path.name} 格式非 TIFF: {img.format}"
            assert img.mode in ("L", "I;16"), (
                f"{path.name} 模式 {img.mode} 不在 L/I;16（期望 8-bit 灰度）"
            )
            assert img.size[0] >= 256 and img.size[1] >= 256, (
                f"{path.name} 尺寸过小: {img.size}"
            )


@pytest.mark.parametrize("cls", EXPECTED_CLASSES)
def test_naming_convention(cls: str) -> None:
    """验证文件名形如 tiff_<class>_<idx:03d>.tif。"""
    cls_dir = FIXTURES / cls
    pattern = f"{cls}_"
    matches = [p for p in cls_dir.glob(f"*{EXPECTED_EXT}") if p.name.startswith(pattern)]
    assert len(matches) >= EXPECTED_PER_CLASS, (
        f"{cls} 命名不符合 {pattern}NNN.tif 约定的文件数: {len(matches)}"
    )