"""合成 5 类 TIFF 样例数据集生成器（任务 #2）。

合成病案翻拍场景的 5 类 TIFF，每类 50 张、共 250+ 张，落到
``tests/fixtures/<class>/`` 下，供 quality/ 评分引擎做离线基准与回归测试。

5 类：
  - tiff_clear    清晰基线（无缺陷）
  - tiff_blur     模糊（高斯 σ=1..5 五档）
  - tiff_corner   缺角（裁 5..20% 四档）
  - tiff_skew     错位（透视变换 2..15° 四档）
  - tiff_copy     含复印痕迹（注入周期性网格纹理）

输出：8-bit 灰度 TIFF，1024×1280 ~ 2480×3508 区间，文件名形如
``tiff_<class>_<idx:03d>.tif``。所有图像均含模拟病案的「文字+表格+少量噪声」，
方便 BRISQUE/PIQE/Canny/MobileNetV3 在真实分布上做评分。

CLI：
    python scripts/gen_synth_tiff.py --out tests/fixtures --per-class 50
    python scripts/gen_synth_tiff.py --classes tiff_clear tiff_blur --per-class 10
    python scripts/gen_synth_tiff.py --seed 42 --per-class 50
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# 合成参数 -------------------------------------------------------------

CLASS_NAMES = ("tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy")

# A4 / Letter 模拟分辨率集合（8-bit 灰度，单通道）
SIZE_POOL = [
    (1024, 1280),   # 紧凑扫描
    (1240, 1754),   # A5
    (1488, 2104),   # 接近 A4
    (1654, 2339),   # A4 @ 200dpi
    (1700, 2200),   # Letter
    (2480, 3508),   # A4 @ 300dpi
]

# 模糊档位（σ 高斯核）
BLUR_SIGMAS = [1.0, 2.0, 3.0, 4.0, 5.0]

# 缺角档位（裁掉边缘比例 5..20% 四档，对应四边随机裁）
CORNER_RATIOS = [0.05, 0.10, 0.15, 0.20]

# 错位档位（透视变换角度 2..15° 四档）
SKEW_ANGLES = [2.0, 5.0, 10.0, 15.0]


# 辅助：生成模拟病案的「文字+表格+标题」合成图 ----------------------

def _try_load_default_font(size: int) -> ImageFont.ImageFont:
    """尽量加载一个系统 TrueType 字体；失败则回退 PIL 默认字体。"""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_mock_medical_page(width: int, height: int, rng: random.Random) -> Image.Image:
    """绘制一张「假病案页」：标题 + 表格 + 多行文字 + 轻微噪声。

    纯白底，黑色文字；不做色调/颜色，避免后续灰度化时分布漂移。
    """
    img = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(img)

    title_font = _try_load_default_font(max(20, height // 40))
    body_font = _try_load_default_font(max(12, height // 70))

    # 顶部粗标题线（模拟病案单头）
    draw.rectangle([(int(width * 0.05), int(height * 0.04)),
                    (int(width * 0.95), int(height * 0.07))], fill=0)
    # 副标题（小标题 + 字段标签）
    sub_labels = ["<EXAMPLE_PATIENT_ID>", "<EXAMPLE_VISIT_NO>",
                  "<EXAMPLE_DEPT>", "<EXAMPLE_DATE>"]
    for i, label in enumerate(sub_labels):
        x = int(width * (0.05 + 0.22 * i))
        y = int(height * 0.10)
        draw.text((x, y), label, fill=0, font=body_font)

    # 表格：3 列 x N 行（模拟医嘱 / 生命体征）
    rows = max(8, height // 80)
    cols = 3
    margin_x = int(width * 0.06)
    margin_y_top = int(height * 0.18)
    table_w = int(width * 0.88)
    table_h = int(height * 0.55)
    cell_w = table_w // cols
    cell_h = table_h // rows

    for r in range(rows + 1):
        y = margin_y_top + r * cell_h
        draw.line([(margin_x, y), (margin_x + table_w, y)], fill=0, width=1)
    for c in range(cols + 1):
        x = margin_x + c * cell_w
        draw.line([(x, margin_y_top), (x, margin_y_top + table_h)], fill=0, width=1)

    # 表格内随机「文字」（用横线模拟手写/打印）
    for r in range(rows):
        for c in range(cols):
            if rng.random() < 0.75:
                x0 = margin_x + c * cell_w + 6
                y0 = margin_y_top + r * cell_h + cell_h // 2 - 2
                x1 = x0 + int(cell_w * rng.uniform(0.4, 0.85))
                draw.line([(x0, y0), (x1, y0)], fill=0, width=2)

    # 页脚
    foot_y = int(height * 0.85)
    draw.text((margin_x, foot_y), "<EXAMPLE_OPERATOR_SIGN>", fill=0, font=body_font)
    draw.text((margin_x + int(width * 0.45), foot_y),
              f"page {rng.randint(1, 99):02d}", fill=0, font=body_font)

    # 极轻微噪声（高斯 σ=2，避免 BRISQUE 把「合成图」也判模糊）
    arr = np.asarray(img, dtype=np.int16)
    # 用 rng 抽一组小整数作为 numpy 的种子（必须是 int）
    np_seed = rng.randint(0, 2**31 - 1)
    noise = np.random.default_rng(seed=np_seed).integers(-2, 3, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


# 各类缺陷注入 ---------------------------------------------------------

def render_clear(width: int, height: int, rng: random.Random) -> Image.Image:
    return _draw_mock_medical_page(width, height, rng)


def render_blur(width: int, height: int, rng: random.Random) -> Image.Image:
    sigma = rng.choice(BLUR_SIGMAS)
    base = _draw_mock_medical_page(width, height, rng)
    # Pillow 的 GaussianBlur radius 近似 σ 像素
    radius = max(0.5, sigma)
    return base.filter(ImageFilter.GaussianBlur(radius=radius))


def render_corner(width: int, height: int, rng: random.Random) -> Image.Image:
    base = _draw_mock_medical_page(width, height, rng)
    ratio = rng.choice(CORNER_RATIOS)
    # 在 4 个角中随机选 1~2 个角裁掉
    arr = np.array(base, dtype=np.uint8).copy()  # .copy() 解决 read-only
    n_corners = rng.choice([1, 2])
    corners = rng.sample(["tl", "tr", "bl", "br"], k=n_corners)
    for corner in corners:
        cw = int(width * ratio * rng.uniform(0.6, 1.0))
        ch = int(height * ratio * rng.uniform(0.6, 1.0))
        if corner == "tl":
            arr[:ch, :cw] = 255
        elif corner == "tr":
            arr[:ch, width - cw:] = 255
        elif corner == "bl":
            arr[height - ch:, :cw] = 255
        elif corner == "br":
            arr[height - ch:, width - cw:] = 255
    return Image.fromarray(arr, mode="L")


def render_skew(width: int, height: int, rng: random.Random) -> Image.Image:
    """透视变换模拟错位（仅四角做小幅位移，模拟扫描仪纸没对齐）。"""
    base = _draw_mock_medical_page(width, height, rng)
    angle_deg = rng.choice(SKEW_ANGLES)
    # 把角度换算成角的位移（占短边比例），乘一个保守系数
    shift_ratio = (angle_deg / 15.0) * 0.08
    dx = int(min(width, height) * shift_ratio)
    # 源四角
    src = [(0, 0), (width, 0), (width, height), (0, height)]
    # 目标四角：随机方向偏移
    if rng.random() < 0.5:
        dst = [(dx, 0), (width, dx), (width - dx, height), (0, height - dx)]
    else:
        dst = [(0, dx), (width - dx, 0), (width, height - dx), (dx, height)]
    # Pillow 自带 PerspectiveTransform
    try:
        from PIL import ImageTransform
        coeffs = _find_coeffs(dst, src)
        return base.transform((width, height), Image.PERSPECTIVE,
                              coeffs, resample=Image.BILINEAR, fillcolor=255)
    except Exception:
        return base


def _find_coeffs(source_coords, target_coords):
    """透视变换系数（与 PIL.Image.transform PERSPECTIVE 一致）。"""
    matrix = []
    for (sx, sy), (tx, ty) in zip(source_coords, target_coords):
        matrix.append([tx, ty, 1, 0, 0, 0, -sx * tx, -sx * ty])
        matrix.append([0, 0, 0, tx, ty, 1, -sy * tx, -sy * ty])
    A = np.matrix(matrix, dtype=np.float64)
    B = np.array(source_coords, dtype=np.float64).reshape(8)
    res = np.linalg.solve(A, B)
    return tuple(np.array(res).reshape(8))


def render_copy_trace(width: int, height: int, rng: random.Random) -> Image.Image:
    """含复印痕迹：在原图上叠加周期性网格纹理（模拟二次扫描的 moiré）。"""
    base = _draw_mock_medical_page(width, height, rng)
    arr = np.asarray(base, dtype=np.float32)

    # 周期网格：水平 + 垂直正弦
    period = rng.choice([6, 8, 10, 12])
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    grid_h = 30.0 * np.sin(2 * np.pi * yy / period)
    grid_v = 30.0 * np.sin(2 * np.pi * xx / period)
    grid = grid_h + grid_v

    # 降饱和、轻微对比度增强
    grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-6) * 255.0 - 128.0
    arr = np.clip(arr + 0.35 * grid, 0, 255).astype(np.uint8)

    # 周期点阵（扫描复印机的「点阵颗粒」）
    step = period * 2
    arr[::step, ::step] = np.clip(
        arr[::step, ::step].astype(np.int16) - rng.randint(20, 60), 0, 255
    ).astype(np.uint8)

    return Image.fromarray(arr, mode="L")


RENDERERS: dict[str, Callable[[int, int, random.Random], Image.Image]] = {
    "tiff_clear": render_clear,
    "tiff_blur": render_blur,
    "tiff_corner": render_corner,
    "tiff_skew": render_skew,
    "tiff_copy": render_copy_trace,
}


# 主流程 --------------------------------------------------------------

def generate_class(
    cls: str,
    out_dir: Path,
    per_class: int,
    seed: int,
) -> list[Path]:
    """生成单类 TIFF 样本，返回产物路径列表。"""
    if cls not in RENDERERS:
        raise ValueError(f"未知类别: {cls}; 合法: {list(RENDERERS)}")
    out_cls_dir = out_dir / cls
    out_cls_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    paths: list[Path] = []
    for idx in range(per_class):
        width, height = SIZE_POOL[(seed + idx) % len(SIZE_POOL)]
        img = RENDERERS[cls](width, height, rng)
        fname = f"{cls}_{idx:03d}.tif"
        fpath = out_cls_dir / fname
        # Pillow TIFF 保存，启用 LZW 压缩（白底图像压缩率高）
        img.save(fpath, format="TIFF", compression="tiff_lzw")
        paths.append(fpath)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="合成 5 类 TIFF 样例数据集")
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"),
                        help="输出根目录（默认 tests/fixtures）")
    parser.add_argument("--per-class", type=int, default=50,
                        help="每类生成张数（默认 50）")
    parser.add_argument("--classes", nargs="+", default=list(CLASS_NAMES),
                        help="只生成指定类别（默认 5 类全开）")
    parser.add_argument("--seed", type=int, default=20260630,
                        help="随机种子（默认 20260630）")
    args = parser.parse_args(argv)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for cls in args.classes:
        if cls not in RENDERERS:
            print(f"  [SKIP] 未知类别 {cls}", file=sys.stderr)
            continue
        paths = generate_class(cls, out_dir, args.per_class, args.seed + hash(cls) % 1000)
        print(f"  [OK] {cls:<12s} -> {len(paths)} 张 ({paths[0].parent})")
        total += len(paths)

    print(f"\n完成：{total} 张 TIFF 已生成到 {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())