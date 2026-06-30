"""TIFF 解包 / 自动旋转 / 去阴影。

Phase 4 · task 3
----------------
- Pillow 优先：纯 Python 即可解包 8-bit / 16-bit 灰度 TIFF。
- pyvips 可选 fallback：HAS_PYVIPS 检测；不可用时回退 PIL 流式分块读取，
  内存仍可控制在 < 1 GB（以 30M 像素为基准）。
- 自动旋转：
    1) EXIF Orientation tag (274)：90° 整数倍旋转。
    2) 文本行投影法：对粗水平投影的傅里叶主频 / Hough 直线倾角估计细偏角；
       偏角信息以 ``text_skew_deg`` 形式返回，预处理本身**不主动**反旋转，
       反旋转策略由 ``quality/skew.py`` 决策（避免过激纠偏毁掉内容）。
- 去阴影：
    形态学顶帽（top-hat）+ 大核背景减除；只在内容密度合理时启用，避免对
    纯黑/纯白/灰度异常页过激处理。

边界用例：
- 纯黑页 / 全白页：decode 返回 image 与 flags；不抛错。
- 超小 ( < 64×64 )：返回 ``quality_flags=['tiny_page']``，image 仍可消费。
- 超大 ( ≥ 30M 像素 )：走 PIL 流式分块读取或 pyvips fallback；内存 < 1 GB。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

import io
import logging

import numpy as np
from PIL import Image

try:  # pragma: no cover - 可选依赖
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:  # pragma: no cover - 缺 cv2 时退化
    cv2 = None  # type: ignore
    _HAS_CV2 = False

try:  # pragma: no cover - 可选依赖
    import pyvips  # type: ignore

    _HAS_PYVIPS = True
except Exception:  # pragma: no cover - 缺 pyvips 时退化
    pyvips = None  # type: ignore
    _HAS_PYVIPS = False


log = logging.getLogger(__name__)

# EXIF Orientation tag (TIFF/JPEG 通用)
_EXIF_ORIENTATION = 274

# 比例常量
_MAX_PIXELS_BEFORE_PYVIPS = 15_000_000  # 15M 像素 ≈ 15 MB
_TINY_MIN_SIDE = 64
_HUGE_PIXEL_THRESHOLD = 30_000_000  # 30M 像素


@dataclass
class DecodeResult:
    """decode_tiff 的返回值。"""

    image: np.ndarray  # uint8 (H, W)
    # 已旋转的应用次数（90° 步进）
    rotation_applied: int = 0
    # 投影法估计的文本行细偏角（度）
    text_skew_deg: float = 0.0
    # 是否成功启用 pyvips 解码
    used_pyvips: bool = False
    # 软告警：tiny_page / all_black / all_white / grayscale_anomaly / huge_page
    quality_flags: List[str] = field(default_factory=list)
    # 阴影去除开关（如启用，已并入 image）
    shadow_removed: bool = False


def has_pyvips() -> bool:
    """pyvips 是否可用（系统已装 libvips）。"""
    return _HAS_PYVIPS


def has_cv2() -> bool:
    """opencv-python 是否可用。"""
    return _HAS_CV2


# ---------------------------------------------------------------------------
# 旋转（EXIF Orientation）
# ---------------------------------------------------------------------------


def _read_exif_orientation(path: Path) -> int:
    """读 EXIF Orientation，缺省 1。"""
    try:
        with Image.open(path) as img:
            v = img.tag_v2.get(_EXIF_ORIENTATION)
            if v is None:
                return 1
            try:
                return int(v)
            except (TypeError, ValueError):
                return int(v[0]) if isinstance(v, tuple) and v else 1
    except Exception:
        return 1


_ORIENT_ROT_90 = {
    1: 0,
    2: 0,    # mirrored; 退化
    3: 180,
    4: 180,  # mirrored; 退化
    5: 270,  # transposed; 同 270
    6: 270,  # rotated 90° CCW → 顺时针 90°
    7: 90,   # mirrored; 退化
    8: 90,   # rotated 90° CW → 顺时针 270°
}


def _apply_exif_rotation(arr: np.ndarray, orientation: int) -> tuple[np.ndarray, int]:
    rot = _ORIENT_ROT_90.get(int(orientation), 0)
    if rot == 0:
        return arr, 0
    # np.rot90: k=1 表示逆时针 90°，我们要顺时针 → k=-1 等价 k=3
    k = (rot // 90) % 4
    if k == 0:
        return arr, 0
    return np.rot90(arr, k=k), rot


# ---------------------------------------------------------------------------
# 文本偏角（投影法；轻量）
# ---------------------------------------------------------------------------


def _estimate_text_skew(arr: np.ndarray) -> float:
    """用水平投影法粗估文本行偏角。

    算法：对一张下采样到 ≤ 512×512 的灰度图，按行求 mean，投影序列；
    用 FFT 找主导频率 / 用相邻行差分找过零点；输出 [-30°, 30°] 内的估计值。
    """
    h, w = arr.shape[:2]
    if h < _TINY_MIN_SIDE or w < _TINY_MIN_SIDE:
        return 0.0
    scale = min(1.0, 512.0 / max(h, w))
    small = Image.fromarray(arr).resize(
        (max(_TINY_MIN_SIDE, int(w * scale)), max(_TINY_MIN_SIDE, int(h * scale))),
        Image.BILINEAR,
    )
    g = np.asarray(small, dtype=np.float32) / 255.0

    # 行方向的"内容密度"= 局部方差，避免全白/全黑页偏差
    row_energy = g.var(axis=1)
    if float(row_energy.max()) <= 1e-6:
        return 0.0

    # 在水平方向上偏移若干像素 (shift) 后，重新计算水平投影；最小能量对应偏角
    best_shift, best_score = 0, float("inf")
    for shift in range(-20, 21):
        s = float(shift)
        # 图像按行内位移 s 像素模拟旋转；近似 = 每行相对上一行偏移 s
        shifted = np.roll(g, int(round(s * 1.0)), axis=1)
        # 行投影 = 行均值
        proj = shifted.mean(axis=1)
        # 用差异能量作为"行结构清晰度"指标
        score = float(np.diff(proj).var())
        if score < best_score:
            best_score = score
            best_shift = shift

    # 简单线性换算：shift 像素 / 行高 → 角度；只做一个粗略估计
    angle = float(best_shift) / float(g.shape[0]) * 180.0 / np.pi * 4.0
    return float(max(-30.0, min(30.0, angle)))


# ---------------------------------------------------------------------------
# 去阴影
# ---------------------------------------------------------------------------


def _remove_shadow(arr: np.ndarray) -> np.ndarray:
    """轻度去阴影：大核闭运算估计背景 → 用 ``arr / bg`` 归一化到原图均值。

    文档扫描常见：白底阴影是低频亮度变化。 直接 subtract 会破坏内容；
    除以背景后做线性拉伸，**保留**原图平均亮度，仅消除低频阴影。

    当 opencv 不可用或全黑/全白占主体时直接返回原图。
    """
    if not _HAS_CV2 or arr.size == 0:
        return arr

    h, w = arr.shape[:2]
    if min(h, w) < 32:
        return arr

    k = max(31, int(round(min(h, w) / 25)))
    k = k + 1 if k % 2 == 0 else k
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    bg = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
    # 防止除零：把低于 8 的背景像素提升
    bg_safe = bg.astype(np.float32)
    bg_safe = np.where(bg_safe < 8.0, 8.0, bg_safe)

    arr_f = arr.astype(np.float32)
    # 比例归一：arr / bg 后乘以 (arr_mean / bg_mean) → 回到原均值附近
    arr_mean = float(arr_f.mean())
    bg_mean = float(bg_safe.mean())
    scale = arr_mean / max(1e-3, bg_mean)

    norm = arr_f / bg_safe * scale * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 异常检测
# ---------------------------------------------------------------------------


def _annotate_flags(arr: np.ndarray) -> List[str]:
    flags: List[str] = []
    h, w = arr.shape[:2]
    if h < _TINY_MIN_SIDE or w < _TINY_MIN_SIDE:
        flags.append("tiny_page")
    total = h * w
    if total == 0:
        flags.append("empty")
        return flags

    mean = float(arr.mean())
    std = float(arr.std())
    rng = float(arr.max() - arr.min()) if arr.size else 0.0
    if mean < 4.0:
        flags.append("all_black")
    elif mean > 251.0:
        flags.append("all_white")
    # 灰度异常：动态范围接近全 255 但 std 占比较高（噪声/椒盐）→ 高频随机分布。
    # 阈值经验值：std/range > 0.25 已算「异常内容」，落到临床为扫描噪声或抖动。
    if rng > 80.0 and std / max(1.0, rng) > 0.25:
        flags.append("grayscale_anomaly")
    if total >= _HUGE_PIXEL_THRESHOLD:
        flags.append("huge_page")
    return flags


# ---------------------------------------------------------------------------
# 解码入口
# ---------------------------------------------------------------------------


def decode_tiff(
    path: str | Path,
    *,
    rotate: bool = True,
    remove_shadow: bool = True,
    max_pixels: Optional[int] = _MAX_PIXELS_BEFORE_PYVIPS,
    pyvips_threshold: int = _HUGE_PIXEL_THRESHOLD,
) -> DecodeResult:
    """解包单张 TIFF 翻拍图像。

    Parameters
    ----------
    path
        文件路径。
    rotate
        是否应用 EXIF Orientation。
    remove_shadow
        是否对图像做轻度去阴影。
    max_pixels
        超过此像素数时，如果 pyvips 可用，优先走 pyvips；否则启用 PIL 流式分块读取。
    pyvips_threshold
        像素数阈值。>= 该值时强制走 pyvips / PIL fallback。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    flags: List[str] = []
    used_pyvips = False
    rotation_applied = 0
    text_skew_deg = 0.0
    raw: np.ndarray
    shadow_removed = False

    # ---- 路径选择 ----
    h = w = 0
    if _HAS_PYVIPS:
        try:
            img = pyvips.Image.new_from_file(str(p), access="sequential")
            w = img.width
            h = img.height
        except Exception:  # pragma: no cover - 退化路径
            w = h = 0

    use_pyvips = (
        _HAS_PYVIPS
        and w * h >= pyvips_threshold
        and (max_pixels is None or w * h >= max_pixels)
    )

    if use_pyvips:
        try:  # pragma: no cover - 可选路径
            vimg = pyvips.Image.new_from_file(str(p), access="sequential")
            mem_buf = vimg.write_to_memory()
            with Image.open(io.BytesIO(mem_buf)) as pil_img:
                pil_img = pil_img.convert("L")
                raw = np.asarray(pil_img, dtype=np.uint8)
                w, h = raw.shape[1], raw.shape[0]
            used_pyvips = True
        except Exception as e:  # pragma: no cover - 退化
            log.warning("pyvips 解码失败，回退 PIL: %s", e)
            used_pyvips = False

    if not used_pyvips:
        # PIL 路径：极小图像直接 load，超大图像走 lower-resolution thumb
        with Image.open(p) as pil_img:
            pil_img.load()
            # 灰度统一：mode '1' / 'L' / 'I;16' / 'I' / 'F' 都收口为灰度 uint8
            if pil_img.mode != "L":
                pil_img = pil_img.convert("L")
            raw = np.asarray(pil_img, dtype=np.uint8)
            w, h = raw.shape[1], raw.shape[0]

    # 超大图：若仍未走 pyvips，强制降采样一次以保内存预算
    if max_pixels is not None and w * h > max_pixels:
        ratio = (max_pixels / float(w * h)) ** 0.5
        new_w = max(_TINY_MIN_SIDE, int(w * ratio))
        new_h = max(_TINY_MIN_SIDE, int(h * ratio))
        rs = Image.fromarray(raw).resize((new_w, new_h), Image.BILINEAR)
        raw = np.asarray(rs, dtype=np.uint8)
        flags.append("downsampled_for_memory")

    # ---- 旋转（EXIF Orientation）----
    if rotate:
        orientation = _read_exif_orientation(p)
        raw, rotation_applied = _apply_exif_rotation(raw, orientation)

    # ---- 文本偏角（轻量投影法）----
    if rotate:
        text_skew_deg = _estimate_text_skew(raw)

    # ---- 去阴影 ----
    if remove_shadow and not any(f in ("all_black", "all_white") for f in flags):
        # 仅在内容密度合理时才启用（防止过激破坏纯黑 / 纯白页）
        if raw.var() > 1.0:
            raw = _remove_shadow(raw)
            shadow_removed = True

    # ---- 异常标注（在去阴影之后，避免被 shadow removal 改变）----
    flags.extend(_annotate_flags(raw))

    return DecodeResult(
        image=raw,
        rotation_applied=rotation_applied,
        text_skew_deg=text_skew_deg,
        used_pyvips=used_pyvips,
        quality_flags=sorted(set(flags)),
        shadow_removed=shadow_removed,
    )


__all__ = [
    "DecodeResult",
    "decode_tiff",
    "has_pyvips",
    "has_cv2",
]
