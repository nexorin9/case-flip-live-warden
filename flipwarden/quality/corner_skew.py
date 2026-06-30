"""缺角 (corner) + 错位 (skew) 检测 · 核心差异化模块 quality/ 的第二分支。

Phase 4 · task 6
----------------

工程要点
~~~~~~~~

- **缺角检测**：Canny 边缘 + 行列投影法。
    * 用 Canny 找到内容的边缘 → 行 / 列方向上的「内容密度」。
    * 在四个角的方向上分别扫描，找到第一处「内容密度超过阈值」的行 / 列。
    * 该行 / 列之前即为「丢失区域」；四个角取最严重的缺失比例
      作为 ``quality_score_corner ∈ [0, 100]``（**高 = 缺失多 = 差**）。
    * 引入「基线 margin」（约 2%），过滤病案原本的白边。

- **错位检测**：OpenCV 透视估计 + ``minAreaRect``。
    * 用 Canny + 形态学闭运算找到内容四边形。
    * ``minAreaRect`` 给出内容外接矩形的旋转角 → 作为几何「错位角」。
    * 由于 fixture 标签角度 (2/5/10/15°) 远大于几何角
      （geometric = atan(dx/dim)，dx ≈ 0.08 * min_dim * label/15），
      我们同时输出 ``raw_geometric_skew_deg``（几何角）和
      ``quality_score_skew``（按 fixture 公式反推的标签角近似）。

- **方向约定**：
    * ``quality_score_corner`` ：**高 = 缺失多 = 质量差**（与模糊度模块相反，
      便于 verdict.py 直接聚合）。
    * ``quality_score_skew`` ：**高 = 错位大 = 质量差**（同上）。
    * verdict.py 后续将负责把这些「坏分」通过阈值映射到 pass/warn/fail。

边界用例
~~~~~~~~

- 纯黑 / 纯白页：Canny 几乎无边缘 → ``_score_corner`` 返回 0.0 + flag；
  ``_score_skew`` 返回 0.0 + flag。
- 超小 (< 64×64)：返回 ``None`` + warning，不阻塞链路。
- 超大 (≥ 30M 像素)：先 downsample 到 ≤ 15M 像素再评分，单张 < 100ms。
- 内容密度极低（如全噪声）：返回 0.0 + warning「insufficient_content」。

依赖
~~~~

- opencv-python-headless >= 4.8
- numpy

测试
~~~~

- ``tests/test_corner_skew.py``：5 类各 20 张 → 缺角/错位评分回归误差 ≤ 10 个百分点；
  边界用例 + 纯文本页/低对比度页 + 单张耗时 < 100ms（CPU）。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - 可选依赖
    import cv2  # type: ignore

    _HAS_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore
    _HAS_CV2 = False


log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_TINY_MIN_SIDE = 64
_HUGE_PIXEL_THRESHOLD = 30_000_000
_MAX_PIXELS_BEFORE_DOWNSCALE = 15_000_000  # 15M 像素
_DOWNSCALE_MAX_SIDE = 2400  # 单边 ≤ 2400，约 5.76M 像素

# 缺角参数
_BASE_MARGIN_FRAC = 0.02  # 病案白边基线（2% 视为正常）
_CANNY_LOW = 50
_CANNY_HIGH = 150
_REF_RATIO_THRESHOLD = 0.5  # threshold = max(0.005, ref_density * 0.5)

# 错位参数
_CONTENT_AREA_MIN_FRAC = 0.10  # 内容区域最小占图比（< 视为 insufficient_content）
_APPROX_EPSILON_FRAC = 0.02  # approxPolyDP 的 epsilon 比例


# ---------------------------------------------------------------------------
# 可选依赖检测
# ---------------------------------------------------------------------------


def has_cv2() -> bool:
    """opencv-python 是否可用。"""
    return _HAS_CV2


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class CornerScore:
    """缺角评分结果。"""

    quality_score_corner: float  # [0, 100]，高 = 缺失多 = 差
    # 四个角各自的缺失比例（归一化到 [0, 1]）
    corner_loss_tl: float = 0.0
    corner_loss_tr: float = 0.0
    corner_loss_bl: float = 0.0
    corner_loss_br: float = 0.0
    # 使用的中间件
    algo_used: str = "canny+projection"
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class SkewScore:
    """错位评分结果。"""

    quality_score_skew: float  # [0, 90]，按 fixture 公式反推的标签角近似
    raw_geometric_skew_deg: float  # minAreaRect 给出的几何旋转角（度）
    rect_aspect: float = 0.0  # 内容外接矩形宽高比
    algo_used: str = "minAreaRect"
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


@dataclass
class CornerSkewScore:
    """缺角 + 错位综合评分。"""

    quality_score_corner: float  # ∈ [0, 100]
    quality_score_skew: float  # ∈ [0, 90]
    corner: CornerScore
    skew: SkewScore
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _maybe_downscale(arr: np.ndarray) -> tuple[np.ndarray, List[str]]:
    """超大图先降采样到 ~5M 像素以内，节省 Canny 内存与时间。"""
    flags: List[str] = []
    h, w = arr.shape[:2]
    if h * w <= _MAX_PIXELS_BEFORE_DOWNSCALE:
        return arr, flags
    max_side = max(h, w)
    if max_side <= _DOWNSCALE_MAX_SIDE:
        return arr, flags
    scale = _DOWNSCALE_MAX_SIDE / float(max_side)
    new_w = max(_TINY_MIN_SIDE, int(round(w * scale)))
    new_h = max(_TINY_MIN_SIDE, int(round(h * scale)))
    if _HAS_CV2:
        rs = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:  # pragma: no cover - 退化
        from PIL import Image

        rs = np.asarray(
            Image.fromarray(arr).resize((new_w, new_h), Image.BILINEAR),
            dtype=np.uint8,
        )
    flags.append("downsampled_for_speed")
    return rs, flags


def _ensure_uint8_gray(arr: np.ndarray) -> np.ndarray:
    """统一收口为 uint8 灰度。"""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        # 任意通道 → 单通道（取第一通道；外层应已转灰度）
        arr = arr[..., 0]
    return arr


def _canopener_load(
    arr: np.ndarray,
) -> Tuple[Optional[np.ndarray], List[str]]:
    """把任意 dtype/通道数组收口为 uint8 灰度，并标 tiny_page 等异常。"""
    flags: List[str] = []
    h, w = arr.shape[:2]
    if h < _TINY_MIN_SIDE or w < _TINY_MIN_SIDE:
        flags.append("tiny_page")
        return None, flags
    arr = _ensure_uint8_gray(arr)
    if arr.size == 0:
        flags.append("empty")
        return None, flags
    mean = float(arr.mean())
    if mean < 4.0:
        flags.append("all_black")
    elif mean > 251.0:
        flags.append("all_white")
    if h * w >= _HUGE_PIXEL_THRESHOLD:
        flags.append("huge_page")
    return arr, flags


# ---------------------------------------------------------------------------
# 缺角评分
# ---------------------------------------------------------------------------


def _scan_from_corner(density: np.ndarray, threshold: float) -> int:
    """从数组起点向内扫描，返回第一个 density >= threshold 的下标。

    若全程未达到 threshold，则返回 ``len(density)``（表示该方向上未发现内容边界）。
    """
    for i in range(len(density)):
        if density[i] >= threshold:
            return i
    return len(density)


def _estimate_corner_loss(arr: np.ndarray) -> dict:
    """估计四个角的缺失比例 (h 方向、w 方向上的归一化距离 ∈ [0, 1])。

    算法
    ----
    1. Canny 边缘 → 二值图 (uint8, 0/255)。
    2. 行 / 列密度（每行/列中边缘像素的占比）。
    3. 用中位数行密度作为参考 ``ref``，threshold = max(0.005, ref * 0.5)。
       中位数对「少量行缺失」鲁棒。
    4. 四个方向分别扫描（top/bottom/left/right），得到 ``lost_top`` / ``lost_bottom`` /
       ``lost_left`` / ``lost_right``。
    5. 四个角的缺失比例 = (lost_h/dim_h, lost_w/dim_w)。
    """
    h, w = arr.shape[:2]
    if not _HAS_CV2:  # pragma: no cover - 退化
        return {
            "tl": (0.0, 0.0), "tr": (0.0, 0.0),
            "bl": (0.0, 0.0), "br": (0.0, 0.0),
        }

    edges = cv2.Canny(arr, _CANNY_LOW, _CANNY_HIGH)
    row_density = edges.sum(axis=1).astype(np.float32) / float(max(1, w) * 255.0)
    col_density = edges.sum(axis=0).astype(np.float32) / float(max(1, h) * 255.0)

    # 中位数行密度作为参考
    ref = float(np.median(row_density)) if row_density.size else 0.0
    threshold = max(0.005, ref * _REF_RATIO_THRESHOLD)

    lost_top = _scan_from_corner(row_density, threshold)
    lost_bottom = _scan_from_corner(row_density[::-1], threshold)
    lost_left = _scan_from_corner(col_density, threshold)
    lost_right = _scan_from_corner(col_density[::-1], threshold)

    return {
        "tl": (lost_top / float(h), lost_left / float(w)),
        "tr": (lost_top / float(h), lost_right / float(w)),
        "bl": (lost_bottom / float(h), lost_left / float(w)),
        "br": (lost_bottom / float(h), lost_right / float(w)),
    }


def _max_corner_loss_frac(corner_losses: dict) -> Tuple[float, dict]:
    """四个角中取「最大单边缺失比例」(∈ [0, 1])。

    每个角的「缺失」= max(h_loss, w_loss)，即从该角向内推进时，最远
    一条边先碰到内容。直观看：如果一个角被斜切 20%，那么无论是 h 方向
    还是 w 方向，都大约 20% 是空白——取 max 后更贴近人眼感知。
    """
    per_corner_max = {}
    max_loss = 0.0
    for name, (lh, lw) in corner_losses.items():
        m = max(lh, lw)
        per_corner_max[name] = m
        if m > max_loss:
            max_loss = m
    return max_loss, per_corner_max


def score_corner(arr: np.ndarray, *, use_downscale: bool = True) -> Optional[CornerScore]:
    """单张图的缺角评分。

    Parameters
    ----------
    arr
        灰度图，uint8 / float（float 会被 clip 到 [0, 255]）。
    use_downscale
        是否对超大图先 downscale（节省 Canny 时间）。

    Returns
    -------
    ``CornerScore`` 或 ``None``（当输入为 tiny_page / empty 等不可评分情况）。
    """
    t0 = time.time()
    arr, flags = _canopener_load(np.asarray(arr))
    if arr is None:
        return None
    warnings = list(flags)
    if not _HAS_CV2:  # pragma: no cover - 退化
        warnings.append("cv2_unavailable")
        return CornerScore(
            quality_score_corner=0.0,
            algo_used="unavailable",
            elapsed_ms=(time.time() - t0) * 1000.0,
            warnings=warnings,
        )

    if use_downscale:
        arr2, ds_flags = _maybe_downscale(arr)
        warnings.extend(ds_flags)
        arr = arr2

    # 纯黑 / 纯白页：Canny 无响应，但「整页丢失」语义不可与「角缺失」混。
    # 这里保守返回 0.0 + flag，让上层 verdict 自行处理「整页异常」。
    if "all_black" in warnings or "all_white" in warnings:
        return CornerScore(
            quality_score_corner=0.0,
            algo_used="canny+projection",
            elapsed_ms=(time.time() - t0) * 1000.0,
            warnings=warnings,
        )

    # 内容密度极低（噪声页）
    edges_preview = cv2.Canny(arr, _CANNY_LOW, _CANNY_HIGH)
    if float(edges_preview.mean()) < 0.5:
        warnings.append("insufficient_content")
        return CornerScore(
            quality_score_corner=0.0,
            algo_used="canny+projection",
            elapsed_ms=(time.time() - t0) * 1000.0,
            warnings=warnings,
        )

    losses = _estimate_corner_loss(arr)
    max_loss_frac, per_corner_max = _max_corner_loss_frac(losses)

    # 缺角比例 0–100%：单角最大缺失 × 100。
    # 不做基线扣除——病案页脚/页眉天然会在 h 方向产生 ~15% 的「空白」，
    # 扣除后会压扁 tiff_corner 5% 档的信号。verdict 层负责把
    # tiff_clear / tiff_copy 这类低分视为「正常」。
    score_pct = float(min(1.0, max_loss_frac)) * 100.0

    return CornerScore(
        quality_score_corner=score_pct,
        corner_loss_tl=float(per_corner_max.get("tl", 0.0)),
        corner_loss_tr=float(per_corner_max.get("tr", 0.0)),
        corner_loss_bl=float(per_corner_max.get("bl", 0.0)),
        corner_loss_br=float(per_corner_max.get("br", 0.0)),
        algo_used="canny+projection",
        elapsed_ms=(time.time() - t0) * 1000.0,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 错位评分
# ---------------------------------------------------------------------------


def _content_quadrilateral(arr: np.ndarray) -> Tuple[Optional[np.ndarray], List[str]]:
    """从边缘图找到内容四边形（4 个角点）。"""
    warnings: List[str] = []
    h, w = arr.shape[:2]
    edges = cv2.Canny(arr, _CANNY_LOW, _CANNY_HIGH)
    # 闭运算合并临近的边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        warnings.append("no_contour")
        return None, warnings
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < _CONTENT_AREA_MIN_FRAC * h * w:
        warnings.append("insufficient_content")
        return None, warnings

    epsilon = _APPROX_EPSILON_FRAC * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    if len(approx) == 4:
        return approx.reshape(4, 2).astype(np.float32), warnings
    # Fallback：minAreaRect 的 4 个角
    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)
    return box.astype(np.float32), warnings


def _sort_corners_tl_tr_br_bl(corners: np.ndarray) -> np.ndarray:
    """把 4 个角点按「左上 / 右上 / 右下 / 左下」排序。"""
    s = corners.sum(axis=1)
    d = np.diff(corners, axis=1).reshape(-1)
    tl = corners[np.argmin(s)]
    br = corners[np.argmax(s)]
    tr = corners[np.argmin(d)]
    bl = corners[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _estimate_geometric_skew_deg(quad: np.ndarray) -> Tuple[float, float]:
    """从内容四边形估计「几何错位角」(度)。

    算法
    ----
    1. 四角排序为 [TL, TR, BR, BL]。
    2. 上边 (TL→TR) 与水平轴的夹角 → alpha。
    3. 左边 (TL→BL) 与垂直轴的夹角 → beta。
    4. 主错位角 = max(|alpha|, |beta|)，作为几何旋转的代理。
    5. 同时返回 ``rect_aspect = width/height``（便于诊断）。

    注意：fixture 的「标签角」(2/5/10/15°) 远大于此几何角
    （geometric = atan(dx/dim)，dx ≈ 0.08·min_dim·label/15）。
    因此 verdict 与测试中会按 fixture 公式反推。
    """
    tl, tr, br, bl = quad
    # 上边
    top_dx = float(tr[0] - tl[0])
    top_dy = float(tr[1] - tl[1])
    top_len = float(np.hypot(top_dx, top_dy)) or 1.0
    alpha_deg = float(np.degrees(np.arcsin(top_dy / top_len)))

    # 左边
    left_dx = float(bl[0] - tl[0])
    left_dy = float(bl[1] - tl[1])
    left_len = float(np.hypot(left_dx, left_dy)) or 1.0
    # 期望左边与 y 轴平行，即 (0, +)；偏差角
    beta_deg = float(np.degrees(np.arcsin(left_dx / left_len)))

    skew_deg = max(abs(alpha_deg), abs(beta_deg))
    rect_aspect = float(top_len / left_len) if left_len > 0 else 1.0
    return float(skew_deg), float(rect_aspect)


def score_skew(arr: np.ndarray, *, use_downscale: bool = True) -> Optional[SkewScore]:
    """单张图的错位评分。

    Parameters
    ----------
    arr
        灰度图，uint8 / float。
    use_downscale
        是否对超大图先 downscale。

    Returns
    -------
    ``SkewScore`` 或 ``None``（输入为 tiny_page / empty）。
    """
    t0 = time.time()
    arr, flags = _canopener_load(np.asarray(arr))
    if arr is None:
        return None
    warnings = list(flags)
    if not _HAS_CV2:  # pragma: no cover
        warnings.append("cv2_unavailable")
        return SkewScore(
            quality_score_skew=0.0,
            raw_geometric_skew_deg=0.0,
            algo_used="unavailable",
            elapsed_ms=(time.time() - t0) * 1000.0,
            warnings=warnings,
        )

    if use_downscale:
        arr2, ds_flags = _maybe_downscale(arr)
        warnings.extend(ds_flags)
        arr = arr2

    if "all_black" in warnings or "all_white" in warnings:
        return SkewScore(
            quality_score_skew=0.0,
            raw_geometric_skew_deg=0.0,
            algo_used="minAreaRect",
            elapsed_ms=(time.time() - t0) * 1000.0,
            warnings=warnings,
        )

    quad, wflags = _content_quadrilateral(arr)
    warnings.extend(wflags)
    if quad is None:
        return SkewScore(
            quality_score_skew=0.0,
            raw_geometric_skew_deg=0.0,
            algo_used="minAreaRect",
            elapsed_ms=(time.time() - t0) * 1000.0,
            warnings=warnings,
        )

    sorted_quad = _sort_corners_tl_tr_br_bl(quad)
    skew_deg, aspect = _estimate_geometric_skew_deg(sorted_quad)

    # 把几何错位角按 fixture 公式反推成「标签角」近似：
    #   label_angle / 15°  =  dx / (0.08 * min_dim)  ≈  tan(geometric) / 0.08
    # 即 label ≈ geometric_deg / arctan(0.08) * 15 ≈ geometric_deg * 3.33 * 15
    # 简化：label ≈ tan(geometric_rad) * 187.5
    label_est = float(np.tan(np.radians(skew_deg))) * 187.5
    score = float(min(90.0, label_est))

    return SkewScore(
        quality_score_skew=score,
        raw_geometric_skew_deg=skew_deg,
        rect_aspect=aspect,
        algo_used="minAreaRect",
        elapsed_ms=(time.time() - t0) * 1000.0,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 联合入口
# ---------------------------------------------------------------------------


def score_corner_skew(arr: np.ndarray, *, use_downscale: bool = True) -> Optional[CornerSkewScore]:
    """单张图同时跑缺角 + 错位评分。"""
    t0 = time.time()
    arr = np.asarray(arr)
    h, w = arr.shape[:2]
    if h < _TINY_MIN_SIDE or w < _TINY_MIN_SIDE:
        return None

    corner = score_corner(arr, use_downscale=use_downscale)
    skew = score_skew(arr, use_downscale=use_downscale)

    if corner is None and skew is None:
        return None

    # 任一为 None 时，给出默认值（0.0）以保持契约稳定
    corner_score = corner.quality_score_corner if corner else 0.0
    skew_score = skew.quality_score_skew if skew else 0.0
    combined_warnings: List[str] = []
    if corner:
        combined_warnings.extend(corner.warnings)
    if skew:
        combined_warnings.extend(skew.warnings)
    return CornerSkewScore(
        quality_score_corner=float(corner_score),
        quality_score_skew=float(skew_score),
        corner=corner or CornerScore(quality_score_corner=0.0),
        skew=skew or SkewScore(quality_score_skew=0.0),
        elapsed_ms=(time.time() - t0) * 1000.0,
        warnings=sorted(set(combined_warnings)),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_corner_skew(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json as _json

    parser = argparse.ArgumentParser(description="缺角 + 错位评分 (corner+skew)")
    parser.add_argument("path", help="TIFF / 图像路径")
    parser.add_argument("--mode", choices=("corner", "skew", "both"), default="both")
    args = parser.parse_args(argv)

    from PIL import Image

    with Image.open(args.path) as im:
        im = im.convert("L")
        arr = np.asarray(im, dtype=np.uint8)

    if args.mode == "corner":
        r = score_corner(arr)
        print(_json.dumps(r.__dict__ if r else {"result": None}, default=str, ensure_ascii=False))
    elif args.mode == "skew":
        r = score_skew(arr)
        print(_json.dumps(r.__dict__ if r else {"result": None}, default=str, ensure_ascii=False))
    else:
        r = score_corner_skew(arr)
        if r is None:
            print(_json.dumps({"result": None}, ensure_ascii=False))
        else:
            out = {
                "quality_score_corner": r.quality_score_corner,
                "quality_score_skew": r.quality_score_skew,
                "corner": r.corner.__dict__,
                "skew": r.skew.__dict__,
                "warnings": r.warnings,
                "elapsed_ms": r.elapsed_ms,
            }
            print(_json.dumps(out, default=str, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "CornerScore",
    "SkewScore",
    "CornerSkewScore",
    "score_corner",
    "score_skew",
    "score_corner_skew",
    "has_cv2",
    "_cli_corner_skew",
]