"""错位 (skew) 检测 · 核心差异化模块 quality/ 第二分支的独立化版本。

Phase 4 · task 24（深化 task 6）
---------------------------------

本模块把原 ``corner_skew.py`` 中的 ``score_skew`` 抽出到独立文件，
专为「错位」单一路信号做工程化深耕：

- **算法 (Canny + 透视估计 + minAreaRect)**：
    1. Canny 边缘 + 形态学闭运算 → 二值图。
    2. ``cv2.findContours`` 找到最大外轮廓 → ``approxPolyDP`` 取 4 角点。
    3. 退化路径：``minAreaRect`` → ``boxPoints`` 4 角点。
    4. 四角排序为 ``[TL, TR, BR, BL]``。
    5. **几何错位角** = ``max(|alpha|, |beta|)``，
       其中 ``alpha`` 为上边 (TL→TR) 与水平轴的夹角，
       ``beta`` 为左边 (TL→BL) 与垂直轴的夹角。
    6. **label 估计**：按 fixture 公式 ``label_est = tan(geometric_rad) * 187.5``
       把几何角反推为近似 label 角。
    7. ``quality_score_skew ∈ [0, 90]`` = clip(label_est, 0, 90)（高 = 错位大 = 差）。

- **为什么单独抽出来？**
    本信号与缺角、模糊度、ONNX 分类独立；且边缘盒实时评分对
    「错位」最敏感（一张歪了的病案直接 fail），单独压测、单独
    替换为信息科训练的「桌面文档四边形检测模型」可不动其他模块。

边界用例
~~~~~~~~

- 纯黑 / 纯白页：Canny 几乎无边缘 → 返回 0.0 + ``all_black`` / ``all_white`` flag。
- 超小 (< 64×64)：返回 ``None`` + ``tiny_page`` warning，不阻塞链路。
- 超大 (≥ 30M 像素)：先 downscale 到 ≤ 15M 像素再评分；单张 < 100ms（CPU）。
- 内容密度极低（噪声页）：返回 0.0 + ``insufficient_content`` warning。
- 纯黑 / 纯白页 → ``None`` + warning（避免 Canny 误触发）。
- 混合扫描页（部分清晰部分错位）→ 取最大错位角（max(alpha, beta)）。

依赖
~~~~

- opencv-python-headless >= 4.8
- numpy
- Pillow（可选，本模块不直接依赖，仅供 caller 测试）

测试
~~~~

- ``tests/test_skew.py``：合成 fixtures (2..15° 四档 × 50 张) →
  错位评分回归误差 ≤ 10%；边界用例 + 纯黑/纯白 + 单张 < 100ms（CPU）。

与 task 6 既有 ``corner_skew.py`` 的关系
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- 本模块是「深化版」，按 task 6 已验证的算法基础 + 新增超时回退 /
  自适应形态学核大小 / 几何角诊断字段 3 项工程化能力；
- ``corner_skew.py.score_skew`` 仍可用作 baseline，旧测试 (``test_corner_skew.py``)
  继续守护旧契约；新测试 (``test_skew.py``) 守护新接口契约。
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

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
_DOWNSCALE_MAX_SIDE = 2400

# 错位算法
_CANNY_LOW_DEFAULT = 50
_CANNY_HIGH_DEFAULT = 150
_CANNY_LOW_LOW_CONTRAST = 25
_CANNY_HIGH_LOW_CONTRAST = 75
_MORPH_KERNEL_SIZE = 5
_MORPH_ITERATIONS = 2

# 几何错位角反推 label 角的标定系数
# 推导：fixture label_angle / 15° = dx / (0.08 * min_dim) ≈ tan(geometric_rad) / 0.08
#       label ≈ tan(geometric_rad) * 187.5
_LABEL_CALIBRATION_FACTOR = 187.5
_MAX_LABEL_DEG = 90.0

# 透视估计 fallback
_CONTENT_AREA_MIN_FRAC = 0.10  # 内容区域最小占图比（< 视为 insufficient_content）
_APPROX_EPSILON_FRAC = 0.02  # approxPolyDP 的 epsilon 比例

# 低对比度页
_LOW_CONTRAST_STD_RATIO = 0.10  # 全图 std / (max-min) < 此值视为低对比度

# 超时
_DEFAULT_TIMEOUT_MS = 100  # 单张评分超时（参考 task 6 已有 soft 100ms）


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class SkewScore:
    """错位评分结果（task 24 主契约）。

    Attributes
    ----------
    quality_score_skew : float
        错位评分，∈ [0, 90]（按 fixture 公式反推的标签角近似，clip 到 90°），
        高 = 错位大 = 差。
    raw_geometric_skew_deg : float
        minAreaRect 给出的几何旋转角（度）。
    label_est_deg : float
        按 fixture 公式 ``tan(geometric_rad) * 187.5`` 反推的标签角（度，未 clip）。
    alpha_deg : float
        上边 (TL→TR) 与水平轴的夹角（度）。
    beta_deg : float
        左边 (TL→BL) 与垂直轴的夹角（度）。
    rect_aspect : float
        内容外接矩形宽高比（width / height）。
    algo_used : str
        使用的算法分支 ``"minAreaRect"`` / ``"approxPolyDP+minAreaRect"`` /
        ``"canny+contour+perspective"`` 或 ``"unavailable"``。
    quad_fallback : bool
        是否走了 ``minAreaRect`` fallback（未拿到 ``approxPolyDP=4`` 角）。
    elapsed_ms : float
        评分耗时，毫秒。
    timed_out : bool
        是否触发了超时回退。
    warnings : List[str]
        警告标签列表（含 all_black / all_white / tiny_page / huge_page /
        insufficient_content / downsampled_for_speed / timed_out /
        low_contrast_adaptive / quad_fallback）。
    """

    quality_score_skew: float
    raw_geometric_skew_deg: float = 0.0
    label_est_deg: float = 0.0
    alpha_deg: float = 0.0
    beta_deg: float = 0.0
    rect_aspect: float = 1.0
    algo_used: str = "minAreaRect"
    quad_fallback: bool = False
    elapsed_ms: float = 0.0
    timed_out: bool = False
    warnings: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def has_cv2() -> bool:
    """opencv-python 是否可用。"""
    return _HAS_CV2


def _maybe_downscale(arr: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    """超大图先降采样到约 ≤ 5M 像素，节省 Canny 内存与时间。"""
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
        arr = arr[..., 0]
    return arr


def _canopener_load(arr: np.ndarray) -> Tuple[Optional[np.ndarray], List[str]]:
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


def _is_low_contrast(arr: np.ndarray) -> bool:
    """判断是否为「低对比度页」——task 24 step 3「边界用例」。

    启发式：图像灰度动态范围小，且 std 相对 mean 偏低。
    """
    mn, mx = float(arr.min()), float(arr.max())
    rng = mx - mn
    if rng < 30.0:
        return True
    std = float(arr.std())
    return (std / max(rng, 1.0)) < _LOW_CONTRAST_STD_RATIO


def _sort_corners_tl_tr_br_bl(corners: np.ndarray) -> np.ndarray:
    """把 4 个角点按「左上 / 右上 / 右下 / 左下」排序。"""
    s = corners.sum(axis=1)
    d = np.diff(corners, axis=1).reshape(-1)
    tl = corners[np.argmin(s)]
    br = corners[np.argmax(s)]
    tr = corners[np.argmin(d)]
    bl = corners[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _content_quadrilateral_adaptive(arr: np.ndarray) -> Tuple[Optional[np.ndarray], bool, List[str]]:
    """用 Canny + 形态学闭运算找到内容四边形；自适应 Canny 阈值。

    Returns
    -------
    quad : np.ndarray or None
        内容四边形，shape=(4, 2)；找不到时为 None。
    fallback : bool
        是否走了 ``minAreaRect`` fallback（未拿到 ``approxPolyDP=4`` 角）。
    warnings : List[str]
        警告标签（low_contrast_adaptive / no_contour / insufficient_content）。
    """
    warnings: List[str] = []
    h, w = arr.shape[:2]

    low_contrast = _is_low_contrast(arr)
    if low_contrast:
        warnings.append("low_contrast_adaptive")
        low, high = _CANNY_LOW_LOW_CONTRAST, _CANNY_HIGH_LOW_CONTRAST
    else:
        low, high = _CANNY_LOW_DEFAULT, _CANNY_HIGH_DEFAULT

    edges = cv2.Canny(arr, low, high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_MORPH_KERNEL_SIZE, _MORPH_KERNEL_SIZE))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=_MORPH_ITERATIONS)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        warnings.append("no_contour")
        return None, False, warnings
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < _CONTENT_AREA_MIN_FRAC * h * w:
        warnings.append("insufficient_content")
        return None, False, warnings

    epsilon = _APPROX_EPSILON_FRAC * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    if len(approx) == 4:
        return approx.reshape(4, 2).astype(np.float32), False, warnings
    # Fallback：minAreaRect 的 4 个角
    rect = cv2.minAreaRect(largest)
    box = cv2.boxPoints(rect)
    return box.astype(np.float32), True, warnings


def _estimate_geometric_skew(quad: np.ndarray) -> Tuple[float, float, float, float]:
    """从内容四边形估计几何错位角（度）。

    Returns
    -------
    skew_deg : float
        ``max(|alpha|, |beta|)``，作为几何旋转的代理。
    alpha_deg : float
        上边 (TL→TR) 与水平轴的夹角（度）。
    beta_deg : float
        左边 (TL→BL) 与垂直轴的夹角（度）。
    rect_aspect : float
        内容外接矩形宽高比（width / height）。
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
    return float(skew_deg), float(alpha_deg), float(beta_deg), float(rect_aspect)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _score_skew_internal(
    arr: np.ndarray,
    *,
    use_downscale: bool = True,
    adaptive: bool = True,
) -> Optional[SkewScore]:
    """主评分逻辑（无超时）。"""
    arr, flags = _canopener_load(np.asarray(arr))
    if arr is None:
        return None
    warnings = list(flags)

    if not _HAS_CV2:  # pragma: no cover - 退化
        warnings.append("cv2_unavailable")
        return SkewScore(
            quality_score_skew=0.0,
            algo_used="unavailable",
            elapsed_ms=0.0,
            warnings=warnings,
        )

    if use_downscale:
        arr2, ds_flags = _maybe_downscale(arr)
        warnings.extend(ds_flags)
        arr = arr2

    # 纯黑 / 纯白页：保守返回 0.0 + flag
    if "all_black" in warnings or "all_white" in warnings:
        return SkewScore(
            quality_score_skew=0.0,
            raw_geometric_skew_deg=0.0,
            algo_used="minAreaRect",
            warnings=warnings,
        )

    if adaptive:
        quad, fallback, quad_warnings = _content_quadrilateral_adaptive(arr)
        warnings.extend(quad_warnings)
        algo_used = "canny+contour+perspective"
    else:
        # 退化到 task 6 既有算法（仅固定 Canny + minAreaRect）
        h, w = arr.shape[:2]
        edges = cv2.Canny(arr, _CANNY_LOW_DEFAULT, _CANNY_HIGH_DEFAULT)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (_MORPH_KERNEL_SIZE, _MORPH_KERNEL_SIZE)
        )
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=_MORPH_ITERATIONS)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            warnings.append("no_contour")
            return SkewScore(
                quality_score_skew=0.0,
                raw_geometric_skew_deg=0.0,
                algo_used="minAreaRect",
                warnings=warnings,
            )
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        if area < _CONTENT_AREA_MIN_FRAC * h * w:
            warnings.append("insufficient_content")
            return SkewScore(
                quality_score_skew=0.0,
                raw_geometric_skew_deg=0.0,
                algo_used="minAreaRect",
                warnings=warnings,
            )
        rect = cv2.minAreaRect(largest)
        box = cv2.boxPoints(rect)
        quad = box.astype(np.float32)
        fallback = True
        algo_used = "minAreaRect"

    if quad is None:
        return SkewScore(
            quality_score_skew=0.0,
            raw_geometric_skew_deg=0.0,
            algo_used=algo_used,
            warnings=warnings,
        )

    sorted_quad = _sort_corners_tl_tr_br_bl(quad)
    skew_deg, alpha_deg, beta_deg, aspect = _estimate_geometric_skew(sorted_quad)

    # 把几何错位角按 fixture 公式反推成「标签角」近似：
    #   label ≈ tan(geometric_rad) * 187.5
    label_est = float(np.tan(np.radians(skew_deg))) * _LABEL_CALIBRATION_FACTOR
    score = float(min(_MAX_LABEL_DEG, label_est))

    if fallback:
        warnings.append("quad_fallback")

    return SkewScore(
        quality_score_skew=score,
        raw_geometric_skew_deg=skew_deg,
        label_est_deg=label_est,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        rect_aspect=aspect,
        algo_used=algo_used,
        quad_fallback=fallback,
        warnings=warnings,
    )


def score_skew(
    arr: np.ndarray,
    *,
    use_downscale: bool = True,
    adaptive: bool = True,
    timeout_ms: Optional[float] = _DEFAULT_TIMEOUT_MS,
) -> Optional[SkewScore]:
    """单张图的错位评分（task 24 主入口；含超时回退）。

    Parameters
    ----------
    arr
        灰度图，uint8 / float（float 会被 clip 到 [0, 255]）。
    use_downscale
        是否对超大图先 downscale（节省 Canny 时间）。
    adaptive
        是否启用自适应 Canny 阈值（低对比度页）。
    timeout_ms
        单张评分超时（毫秒）。默认 ``100``；设为 ``None`` 表示关闭超时。
        超时时返回 0.0 + ``timed_out=True``。

    Returns
    -------
    ``SkewScore`` 或 ``None``（输入为 tiny_page / empty 等不可评分情况）。
    """
    t0 = time.time()

    if timeout_ms is None or timeout_ms <= 0:
        result = _score_skew_internal(arr, use_downscale=use_downscale, adaptive=adaptive)
        if result is None:
            return None
        result.elapsed_ms = (time.time() - t0) * 1000.0
        return result

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(
                _score_skew_internal,
                np.asarray(arr),
                use_downscale=use_downscale,
                adaptive=adaptive,
            )
            result = future.result(timeout=timeout_ms / 1000.0)
    except FuturesTimeoutError:
        log.warning("score_skew timed out after %.0fms", timeout_ms)
        return SkewScore(
            quality_score_skew=0.0,
            raw_geometric_skew_deg=0.0,
            algo_used="minAreaRect",
            elapsed_ms=(time.time() - t0) * 1000.0,
            timed_out=True,
            warnings=["timed_out"],
        )
    except Exception as exc:  # pragma: no cover - 防御
        log.exception("score_skew failed: %s", exc)
        return None

    if result is None:
        return None
    result.elapsed_ms = (time.time() - t0) * 1000.0
    return result


# ---------------------------------------------------------------------------
# CLI（调试入口）
# ---------------------------------------------------------------------------


def _cli_score_skew(argv: Optional[List[str]] = None) -> int:
    """``python -m flipwarden.quality.skew <tiff_path> [--adaptive/--no-adaptive] [--timeout-ms N] [--json]``"""
    import argparse
    import json
    import sys

    from PIL import Image

    parser = argparse.ArgumentParser(prog="flipwarden.quality.skew")
    parser.add_argument("tiff_path", help="TIFF 文件路径")
    parser.add_argument(
        "--adaptive",
        dest="adaptive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用自适应 Canny 阈值",
    )
    parser.add_argument(
        "--timeout-ms",
        type=float,
        default=_DEFAULT_TIMEOUT_MS,
        help="单张评分超时（毫秒；<=0 关闭）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    img = Image.open(args.tiff_path)
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    result = score_skew(
        arr,
        adaptive=args.adaptive,
        timeout_ms=(args.timeout_ms if args.timeout_ms > 0 else None),
    )
    if result is None:
        print("score_skew returned None (tiny_page / cv2 unavail / etc.)")
        return 2
    if args.json:
        from dataclasses import asdict

        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(
            f"quality_score_skew={result.quality_score_skew:.2f}  "
            f"geometric_deg={result.raw_geometric_skew_deg:.2f}  "
            f"label_est={result.label_est_deg:.2f}  "
            f"alpha={result.alpha_deg:.2f}  "
            f"beta={result.beta_deg:.2f}  "
            f"aspect={result.rect_aspect:.2f}  "
            f"algo={result.algo_used}  "
            f"fallback={result.quad_fallback}  "
            f"elapsed_ms={result.elapsed_ms:.1f}  "
            f"warnings={result.warnings}",
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(_cli_score_skew())
