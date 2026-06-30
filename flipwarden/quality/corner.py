"""缺角 (corner) 检测 · 核心差异化模块 quality/ 第二分支的独立化版本。

Phase 4 · task 23（深化 task 6）
---------------------------------

本模块把原 ``corner_skew.py`` 中的 ``score_corner`` 抽出到独立文件，
专为「缺角」单一路信号做工程化深耕：

- **算法 (Canny + 投影法)**：
    1. Canny 边缘 → 二值图。
    2. 行 / 列「内容密度」——每行/列中边缘像素的占比。
    3. **自适应阈值**：先估计图像的对比度/边缘响应强度，根据中位数行密度
       动态调整 threshold（低对比页用更低阈值，纯文本页用「文本行密度」）。
    4. 四个方向分别扫描「首条内容行/列」之前即为空缺。
    5. 单角缺失 = ``max(h_loss, w_loss)``；整体 ``quality_score_corner ∈ [0, 100]``
       = 单角最大缺失 × 100（**高 = 缺失多 = 差**）。

- **为什么单独抽出来？**
    本信号与错位、模糊度、ONNX 分类独立，且在「数据不出科」（NEWS_SEED）
    的设计下完全本地推理，可单独压测、单独替换为信息科训练的内置模型
    而不动其他模块。

边界用例
~~~~~~~~

- 纯黑 / 纯白页：Canny 几乎无边缘 → 返回 0.0 + ``all_black`` / ``all_white`` flag。
- 超小 (< 64×64)：返回 ``None`` + ``tiny_page`` warning，不阻塞链路。
- 超大 (≥ 30M 像素)：先 downscale 到 ≤ 15M 像素再评分；单张 < 100ms（CPU）。
- 内容密度极低（噪声页）：返回 0.0 + ``insufficient_content`` warning。
- 纯文本页：通过「文本行密度」自动找到文本块边界，避免被页眉/页脚主导。
- 低对比度页：自适应阈值按图内对比度降低 Canny high 阈值。

依赖
~~~~

- opencv-python-headless >= 4.8
- numpy
- Pillow（可选，本模块不直接依赖，仅供 caller 测试）

测试
~~~~

- ``tests/test_corner.py``：合成 fixtures (5..20% 四档 × 50 张) →
  缺角评分回归误差 ≤ 10pp；边界用例 + 纯文本页/低对比度页 + 单张 < 100ms（CPU）。

与 task 6 既有 ``corner_skew.py`` 的关系
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- 本模块是「深化版」，按 task 6 已验证的算法基础 + 新增自适应阈值/纯文本行
  检测/超时回退三个工程化能力；
- ``corner_skew.py.score_corner`` 仍可用作 baseline，旧测试 (``test_corner_skew.py``)
  继续守护旧契约；新测试 (``test_corner.py``) 守护新接口契约。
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

# 缺角算法
_CANNY_LOW_DEFAULT = 50
_CANNY_HIGH_DEFAULT = 150
_CANNY_LOW_LOW_CONTRAST = 25
_CANNY_HIGH_LOW_CONTRAST = 75

# 阈值参考
_REF_RATIO_THRESHOLD = 0.5  # threshold = max(MIN_THRESHOLD, ref * RATIO)
_MIN_DENSITY_THRESHOLD = 0.005  # 防止零边缘页被误判
_LOW_CONTRAST_STD_RATIO = 0.10  # 全图 std / (max-min) < 此值视为低对比度

# 纯文本页检测
_TEXT_ROW_MIN_COVERAGE = 0.40  # 一行中「像素 != 255」占比超过此值即算「有文本」
_TEXT_COL_MIN_DENSITY = 0.05  # 列密度 > 此值视为「文本在该列有内容」
_TEXT_BLOCK_GAP_TOLERANCE = 6  # 文本行之间允许的空白行数

# 超时
_DEFAULT_TIMEOUT_MS = 100  # 单张评分超时（参考 task 6 已有 soft 100ms）

# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class CornerScore:
    """缺角评分结果。

    Attributes
    ----------
    quality_score_corner : float
        缺角评分，∈ [0, 100]，高 = 缺失多 = 差。
    corner_loss_tl / tr / bl / br : float
        四角各自最大单边缺失比例，∈ [0, 1]。
    max_corner_loss : float
        四角中最大的单边缺失比例，∈ [0, 1]。
    algo_used : str
        使用的算法分支 ``"canny+projection"`` 或 ``"canny+projection+adaptive"``
        或 ``"unavailable"``。
    adaptive : bool
        是否启用了自适应阈值（低对比度页/纯文本页）。
    elapsed_ms : float
        评分耗时，毫秒。
    timed_out : bool
        是否触发了超时回退。
    warnings : List[str]
        警告标签列表（含 all_black / all_white / tiny_page / huge_page /
        insufficient_content / downsampled_for_speed / timed_out /
        low_contrast_adaptive / text_rows_detected）。
    """

    quality_score_corner: float
    corner_loss_tl: float = 0.0
    corner_loss_tr: float = 0.0
    corner_loss_bl: float = 0.0
    corner_loss_br: float = 0.0
    max_corner_loss: float = 0.0
    algo_used: str = "canny+projection"
    adaptive: bool = False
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
    """判断是否为「低对比度页」——用于 task 23 step 3「低对比度页增加自适应阈值」。

    启发式：图像灰度动态范围小，且 std 相对 mean 偏低。
    """
    mn, mx = float(arr.min()), float(arr.max())
    rng = mx - mn
    if rng < 30.0:
        return True
    std = float(arr.std())
    return (std / max(rng, 1.0)) < _LOW_CONTRAST_STD_RATIO


def _is_pure_text_page(arr: np.ndarray) -> bool:
    """粗略判断是否为「纯文本页」——背景以纯白为主，前景为离散的文字行。

    算法：统计「非白像素 (gray < 240) 的行覆盖率」分布；若 60% 以上行
    在 [3%, 25%] 区间内，且非白像素总数占总像素 < 8%，则为纯文本页。
    """
    non_white = (arr < 240)
    row_nonwhite_ratio = non_white.sum(axis=1) / float(arr.shape[1])
    text_row_count = int(((row_nonwhite_ratio >= 0.03) & (row_nonwhite_ratio <= 0.25)).sum())
    total_nonwhite_ratio = float(non_white.mean())
    return text_row_count >= int(arr.shape[0] * 0.6) and total_nonwhite_ratio < 0.08


def _scan_from_corner(density: np.ndarray, threshold: float) -> int:
    """从数组起点向内扫描，返回第一个 density >= threshold 的下标。

    若全程未达到 threshold，则返回 ``len(density)``（表示该方向上未发现内容边界）。
    """
    for i in range(len(density)):
        if density[i] >= threshold:
            return i
    return len(density)


# ---------------------------------------------------------------------------
# 自适应阈值版核心算法
# ---------------------------------------------------------------------------


def _adaptive_canny(arr: np.ndarray) -> Tuple[np.ndarray, bool, List[str]]:
    """根据图像特性自适应选取 Canny 阈值。

    Returns
    -------
    edges : np.ndarray
        Canny 边缘二值图。
    adaptive : bool
        是否走自适应分支。
    warnings : List[str]
        警告标签（low_contrast_adaptive / text_rows_detected）。
    """
    flags: List[str] = []
    low_contrast = _is_low_contrast(arr)
    is_text = _is_pure_text_page(arr)
    if low_contrast:
        flags.append("low_contrast_adaptive")
    if is_text:
        flags.append("text_rows_detected")

    if low_contrast:
        low, high = _CANNY_LOW_LOW_CONTRAST, _CANNY_HIGH_LOW_CONTRAST
    else:
        low, high = _CANNY_LOW_DEFAULT, _CANNY_HIGH_DEFAULT

    edges = cv2.Canny(arr, low, high)
    return edges, (low_contrast or is_text), flags


def _text_row_density(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """为纯文本页生成「文本行密度」列向量（行方向 + 列方向）。

    文本行密度 = 行中非白 (gray<240) 像素占比。
    列方向密度 = 列中非白像素占比。
    """
    non_white = (arr < 240).astype(np.float32)
    row_density = non_white.mean(axis=1)  # (H,)
    col_density = non_white.mean(axis=0)  # (W,)
    return row_density, col_density


def _estimate_corner_loss_adaptive(arr: np.ndarray) -> Tuple[dict, List[str]]:
    """自适应版本的缺角检测。

    - 低对比度页：用低阈值 Canny；
    - 纯文本页：叠加「文本行密度」信号，对 footer / header 主导更鲁棒；
    - 其他：与 task 6 既有逻辑一致。
    """
    warnings: List[str] = []
    h, w = arr.shape[:2]
    edges, adaptive, adapt_warnings = _adaptive_canny(arr)
    warnings.extend(adapt_warnings)

    # 基础行/列密度（来自 Canny 边缘）
    base_row_density = edges.sum(axis=1).astype(np.float32) / float(max(1, w) * 255.0)
    base_col_density = edges.sum(axis=0).astype(np.float32) / float(max(1, h) * 255.0)

    # 纯文本页叠加「文本行密度」信号
    if "text_rows_detected" in warnings:
        text_row_density, text_col_density = _text_row_density(arr)
        # 行/列密度的 OR 融合（任一信号触发 → 视为有内容）
        row_density = np.maximum(base_row_density, text_row_density)
        col_density = np.maximum(base_col_density, text_col_density)
    else:
        row_density = base_row_density
        col_density = base_col_density

    ref = float(np.median(row_density)) if row_density.size else 0.0
    threshold = max(_MIN_DENSITY_THRESHOLD, ref * _REF_RATIO_THRESHOLD)

    lost_top = _scan_from_corner(row_density, threshold)
    lost_bottom = _scan_from_corner(row_density[::-1], threshold)
    lost_left = _scan_from_corner(col_density, threshold)
    lost_right = _scan_from_corner(col_density[::-1], threshold)

    losses = {
        "tl": (lost_top / float(h), lost_left / float(w)),
        "tr": (lost_top / float(h), lost_right / float(w)),
        "bl": (lost_bottom / float(h), lost_left / float(w)),
        "br": (lost_bottom / float(h), lost_right / float(w)),
    }
    return losses, warnings


def _max_corner_loss_frac(corner_losses: dict) -> Tuple[float, dict]:
    """四个角中取「最大单边缺失比例」(∈ [0, 1])。

    每个角的「缺失」= ``max(h_loss, w_loss)``，即从该角向内推进时，最远
    一条边先碰到内容。直观看：如果一个角被斜切 20%，那么无论是 h 方向
    还是 w 方向，都大约 20% 是空白——取 max 后更贴近人眼感知。
    """
    per_corner_max: dict = {}
    max_loss = 0.0
    for name, (lh, lw) in corner_losses.items():
        m = max(float(lh), float(lw))
        per_corner_max[name] = m
        if m > max_loss:
            max_loss = m
    return max_loss, per_corner_max


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _score_corner_internal(
    arr: np.ndarray,
    *,
    use_downscale: bool = True,
    adaptive: bool = True,
) -> Optional[CornerScore]:
    """主评分逻辑（无超时）。"""
    arr, flags = _canopener_load(np.asarray(arr))
    if arr is None:
        return None
    warnings = list(flags)

    if not _HAS_CV2:  # pragma: no cover - 退化
        warnings.append("cv2_unavailable")
        return CornerScore(
            quality_score_corner=0.0,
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
        return CornerScore(
            quality_score_corner=0.0,
            algo_used="canny+projection",
            adaptive=False,
            warnings=warnings,
        )

    if adaptive:
        losses, adapt_warnings = _estimate_corner_loss_adaptive(arr)
        warnings.extend(adapt_warnings)
        is_adaptive = bool(adapt_warnings)
        algo_used = "canny+projection+adaptive" if is_adaptive else "canny+projection"
    else:
        # 退化到 task 6 既有算法（仅 Canny + 投影）
        edges = cv2.Canny(arr, _CANNY_LOW_DEFAULT, _CANNY_HIGH_DEFAULT)
        row_density = edges.sum(axis=1).astype(np.float32) / float(max(1, arr.shape[1]) * 255.0)
        col_density = edges.sum(axis=0).astype(np.float32) / float(max(1, arr.shape[0]) * 255.0)
        ref = float(np.median(row_density)) if row_density.size else 0.0
        threshold = max(_MIN_DENSITY_THRESHOLD, ref * _REF_RATIO_THRESHOLD)
        lost_top = _scan_from_corner(row_density, threshold)
        lost_bottom = _scan_from_corner(row_density[::-1], threshold)
        lost_left = _scan_from_corner(col_density, threshold)
        lost_right = _scan_from_corner(col_density[::-1], threshold)
        h, w = arr.shape[:2]
        losses = {
            "tl": (lost_top / float(h), lost_left / float(w)),
            "tr": (lost_top / float(h), lost_right / float(w)),
            "bl": (lost_bottom / float(h), lost_left / float(w)),
            "br": (lost_bottom / float(h), lost_right / float(w)),
        }
        is_adaptive = False
        algo_used = "canny+projection"

    # 内容密度极低（噪声页）
    edges_preview = cv2.Canny(arr, _CANNY_LOW_DEFAULT, _CANNY_HIGH_DEFAULT)
    if float(edges_preview.mean()) < 0.5 and "text_rows_detected" not in warnings:
        warnings.append("insufficient_content")
        return CornerScore(
            quality_score_corner=0.0,
            algo_used=algo_used,
            adaptive=is_adaptive,
            warnings=warnings,
        )

    max_loss_frac, per_corner_max = _max_corner_loss_frac(losses)
    score_pct = float(min(1.0, max_loss_frac)) * 100.0

    return CornerScore(
        quality_score_corner=score_pct,
        corner_loss_tl=float(per_corner_max.get("tl", 0.0)),
        corner_loss_tr=float(per_corner_max.get("tr", 0.0)),
        corner_loss_bl=float(per_corner_max.get("bl", 0.0)),
        corner_loss_br=float(per_corner_max.get("br", 0.0)),
        max_corner_loss=float(max_loss_frac),
        algo_used=algo_used,
        adaptive=is_adaptive,
        warnings=warnings,
    )


def score_corner(
    arr: np.ndarray,
    *,
    use_downscale: bool = True,
    adaptive: bool = True,
    timeout_ms: Optional[float] = _DEFAULT_TIMEOUT_MS,
) -> Optional[CornerScore]:
    """单张图的缺角评分（task 23 主入口；含超时回退）。

    Parameters
    ----------
    arr
        灰度图，uint8 / float（float 会被 clip 到 [0, 255]）。
    use_downscale
        是否对超大图先 downscale（节省 Canny 时间）。
    adaptive
        是否启用自适应阈值（低对比度页/纯文本页）。
    timeout_ms
        单张评分超时（毫秒）。默认 ``100``；设为 ``None`` 表示关闭超时。
        超时时返回 ``None`` + ``timed_out=True``。

    Returns
    -------
    ``CornerScore`` 或 ``None``（超时或不可评分）。
    """
    t0 = time.time()

    if timeout_ms is None or timeout_ms <= 0:
        result = _score_corner_internal(arr, use_downscale=use_downscale, adaptive=adaptive)
        if result is None:
            return None
        result.elapsed_ms = (time.time() - t0) * 1000.0
        return result

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            future = ex.submit(
                _score_corner_internal,
                np.asarray(arr),
                use_downscale=use_downscale,
                adaptive=adaptive,
            )
            result = future.result(timeout=timeout_ms / 1000.0)
    except FuturesTimeoutError:
        log.warning("score_corner timed out after %.0fms", timeout_ms)
        return CornerScore(
            quality_score_corner=0.0,
            algo_used="canny+projection",
            elapsed_ms=(time.time() - t0) * 1000.0,
            timed_out=True,
            warnings=["timed_out"],
        )
    except Exception as exc:  # pragma: no cover - 防御
        log.exception("score_corner failed: %s", exc)
        return None

    if result is None:
        return None
    result.elapsed_ms = (time.time() - t0) * 1000.0
    return result


# ---------------------------------------------------------------------------
# CLI（调试入口）
# ---------------------------------------------------------------------------


def _cli_score_corner(argv: Optional[List[str]] = None) -> int:
    """``python -m flipwarden.quality.corner <tiff_path> [--adaptive/--no-adaptive] [--timeout-ms N] [--json]``"""
    import argparse
    import json
    import sys

    from PIL import Image

    parser = argparse.ArgumentParser(prog="flipwarden.quality.corner")
    parser.add_argument("tiff_path", help="TIFF 文件路径")
    parser.add_argument(
        "--adaptive",
        dest="adaptive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否启用自适应阈值",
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
    result = score_corner(
        arr,
        adaptive=args.adaptive,
        timeout_ms=(args.timeout_ms if args.timeout_ms > 0 else None),
    )
    if result is None:
        print("score_corner returned None (tiny_page / cv2 unavail / etc.)")
        return 2
    if args.json:
        from dataclasses import asdict

        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(
            f"quality_score_corner={result.quality_score_corner:.2f}  "
            f"max_loss={result.max_corner_loss:.4f}  "
            f"algo={result.algo_used}  "
            f"adaptive={result.adaptive}  "
            f"elapsed_ms={result.elapsed_ms:.1f}  "
            f"warnings={result.warnings}",
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(_cli_score_corner())
