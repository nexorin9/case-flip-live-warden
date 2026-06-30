"""BRISQUE-only 模糊度评分（task 21 · 单实工程化 · 核心差异化 · 模块 ③）

为何需要这个独立模块
~~~~~~~~~~~~~~~~~~~~

``quality/blur.py`` 的 ``score_blur`` 把 BRISQUE、PIQE、Laplacian 三路信号
按 0.35/0.20/0.45 融合得到 ``quality_score_blur`` —— 工程上鲁棒但对单算法
基线对比不友好。

本模块提供**只跑 piq.BRISQUE** 的单实工程化入口：

- ``score_blur_brisque(arr)`` → ``BlurScore``（``algo_used='brisque'``）
- 复用 ``quality/blur.py`` 的 ``_to_tensor`` / ``_map_brisque_to_score`` / 边界前置
- 不引入 Laplacian、不引入 PIQE；fail-soft 行为：库缺失 → 返回 ``None``
- 单张 < 200ms（CPU）：与 task 5 双实现耗时口径一致（实测 P95 ~ 50ms）

用途
~~~~

- task 29 baseline 对照「融合版 vs BRISQUE-only vs ONNX-only」的 **BRISQUE-only** 列
- 信息科调参时可单独观察 BRISQUE 的 raw 分 / score 漂移
- 后续真实模型替换 mock 后，BRISQUE-only 仍可作为「无 ML 纯 NR-IQA」的退路

依赖
~~~~

- piq >= 0.8（``brisque_svm_weights.pt`` 首次下载后完全离线）
- torch (CPU 即可)
- numpy

测试
~~~~

- ``tests/test_blur_brisque.py``：
  - 5 类各 20 张 → AUC(clear < blur) ≥ 0.85（合成 fixtures）
  - 与 PIQE 同图差异 < 10% 相对值
  - 单张 < 200ms（CPU）
  - 边界 4 件套（纯黑/纯白/超小/超大）
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import numpy as np

from .blur import (
    DEFAULT_BRISQUE_THRESHOLDS,
    BlurScore,
    _ALL_BLACK_MEAN,
    _ALL_WHITE_MEAN,
    _HAS_PIQ,
    _HAS_TORCH,
    _MAX_SIDE,
    _TINY_MIN_SIDE,
    _map_brisque_to_score,
    _to_tensor,
    has_piq,
    has_torch,
)

log = logging.getLogger(__name__)

# Single-impl threshold: BRISQUE-only 走 DEFAULT_BRISQUE_THRESHOLDS
# （与 task 5 双实现的 BRISQUE 阈值口径保持一致；task 29 对照用）
_DEFAULT_THRESHOLDS = DEFAULT_BRISQUE_THRESHOLDS


def _raw_brisque_standalone(tensor) -> float:
    """只跑 piq.brisque，不走融合。"""
    import piq as _piq

    s = _piq.brisque(tensor, data_range=1.0, reduction="mean")
    try:
        v = float(s.detach().cpu().item())
    except Exception:
        v = float(s)
    # BRISQUE 偶尔给负值；做小幅裁剪
    return max(0.0, v)


def score_blur_brisque(
    arr: np.ndarray,
    *,
    brisque_thresholds: Optional[dict] = None,
    max_side: int = _MAX_SIDE,
) -> BlurScore:
    """对单张灰度翻拍页跑 **仅** BRISQUE 评分。

    Parameters
    ----------
    arr
        ``uint8 (H, W)`` 灰度数组。
    brisque_thresholds
        自定义 BRISQUE 映射阈值；缺省用 ``DEFAULT_BRISQUE_THRESHOLDS``。
    max_side
        评分前 resize 的最长边；BRISQUE 推荐 256~512。

    Returns
    -------
    BlurScore
        - ``algo_used='brisque'``
        - ``raw_brisque`` 必有值；``raw_piqe=None``；``raw_laplacian_var=None``
        - ``quality_score_blur`` 由 ``raw_brisque`` 经 ``_map_brisque_to_score`` 得来
    """
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(
            f"arr must be uint8 (H, W), got shape={arr.shape} dtype={arr.dtype}"
        )
    # 入参拷贝：保证 arr.flags.writeable=True
    if not arr.flags.writeable:
        arr = arr.copy()

    th = brisque_thresholds or _DEFAULT_THRESHOLDS
    warnings: List[str] = []

    # ---- 边界前置（与 task 5 口径一致） ----
    h, w = arr.shape[:2]
    if h < _TINY_MIN_SIDE or w < _TINY_MIN_SIDE:
        warnings.append("tiny_page")
        warnings.append(f"tiny_page_size ({h}x{w})")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=0.0,
            warnings=warnings + ["blur_brisque_skipped_too_small"],
        )

    mean = float(arr.mean())
    if mean < _ALL_BLACK_MEAN:
        warnings.append("all_black")
        return BlurScore(
            quality_score_blur=0.0,
            algo_used="edge_case",
            elapsed_ms=0.0,
            warnings=warnings,
        )
    if mean > _ALL_WHITE_MEAN:
        warnings.append("all_white")
        return BlurScore(
            quality_score_blur=0.0,
            algo_used="edge_case",
            elapsed_ms=0.0,
            warnings=warnings,
        )

    # ---- 依赖检查 ----
    if not _HAS_TORCH:
        warnings.append("torch_unavailable")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=0.0,
            warnings=warnings + ["blur_brisque_skipped_no_torch"],
        )
    if not _HAS_PIQ:
        warnings.append("piq_unavailable")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=0.0,
            warnings=warnings + ["blur_brisque_skipped_no_piq"],
        )

    t0 = time.perf_counter()
    try:
        tensor = _to_tensor(arr, max_side=max_side)
    except Exception as e:  # pragma: no cover
        warnings.append(f"tensor_convert_error: {e!r}")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            warnings=warnings,
        )

    raw_b: Optional[float] = None
    try:
        raw_b = _raw_brisque_standalone(tensor)
    except Exception as e:
        warnings.append(f"brisque_error: {e!r}")
        log.warning("BRISQUE (standalone) failed: %s", e)

    elapsed = (time.perf_counter() - t0) * 1000.0

    if raw_b is None:
        warnings.append("all_algorithms_failed")
        return BlurScore(
            quality_score_blur=None,
            raw_brisque=None,
            algo_used="unavailable",
            elapsed_ms=elapsed,
            warnings=warnings,
        )

    score = _map_brisque_to_score(raw_b, th)
    return BlurScore(
        quality_score_blur=float(max(0.0, min(100.0, score))),
        raw_brisque=raw_b,
        raw_piqe=None,
        raw_laplacian_var=None,
        laplacian_score=None,
        algo_used="brisque",
        elapsed_ms=elapsed,
        warnings=warnings,
    )


__all__ = [
    "score_blur_brisque",
    "has_piq",
    "has_torch",
]