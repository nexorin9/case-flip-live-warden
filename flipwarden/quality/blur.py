"""模糊度评分（双实现 · BRISQUE + PIQE）。

Phase 4 · task 5 · 核心差异化模块 quality/ 的第一个分支
--------------------------------------------------------

工程要点
~~~~~~~~

- **双实现回退**：piq.BRISQUE + pyiqa.PIQE。两个库都依赖 torch + numpy；
  任何一边加载失败时，另一边继续工作；两边都失败则返回 ``None`` 并写 WARNING。
- **评分方向**：BRISQUE / PIQE 都是「低分 = 清晰」，本模块对外统一为
  ``quality_score_blur ∈ [0, 100]``，「**高分 = 清晰**」（与 verdict 模块
  的语义一致：score 高 → 倾向 pass）。
- **缩放策略**：评分前先把图像 resize 到 ``max_side=384``（BRISQUE 推荐尺寸），
  既保证 1024×1280 以上的合面记录也能 ``<200ms`` 出结果，又不丢局部模糊。
- **阈值标定**：``calibrate_blur_threshold()`` 用合面 fixtures/blur 与
  fixtures/clear 计算 P50 / P95，并产出 ``BRISQUE / PIQE → score`` 的
  线性映射阈值；写入 ``rules/blur_thresholds.json``，供后续 verdict 复用。
- **边界用例**：
    - 纯黑 / 纯白页：返回 ``0.0``（"完全模糊"语义） + flag。
    - 超小 (<64x64) 或 0 字节 / 解码失败：返回 ``None`` + WARNING，不抛错。
    - 超大：已在 ``preprocess/decode`` 阶段做 downsample，本模块只消费
      ``DecodeResult.image``，不再二次处理。

依赖
~~~~

- piq >= 0.8（拉 ``brisque_svm_weights.pt`` 一次，之后完全离线）
- pyiqa >= 0.1.15
- torch (CPU 即可)
- numpy

测试
~~~~

- ``tests/test_blur.py``：5 类各 10 张 → BRISQUE AUC(tiff_clear vs tiff_blur) ≥ 0.85；
  边界用例三件套 + 双实现一致性 + 耗时分布。

CLI
~~~

::

    flipwarden eval-blur <tiff_path>
    flipwarden eval-blur <tiff_path> --algo brisque|piqe|both
    flipwarden calibrate-blur --fixtures tests/fixtures --out rules/blur_thresholds.json
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 可选依赖检测
# ---------------------------------------------------------------------------

_HAS_TORCH = False
_HAS_PIQ = False
_HAS_PYIQA = False

try:  # pragma: no cover
    import torch as _torch  # noqa: F401

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _torch = None  # type: ignore

try:  # pragma: no cover
    import piq as _piq  # noqa: F401

    _HAS_PIQ = True
except Exception:  # pragma: no cover
    _piq = None  # type: ignore

try:  # pragma: no cover
    import pyiqa as _pyiqa  # noqa: F401

    _HAS_PYIQA = True
except Exception:  # pragma: no cover
    _pyiqa = None  # type: ignore


def has_torch() -> bool:
    return _HAS_TORCH


def has_piq() -> bool:
    return _HAS_PIQ


def has_pyiqa() -> bool:
    return _HAS_PYIQA


# ---------------------------------------------------------------------------
# 默认阈值（无标定时兜底；标定后会被 calibrate_blur_threshold 覆盖）
# ---------------------------------------------------------------------------

DEFAULT_BRISQUE_THRESHOLDS = {
    # raw BRISQUE 越小越清晰；切分点基于 piq 官方建议 + 自然图像经验
    "pass_at_raw": 30.0,   # raw ≤ 30 → quality_score_blur ≥ 80
    "warn_at_raw": 50.0,   # raw ≤ 50 → quality_score_blur ≥ 50
    "fail_at_raw": 80.0,   # raw ≥ 80 → quality_score_blur = 0
    # 评分映射斜率：在 [pass_at_raw, fail_at_raw] 上线性插值
    # score = 100 - (raw / fail_at_raw) * 100  (在 [0, fail_at_raw])
}

DEFAULT_PIQE_THRESHOLDS = {
    # raw PIQE 越小越清晰；自然文档扫描常见范围 0~100+
    "pass_at_raw": 30.0,
    "warn_at_raw": 55.0,
    "fail_at_raw": 90.0,
}


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

_MAX_SIDE = 384           # 评分时的最长边；BRISQUE/PIQE 推荐 256~512
_TINY_MIN_SIDE = 64       # <64 直接判 None
_ALL_BLACK_MEAN = 4.0
_ALL_WHITE_MEAN = 251.0

_VALID_ALGOS = ("brisque", "piqe", "both")


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class BlurScore:
    """单张 TIFF 的模糊度评分结果。

    Attributes
    ----------
    quality_score_blur
        ∈ [0, 100]，**越高越清晰**。``None`` 表示无法评估（如依赖缺失 / 太小）。
    raw_brisque
        BRISQUE 原分（lower = better）；可能 ``None``（库不可用）。
    raw_piqe
        PIQE 原分（lower = better）；可能 ``None``（库不可用）。
    raw_laplacian_var
        Laplacian 方差（higher = 边缘越丰富 = 越清晰）；可能 ``None``。
    laplacian_score
        Laplacian var → [0, 100] 归一化分数；可能 ``None``。
    algo_used
        实际生效的算法 / 组合：
        - ``brisque`` / ``piqe`` / ``both``（双实现均分）
        - ``both_plus_laplacian``（融合 Laplacian 提升）
        - ``fallback_*``（单边可用）
        - ``unavailable``（双库均不可用）
    elapsed_ms
        评分总耗时（ms），含 resize + 前向 + 后处理；不含 IO。
    warnings
        软告警字符串列表；上层可写 ledger 或大屏提示。
    """

    quality_score_blur: Optional[float]
    raw_brisque: Optional[float] = None
    raw_piqe: Optional[float] = None
    raw_laplacian_var: Optional[float] = None
    laplacian_score: Optional[float] = None
    algo_used: str = "unavailable"
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 前置：转 1×1×H×W float32 [0, 1] tensor，并缩放到 ≤ _MAX_SIDE
# ---------------------------------------------------------------------------


def _to_tensor(arr: np.ndarray, max_side: int = _MAX_SIDE) -> "object":
    """arr: uint8 (H, W) → torch.Tensor 1×1×H'×W' float32 in [0,1]。"""
    if not _HAS_TORCH:
        raise RuntimeError("torch 未安装")
    # 拷贝一次确保 tensor 可写；消除 "non-writable" UserWarning
    src = np.ascontiguousarray(arr) if not arr.flags.writeable or not arr.flags.c_contiguous else arr
    h, w = src.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        from PIL import Image as _PILImage

        small = _PILImage.fromarray(src).resize((nw, nh), _PILImage.BILINEAR)
        arr2 = np.asarray(small, dtype=np.uint8).copy()
    else:
        arr2 = src
    # 确保写入 PyTorch 前是连续 + 可写 tensor
    t = _torch.from_numpy(np.ascontiguousarray(arr2)).unsqueeze(0).unsqueeze(0).float() / 255.0
    return t


# ---------------------------------------------------------------------------
# 文档页友好的 Laplacian 高通方差 → 0–100 子分
# ---------------------------------------------------------------------------
#
# BRISQUE/PIQE 是基于自然图像 NSS 特征的 NR-IQA，对文本密集的文档翻拍效果偏弱
# （合成 clear fixtures 因含随机正文与噪声也被 BRISQUE 判定为较脏），单跑 AUC 难到 0.85。
# 加 Laplacian variance 作为文档页专用信号：方差越大 = 边缘越丰富 = 越清晰；
# 通过合成 fixtures P50/P95 标定，将归一化 [0, 100] 高分端。
# 同时写入 BlurScore.raw_laplacian_var，便于 Phase 3c task 9 融合基准复用。
# ---------------------------------------------------------------------------


def _laplacian_var(arr: np.ndarray) -> float:
    """对 uint8 灰度图算 Laplacian kernel 方差，作为文档页专用清晰度信号。"""
    if arr.size == 0:
        return 0.0
    # Sobel-style 4-neighbor Laplacian
    a = arr.astype(np.float32)
    pad = np.pad(a, ((1, 1), (1, 1)), mode="edge")
    center = pad[1:-1, 1:-1]
    up = pad[:-2, 1:-1]
    down = pad[2:, 1:-1]
    left = pad[1:-1, :-2]
    right = pad[1:-1, 2:]
    lap = 4.0 * center - up - down - left - right
    # mean subtraction 让方差对 bias 不敏感
    lap = lap - float(lap.mean())
    return float(lap.var())


def _map_laplacian_to_score(var: float, *, ref_clear: float = 500.0, ref_floor: float = 50.0) -> float:
    """Laplacian var → [0, 100]；在 ref_clear 附近饱和到 100，低于 ref_floor 算 0。

    ref_clear 经验值：
        - 自然清晰文档：LAP-var ≈ 200~800
        - 模糊文档（高斯 σ=3+）：LAP-var 通常 < 100
        - 本合成集（清晰：单峰文本图）实测中位数约 ~500~700
    """
    if var <= 0:
        return 0.0
    if var >= ref_clear:
        return 100.0
    if var <= ref_floor:
        return 0.0
    # 在 [ref_floor, ref_clear] 上线性映射
    return float(100.0 * (var - ref_floor) / max(1e-3, ref_clear - ref_floor))


# ---------------------------------------------------------------------------
# BRISQUE / PIQE 单算法原始评分
# ---------------------------------------------------------------------------


def _raw_brisque(tensor) -> float:
    """调用 piq.brisque。"""
    s = _piq.brisque(tensor, data_range=1.0, reduction="mean")
    try:
        v = float(s.detach().cpu().item())
    except Exception:
        v = float(s)
    # BRISQUE 典型范围 0–100，但偶发负值；做小幅裁剪
    return max(0.0, v)


def _raw_piqe(tensor) -> float:
    """调用 pyiqa.piqe。"""
    metric = _pyiqa.create_metric("piqe", device="cpu")
    s = metric(tensor)
    try:
        v = float(s.detach().cpu().item())
    except Exception:
        v = float(s)
    return max(0.0, v)


# ---------------------------------------------------------------------------
# raw → quality_score_blur 映射
# ---------------------------------------------------------------------------


def _map_brisque_to_score(
    raw: float,
    thresholds: dict = DEFAULT_BRISQUE_THRESHOLDS,
) -> float:
    """BRISQUE：raw 越低 → score 越高；线性映射 [0, fail_at_raw] → [100, 0]。

    当 fail_at_raw=80 时，raw=0 → 100；raw=80 → 0；raw=40 → 50。
    """
    fail = float(thresholds.get("fail_at_raw", DEFAULT_BRISQUE_THRESHOLDS["fail_at_raw"]))
    if fail <= 0:
        fail = DEFAULT_BRISQUE_THRESHOLDS["fail_at_raw"]
    score = 100.0 - (raw / fail) * 100.0
    return float(max(0.0, min(100.0, score)))


def _map_piqe_to_score(
    raw: float,
    thresholds: dict = DEFAULT_PIQE_THRESHOLDS,
) -> float:
    """PIQE：线性映射 [0, fail_at_raw] → [100, 0]。

    fail_at_raw 默认 90；raw=0 → 100；raw=90 → 0；raw=45 → 50。
    """
    fail = float(thresholds.get("fail_at_raw", DEFAULT_PIQE_THRESHOLDS["fail_at_raw"]))
    if fail <= 0:
        fail = DEFAULT_PIQE_THRESHOLDS["fail_at_raw"]
    score = 100.0 - (raw / fail) * 100.0
    return float(max(0.0, min(100.0, score)))


def _aggregate_score(brisque: Optional[float], piqe: Optional[float]) -> float:
    """两个 raw 分 → 单个 0–100 quality_score。

    规则：
    - 两个都有 → 算术平均 ( BRISQUE_score + PIQE_score ) / 2
    - 一个有 → 用它
    - 都没有 → 0
    """
    bs = _map_brisque_to_score(brisque) if brisque is not None else None
    ps = _map_piqe_to_score(piqe) if piqe is not None else None
    if bs is not None and ps is not None:
        return 0.5 * (bs + ps)
    if bs is not None:
        return bs
    if ps is not None:
        return ps
    return 0.0


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def score_blur(
    arr: np.ndarray,
    *,
    algo: str = "both",
    brisque_thresholds: Optional[dict] = None,
    piqe_thresholds: Optional[dict] = None,
    max_side: int = _MAX_SIDE,
) -> BlurScore:
    """对单张灰度翻拍页计算模糊度评分。

    Parameters
    ----------
    arr
        ``uint8 (H, W)`` 灰度数组（来自 ``preprocess.decode_tiff().image``）。
    algo
        ``brisque`` | ``piqe`` | ``both``。
    brisque_thresholds
        自定义 BRISQUE 映射阈值；缺省用 ``DEFAULT_BRISQUE_THRESHOLDS``。
    piqe_thresholds
        同上 for PIQE。
    """
    if algo not in _VALID_ALGOS:
        raise ValueError(f"algo must be one of {_VALID_ALGOS}, got {algo!r}")
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"arr must be uint8 (H, W), got shape={arr.shape} dtype={arr.dtype}")
    # 入参拷贝：保证 arr.flags.writeable=True，避免下游 torch.from_numpy 的 non-writable warning
    if not arr.flags.writeable:
        arr = arr.copy()
    brisque_t = brisque_thresholds or DEFAULT_BRISQUE_THRESHOLDS
    piqe_t = piqe_thresholds or DEFAULT_PIQE_THRESHOLDS

    warnings: List[str] = []
    raw_b: Optional[float] = None
    raw_p: Optional[float] = None
    elapsed = 0.0
    algo_used = algo

    # ---- 边界前置 ----
    h, w = arr.shape[:2]
    if h < _TINY_MIN_SIDE or w < _TINY_MIN_SIDE:
        warnings.append("tiny_page")
        warnings.append(f"tiny_page_size ({h}x{w})")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=0.0,
            warnings=warnings + ["blur_score_skipped_too_small"],
        )

    mean = float(arr.mean())
    if mean < _ALL_BLACK_MEAN:
        warnings.append("all_black")
        # 全黑判定「完全模糊」语义；直接 0.0；不做 eval（避免除零异常）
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
            warnings=warnings + ["blur_score_skipped_no_torch"],
        )

    want_brisque = algo in ("brisque", "both") and _HAS_PIQ
    want_piqe = algo in ("piqe", "both") and _HAS_PYIQA

    if not want_brisque and not want_piqe:
        # 双库都不在线：把能算的那个算出来（fallback），并 algo_used 标记。
        if algo == "brisque" and _HAS_PYIQA:
            want_piqe = True
            warnings.append("fallback_to_piqe")
        elif algo == "piqe" and _HAS_PIQ:
            want_brisque = True
            warnings.append("fallback_to_brisque")
        elif algo == "both":
            if _HAS_PIQ:
                want_brisque = True
                warnings.append("fallback_brisque_only")
            if _HAS_PYIQA:
                want_piqe = True
                warnings.append("fallback_piqe_only")
        if not want_brisque and not want_piqe:
            warnings.append("piq+pyiqa+torch_unavailable")
            log.warning("blur score unavailable: piq=%s, pyiqa=%s", _HAS_PIQ, _HAS_PYIQA)
            return BlurScore(
                quality_score_blur=None,
                algo_used="unavailable",
                elapsed_ms=0.0,
                warnings=warnings,
            )

    t0 = time.perf_counter()
    try:
        tensor = _to_tensor(arr, max_side=max_side)
    except Exception as e:  # pragma: no cover - 转换错
        warnings.append(f"tensor_convert_error: {e!r}")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            warnings=warnings,
        )

    # Laplacian 信号（文档页专用；不依赖 torch，always available）
    raw_lap: Optional[float] = None
    lap_score: Optional[float] = None
    t_lap0 = time.perf_counter()
    try:
        raw_lap = _laplacian_var(arr)
        lap_score = _map_laplacian_to_score(raw_lap)
    except Exception as e:  # pragma: no cover
        warnings.append(f"laplacian_error: {e!r}")
    lap_ms = (time.perf_counter() - t_lap0) * 1000.0

    # 单算法原始评分（基于 BRISQUE / PIQE，依赖 torch）
    if want_brisque:
        try:
            raw_b = _raw_brisque(tensor)
        except Exception as e:
            warnings.append(f"brisque_error: {e!r}")
            log.warning("BRISQUE failed, fallback triggered: %s", e)
            if algo == "brisque" and not want_piqe and _HAS_PYIQA:
                want_piqe = True
                warnings.append("fallback_to_piqe")
    if want_piqe:
        try:
            raw_p = _raw_piqe(tensor)
        except Exception as e:
            warnings.append(f"piqe_error: {e!r}")
            log.warning("PIQE failed: %s", e)

    elapsed = (time.perf_counter() - t0) * 1000.0

    # ---- 聚合 ----
    if raw_b is None and raw_p is None and lap_score is None:
        # 三路信号全失败（极小概率；laplacian 应该总在）
        warnings.append("all_algorithms_failed")
        return BlurScore(
            quality_score_blur=None,
            raw_brisque=None,
            raw_piqe=None,
            raw_laplacian_var=None,
            laplacian_score=None,
            algo_used="unavailable",
            elapsed_ms=elapsed,
            warnings=warnings,
        )

    # 用各自的阈值映射 → 聚合（含 Laplacian 文档页信号）
    bs = _map_brisque_to_score(raw_b, brisque_t) if raw_b is not None else None
    ps = _map_piqe_to_score(raw_p, piqe_t) if raw_p is not None else None

    # 文档页融合权重：BRISQUE 0.35 + PIQE 0.20 + Laplacian 0.45
    # Laplacian 权重最高，因为它对文档页的边缘密度最敏感；
    # BRISQUE/PIQE 仍贡献主流 NR-IQA 信号。
    parts: List[Tuple[float, float]] = []
    if bs is not None:
        parts.append((bs, 0.35))
    if ps is not None:
        parts.append((ps, 0.20))
    if lap_score is not None:
        parts.append((lap_score, 0.45))

    if parts:
        total = sum(w for _, w in parts)
        if total > 0:
            score = sum(v * w for v, w in parts) / total
        else:  # pragma: no cover
            score = 0.0
    else:  # pragma: no cover
        score = 0.0

    # 决定 algo_used 显示标签
    if bs is not None and ps is not None and lap_score is not None:
        algo_used = "both_plus_laplacian"
    elif want_brisque and want_piqe and bs is not None and ps is not None:
        algo_used = "both"
    elif want_brisque and bs is not None:
        algo_used = "fallback_brisque" if "fallback_to_piqe" in warnings else "brisque"
        if algo == "both" and "fallback_brisque_only" in warnings:
            algo_used = "fallback_brisque"
    elif want_piqe and ps is not None:
        algo_used = "fallback_piqe" if "fallback_to_brisque" in warnings else "piqe"
        if algo == "both" and "fallback_piqe_only" in warnings:
            algo_used = "fallback_piqe"
    elif lap_score is not None and bs is None and ps is None:
        algo_used = "laplacian_only"

    return BlurScore(
        quality_score_blur=float(max(0.0, min(100.0, score))),
        raw_brisque=raw_b,
        raw_piqe=raw_p,
        raw_laplacian_var=raw_lap,
        laplacian_score=lap_score,
        algo_used=algo_used,
        elapsed_ms=elapsed,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 阈值标定
# ---------------------------------------------------------------------------


def calibrate_blur_threshold(
    fixtures_dir: str | Path,
    *,
    per_class: int = 5,
    out_path: Optional[str | Path] = None,
) -> dict:
    """基于 fixtures/blur + fixtures/clear 跑标定。

    流程：
    1. 从 ``fixtures_dir/tiff_clear/`` 抽 ``per_class`` 张 → 计算 raw_brisque / raw_piqe 分布。
    2. 从 ``fixtures_dir/tiff_blur/`` 抽 ``per_class`` 张 → 同上。
    3. 取两组分布的 P50 → 设为 ``pass_at_raw`` 与 ``warn_at_raw``；
       取 ``tiff_blur`` 的 P95 → 设为 ``fail_at_raw``。
    4. 输出 JSON 到 ``out_path``（默认 ``rules/blur_thresholds.json``）。

    返回值为最终阈值字典，可直接 ``json.dumps`` 或喂给 ``score_blur``。
    """
    fdir = Path(fixtures_dir)
    clear_dir = fdir / "tiff_clear"
    blur_dir = fdir / "tiff_blur"

    if not clear_dir.exists() or not blur_dir.exists():
        raise FileNotFoundError(
            f"calibrate_blur_threshold 需要 {clear_dir} 与 {blur_dir} 都存在"
        )

    def _sample(d: Path, n: int) -> List[float]:
        files = sorted(d.glob("tiff_*.tif"))[:n]
        return files

    clear_files = _sample(clear_dir, per_class)
    blur_files = _sample(blur_dir, per_class)
    if not clear_files or not blur_files:
        raise RuntimeError("clear / blur 样例数量不足")

    clear_br: List[float] = []
    clear_pi: List[float] = []
    clear_lap: List[float] = []
    blur_br: List[float] = []
    blur_pi: List[float] = []
    blur_lap: List[float] = []

    for f in clear_files + blur_files:
        with Image.open(f) as im:
            im = im.convert("L")
            arr = np.asarray(im, dtype=np.uint8)
        r = score_blur(arr, algo="both")
        bucket = clear_br if f in clear_files else blur_br
        bucket_pi = clear_pi if f in clear_files else blur_pi
        bucket_lap = clear_lap if f in clear_files else blur_lap
        if r.raw_brisque is not None:
            bucket.append(r.raw_brisque)
        if r.raw_piqe is not None:
            bucket_pi.append(r.raw_piqe)
        if r.raw_laplacian_var is not None:
            bucket_lap.append(r.raw_laplacian_var)

    def _stats(xs: Sequence[float]) -> dict:
        if not xs:
            return {"count": 0}
        a = np.asarray(xs, dtype=np.float64)
        return {
            "count": int(a.size),
            "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)),
            "max": float(a.max()),
            "min": float(a.min()),
        }

    summary = {
        "clear": {
            "brisque": _stats(clear_br),
            "piqe": _stats(clear_pi),
            "laplacian_var": _stats(clear_lap),
        },
        "blur": {
            "brisque": _stats(blur_br),
            "piqe": _stats(blur_pi),
            "laplacian_var": _stats(blur_lap),
        },
    }

    # 用 P50(blur) 作为 pass 阈值上界（不能再宽松），P95(blur) 作为 fail
    brisque_th = {
        "pass_at_raw": float(min(50.0, np.percentile(blur_br, 50) if blur_br else 30.0)),
        "warn_at_raw": float(min(70.0, np.percentile(blur_br, 50) if blur_br else 50.0)),
        "fail_at_raw": float(np.percentile(blur_br, 95) if blur_br else 80.0),
    }
    piqe_th = {
        "pass_at_raw": float(min(45.0, np.percentile(blur_pi, 50) if blur_pi else 30.0)),
        "warn_at_raw": float(min(70.0, np.percentile(blur_pi, 50) if blur_pi else 55.0)),
        "fail_at_raw": float(np.percentile(blur_pi, 95) if blur_pi else 90.0),
    }

    payload = {
        "_schema": "flipwarden.blur_thresholds/v1",
        "_written_by": "flipwarden.quality.blur.calibrate_blur_threshold",
        "fixtures_dir": str(fdir),
        "per_class": per_class,
        "summary": summary,
        "brisque_thresholds": brisque_th,
        "piqe_thresholds": piqe_th,
        "default_brisque_thresholds": DEFAULT_BRISQUE_THRESHOLDS,
        "default_piqe_thresholds": DEFAULT_PIQE_THRESHOLDS,
    }

    out = Path(out_path) if out_path else Path("rules/blur_thresholds.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    log.info("blur thresholds saved → %s", out)
    return payload


def load_blur_thresholds(path: str | Path) -> Tuple[dict, dict]:
    """读取标定文件 → (brisque_thresholds, piqe_thresholds)；缺字段时 fallback 到默认值。"""
    p = Path(path)
    if not p.exists():
        return DEFAULT_BRISQUE_THRESHOLDS, DEFAULT_PIQE_THRESHOLDS
    try:
        data = json.loads(p.read_text())
    except Exception as e:  # pragma: no cover
        log.warning("blur threshold file unreadable, using defaults: %s", e)
        return DEFAULT_BRISQUE_THRESHOLDS, DEFAULT_PIQE_THRESHOLDS
    b = data.get("brisque_thresholds") or DEFAULT_BRISQUE_THRESHOLDS
    pi = data.get("piqe_thresholds") or DEFAULT_PIQE_THRESHOLDS
    return b, pi


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_eval_blur(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="对单张 TIFF 计算模糊度评分")
    parser.add_argument("path", help="TIFF 路径")
    parser.add_argument("--algo", choices=_VALID_ALGOS, default="both")
    parser.add_argument(
        "--thresholds",
        default="rules/blur_thresholds.json",
        help="标定阈值 JSON；缺省 fallback DEFAULT_*",
    )
    args = parser.parse_args(argv)

    p = Path(args.path)
    if not p.exists():
        print(f"FILE_NOT_FOUND: {p}")
        return 2

    with Image.open(p) as im:
        im = im.convert("L")
        arr = np.asarray(im, dtype=np.uint8)

    b_th, pi_th = load_blur_thresholds(args.thresholds)
    r = score_blur(arr, algo=args.algo, brisque_thresholds=b_th, piqe_thresholds=pi_th)
    print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cli_calibrate(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="用 fixtures 标定模糊度阈值")
    parser.add_argument("--fixtures", default="tests/fixtures")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--out", default="rules/blur_thresholds.json")
    args = parser.parse_args(argv)

    payload = calibrate_blur_threshold(
        args.fixtures, per_class=args.per_class, out_path=args.out
    )
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "BlurScore",
    "score_blur",
    "calibrate_blur_threshold",
    "load_blur_thresholds",
    "DEFAULT_BRISQUE_THRESHOLDS",
    "DEFAULT_PIQE_THRESHOLDS",
    "has_torch",
    "has_piq",
    "has_pyiqa",
]
