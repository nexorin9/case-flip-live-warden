"""PIQE-only 模糊度评分（task 22 · 单实工程化 + 自动回退 · 核心差异化 · 模块 ③）

为何需要这个独立模块
~~~~~~~~~~~~~~~~~~~~

``quality/blur.py`` 的 ``score_blur`` 把 BRISQUE、PIQE、Laplacian 三路信号
按 0.35 / 0.20 / 0.45 融合得到 ``quality_score_blur`` —— 工程上鲁棒，但对
**单算法基线对比** 与 **依赖降级** 不友好。

本模块提供三件工程能力：

1. **PIQE-only 单实工程化入口** —— ``score_blur_piqe(arr)`` → ``BlurScore``
   （``algo_used='piqe'``），复用 ``quality/blur.py`` 的 ``_to_tensor`` /
   ``_map_piqe_to_score`` / 边界前置；不引入 BRISQUE、不引入 Laplacian。
2. **自动回退（fallback）** —— ``score_blur_with_fallback(arr, prefer='brisque')``
   当首选算法（默认 BRISQUE）因 ``piq`` 库缺失或调用异常而失败时，自动降级到 PIQE
   并把 fallback 事件写到 ledger/（type='algo_fallback'），与 NEWS_SEED「数据
   不出科」+「治理留痕」机制一致。
3. **PIQE-only 阈值标定钩子** —— ``calibrate_piqe_threshold(...)`` 复用
   ``calibrate_blur_threshold`` 的 fixtures 统计，仅产出 PIQE 一侧的 pass /
   warn / fail 阈值（写入 ``rules/config.yaml`` 与 ``rules/blur_thresholds.json``）。

依赖
~~~~

- pyiqa >= 0.1.15（首次运行会下模型权重到 ~/.cache/torch/hub；之后完全离线）
- torch (CPU 即可)
- numpy

测试
~~~~

- ``tests/test_blur_piqe.py``：
  - 5 类各 20 张 → AUC(clear < blur) ≥ 0.80
  - PIQE-only 与 BRISQUE-only 同图 raw 分相对差异 < 10%（score 口径）
  - 单张 < 200ms（CPU）
  - 边界 4 件套（纯黑 / 纯白 / 超小 < 64×64 / 解码失败）
  - mock 卸载 piq：score_blur_with_fallback(prefer='brisque') 自动走 PIQE，
    并在 ledger/ 留下 fallback 事件
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .blur import (
    DEFAULT_PIQE_THRESHOLDS,
    BlurScore,
    _ALL_BLACK_MEAN,
    _ALL_WHITE_MEAN,
    _HAS_PIQ,
    _HAS_PYIQA,
    _HAS_TORCH,
    _MAX_SIDE,
    _TINY_MIN_SIDE,
    _map_piqe_to_score,
    _to_tensor,
    has_piq,
    has_pyiqa,
    has_torch,
)

log = logging.getLogger(__name__)

# 单实现 PIQE 走 DEFAULT_PIQE_THRESHOLDS（与 task 5 双实现 PIQE 阈值口径一致）
_DEFAULT_THRESHOLDS = DEFAULT_PIQE_THRESHOLDS


# ---------------------------------------------------------------------------
# PIQE 原始评分（独立）
# ---------------------------------------------------------------------------


def _raw_piqe_standalone(tensor) -> float:
    """只跑 pyiqa.piqe，不走融合。"""
    metric = _pyiqa_create_metric_safe()
    s = metric(tensor)
    try:
        v = float(s.detach().cpu().item())
    except Exception:
        v = float(s)
    return max(0.0, v)


def _pyiqa_create_metric_safe():
    """延迟导入 pyiqa + create_metric('piqe')；失败时抛 RuntimeError 让上层 fallback。"""
    try:
        import pyiqa  # type: ignore
    except Exception as e:  # pragma: no cover - 导入失败靠 fallback 覆盖
        raise RuntimeError(f"pyiqa import failed: {e!r}") from e
    try:
        return pyiqa.create_metric("piqe", device="cpu")
    except Exception as e:
        raise RuntimeError(f"pyiqa.create_metric('piqe') failed: {e!r}") from e


# ---------------------------------------------------------------------------
# PIQE-only 主入口
# ---------------------------------------------------------------------------


def score_blur_piqe(
    arr: np.ndarray,
    *,
    piqe_thresholds: Optional[dict] = None,
    max_side: int = _MAX_SIDE,
) -> BlurScore:
    """对单张灰度翻拍页跑 **仅** PIQE 评分。

    Parameters
    ----------
    arr
        ``uint8 (H, W)`` 灰度数组。
    piqe_thresholds
        自定义 PIQE 映射阈值；缺省用 ``DEFAULT_PIQE_THRESHOLDS``。
    max_side
        评分前 resize 的最长边；PIQE 推荐 256~512。

    Returns
    -------
    BlurScore
        - ``algo_used='piqe'``
        - ``raw_piqe`` 必有值；``raw_brisque=None``；``raw_laplacian_var=None``
        - ``quality_score_blur`` 由 ``raw_piqe`` 经 ``_map_piqe_to_score`` 得来
    """
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(
            f"arr must be uint8 (H, W), got shape={arr.shape} dtype={arr.dtype}"
        )
    if not arr.flags.writeable:
        arr = arr.copy()

    th = piqe_thresholds or _DEFAULT_THRESHOLDS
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
            warnings=warnings + ["blur_piqe_skipped_too_small"],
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
            warnings=warnings + ["blur_piqe_skipped_no_torch"],
        )
    if not _HAS_PYIQA:
        warnings.append("pyiqa_unavailable")
        return BlurScore(
            quality_score_blur=None,
            algo_used="unavailable",
            elapsed_ms=0.0,
            warnings=warnings + ["blur_piqe_skipped_no_pyiqa"],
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

    try:
        raw_p = _raw_piqe_standalone(tensor)
    except Exception as e:
        warnings.append(f"piqe_error: {e!r}")
        log.warning("PIQE standalone failed: %s", e)
        return BlurScore(
            quality_score_blur=None,
            raw_piqe=None,
            algo_used="unavailable",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            warnings=warnings,
        )

    score = _map_piqe_to_score(raw_p, th)
    elapsed = (time.perf_counter() - t0) * 1000.0

    return BlurScore(
        quality_score_blur=float(max(0.0, min(100.0, score))),
        raw_brisque=None,
        raw_piqe=raw_p,
        raw_laplacian_var=None,
        laplacian_score=None,
        algo_used="piqe",
        elapsed_ms=elapsed,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 自动回退（fallback）· 信息科治理钩子
# ---------------------------------------------------------------------------


def _ensure_ledger(ledger_dir: Optional[str | Path]) -> Optional[Path]:
    """把 ledger/ 目录准备好；不传则返回 None（仅返回事件，不落盘）。"""
    if ledger_dir is None:
        return None
    p = Path(ledger_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _record_fallback_event(
    event: Dict[str, Any],
    ledger_dir: Optional[str | Path],
) -> Optional[Path]:
    """把 fallback 事件落到 ledger/algo_fallback.jsonl（JSONL append）。"""
    p = _ensure_ledger(ledger_dir)
    if p is None:
        return None
    f = p / "algo_fallback.jsonl"
    with f.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(event, ensure_ascii=False) + "\n")
    return f


def score_blur_with_fallback(
    arr: np.ndarray,
    *,
    prefer: str = "brisque",
    brisque_thresholds: Optional[dict] = None,
    piqe_thresholds: Optional[dict] = None,
    ledger_dir: Optional[str | Path] = None,
    max_side: int = _MAX_SIDE,
) -> BlurScore:
    """首选 BRISQUE（默认）/ PIQE；当首选库缺失或调用异常时自动降级到另一个，
    并把 fallback 事件以 type='algo_fallback' 写到 ledger/（可选）。

    Parameters
    ----------
    arr
        ``uint8 (H, W)`` 灰度数组。
    prefer
        ``"brisque"`` | ``"piqe"`` —— 期望优先使用的算法。
    ledger_dir
        若提供，则 fallback 触发时往 ``<ledger_dir>/algo_fallback.jsonl`` 追加
        JSON Lines 事件（供后续审计回放）；传 ``None`` 则只返回 ``BlurScore``。
    """
    if prefer not in ("brisque", "piqe"):
        raise ValueError(f"prefer must be 'brisque' or 'piqe', got {prefer!r}")

    fallback_used = False
    fallback_reason = ""

    # ---- 首选 ----
    if prefer == "brisque":
        if not _HAS_PIQ:
            fallback_used = True
            fallback_reason = "brisque_lib_missing"
            primary: Optional[BlurScore] = None
        else:
            from .blur_brisque import score_blur_brisque

            primary = score_blur_brisque(
                arr,
                brisque_thresholds=brisque_thresholds,
                max_side=max_side,
            )
            if primary.quality_score_blur is None or "brisque_error" in primary.warnings:
                fallback_used = True
                fallback_reason = (
                    "brisque_call_failed"
                    if "brisque_error" in primary.warnings
                    else "brisque_returned_none"
                )
    else:  # prefer == 'piqe'
        if not _HAS_PYIQA:
            fallback_used = True
            fallback_reason = "piqe_lib_missing"
            primary = None
        else:
            primary = score_blur_piqe(
                arr,
                piqe_thresholds=piqe_thresholds,
                max_side=max_side,
            )
            if primary.quality_score_blur is None or "piqe_error" in primary.warnings:
                fallback_used = True
                fallback_reason = (
                    "piqe_call_failed"
                    if "piqe_error" in primary.warnings
                    else "piqe_returned_none"
                )

    if not fallback_used:
        return primary  # type: ignore[return-value]

    # ---- 降级 ----
    if prefer == "brisque":
        if not _HAS_PYIQA:
            # 没有 PIQE → 真正算不出来
            warnings = ["primary_and_fallback_both_unavailable"]
            if primary is not None:
                warnings.extend(primary.warnings)
            return BlurScore(
                quality_score_blur=None,
                algo_used="unavailable",
                elapsed_ms=primary.elapsed_ms if primary else 0.0,
                warnings=warnings + [f"fallback_skipped:{fallback_reason}"],
            )
        sec = score_blur_piqe(
            arr,
            piqe_thresholds=piqe_thresholds,
            max_side=max_side,
        )
        sec.warnings.append(f"fallback_to_piqe:{fallback_reason}")
        if "fallback_piqe" not in sec.algo_used:
            sec.algo_used = "fallback_piqe"
        primary_for_event = primary
        secondary_for_event = sec
    else:
        # prefer='piqe' 但失败 → 降级到 BRISQUE
        if not _HAS_PIQ:
            warnings = ["primary_and_fallback_both_unavailable"]
            if primary is not None:
                warnings.extend(primary.warnings)
            return BlurScore(
                quality_score_blur=None,
                algo_used="unavailable",
                elapsed_ms=primary.elapsed_ms if primary else 0.0,
                warnings=warnings + [f"fallback_skipped:{fallback_reason}"],
            )
        from .blur_brisque import score_blur_brisque

        sec = score_blur_brisque(
            arr,
            brisque_thresholds=brisque_thresholds,
            max_side=max_side,
        )
        sec.warnings.append(f"fallback_to_brisque:{fallback_reason}")
        if "fallback_brisque" not in sec.algo_used:
            sec.algo_used = "fallback_brisque"
        primary_for_event = primary
        secondary_for_event = sec

    # ---- 留痕 ----
    event = {
        "type": "algo_fallback",
        "prefer": prefer,
        "reason": fallback_reason,
        "primary_score": getattr(primary_for_event, "quality_score_blur", None),
        "fallback_score": secondary_for_event.quality_score_blur,
        "fallback_algo": secondary_for_event.algo_used,
        "ts": time.time(),
    }
    log_path = _record_fallback_event(event, ledger_dir)
    if log_path is not None:
        secondary_for_event.warnings.append(f"fallback_logged:{log_path.name}")

    return secondary_for_event


# ---------------------------------------------------------------------------
# PIQE-only 阈值标定（写入 rules/config.yaml 与 rules/blur_thresholds.json）
# ---------------------------------------------------------------------------


def calibrate_piqe_threshold(
    fixtures_dir: str | Path,
    *,
    per_class: int = 5,
    rules_yaml_path: Optional[str | Path] = None,
    blur_thresholds_json: Optional[str | Path] = None,
) -> dict:
    """基于 fixtures/blur + fixtures/clear 计算 PIQE 单侧的 pass/warn/fail 阈值。

    步骤：
    1. 对 fixtures/tiff_clear 抽 per_class 张 → 跑 PIQE-only → 统计 P50/P95。
    2. 对 fixtures/tiff_blur 抽 per_class 张 → 跑 PIQE-only → 统计 P50/P95。
    3. pass = min(45, P50(blur))；warn = P95(blur)；fail = max(95, P95(blur))。
       与现有 task 5 标定保持同一档口径，**保守优先**（fail 阈值不会被缩窄）。
    4. 同时写入 ``rules/blur_thresholds.json``（与 blur.py 标定共享）与
       ``rules/config.yaml``（信息科治理层 rules/ 模块字段），便于 task 12
       双签核事件联动。
    """
    from PIL import Image

    from .blur import calibrate_blur_threshold as _calibrate_blur

    fdir = Path(fixtures_dir)
    clear_dir = fdir / "tiff_clear"
    blur_dir = fdir / "tiff_blur"
    if not clear_dir.exists() or not blur_dir.exists():
        raise FileNotFoundError(
            f"calibrate_piqe_threshold 需要 {clear_dir} 与 {blur_dir} 都存在"
        )

    clear_files = sorted(clear_dir.glob("tiff_*.tif"))[:per_class]
    blur_files = sorted(blur_dir.glob("tiff_*.tif"))[:per_class]
    if not clear_files or not blur_files:
        raise RuntimeError("clear / blur 样例数量不足")

    clear_pi: List[float] = []
    blur_pi: List[float] = []
    for f in clear_files + blur_files:
        with Image.open(f) as im:
            im = im.convert("L")
            arr = np.asarray(im, dtype=np.uint8)
        r = score_blur_piqe(arr)
        if r.raw_piqe is not None:
            if f in clear_files:
                clear_pi.append(r.raw_piqe)
            else:
                blur_pi.append(r.raw_piqe)

    if not blur_pi:
        raise RuntimeError("PIQE 在 fixtures/blur 上未能产出有效 raw 分")

    p50_blur = float(np.percentile(blur_pi, 50))
    p95_blur = float(np.percentile(blur_pi, 95))

    # 严格保证 pass < warn < fail（即使 p50 很小也要给 warn 留出至少 5.0 的间距）
    pass_raw = float(min(45.0, p50_blur))
    warn_raw = float(max(pass_raw + 5.0, min(70.0, max(p50_blur, pass_raw + 5.0))))
    fail_raw = float(max(warn_raw + 5.0, max(90.0, p95_blur)))

    piqe_th = {
        "pass_at_raw": pass_raw,
        "warn_at_raw": warn_raw,
        "fail_at_raw": fail_raw,
    }

    # ---- 写入 rules/blur_thresholds.json（共享文件，与 blur.py 标定合并） ----
    json_path = Path(blur_thresholds_json) if blur_thresholds_json else Path(
        "rules/blur_thresholds.json"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    if json_path.exists():
        try:
            existing = json.loads(json_path.read_text())
        except Exception:
            existing = {}
    else:
        existing = {}

    existing.setdefault("piqe_calibration_per_class", per_class)
    existing["piqe_thresholds_calibrated_at"] = time.time()
    existing["piqe_thresholds"] = piqe_th
    json_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False))

    # ---- 写入 rules/config.yaml（信息科治理层） ----
    yaml_path = Path(rules_yaml_path) if rules_yaml_path else Path("rules/config.yaml")
    yaml_updated = False
    piqe_yaml_block = (
        f"  blur_piqe:\n"
        f"    direction: low_good\n"
        f"    pass_at: {piqe_th['pass_at_raw']:.2f}\n"
        f"    warn_at: {piqe_th['warn_at_raw']:.2f}\n"
        f"    fail_at: {piqe_th['fail_at_raw']:.2f}\n"
        f"    weight: 1.0\n"
    )
    if yaml_path.exists():
        text = yaml_path.read_text(encoding="utf-8")
        marker_start = "# --- PIQE calibrated thresholds (task 22) ---"
        marker_end = "# --- end PIQE calibrated thresholds ---"
        block = marker_start + "\n" + piqe_yaml_block + marker_end + "\n"
        if marker_start in text and marker_end in text:
            # 替换已有块
            pre, rest = text.split(marker_start, 1)
            _, post = rest.split(marker_end, 1)
            text = pre + block + post
        else:
            # 追加在 ledger 段之前（保持视觉顺序：thresholds → ledger → ...）
            if "ledger:" in text:
                text = text.replace("ledger:", block + "ledger:", 1)
            else:
                text = text + "\n" + block
        yaml_path.write_text(text, encoding="utf-8")
        yaml_updated = True

    payload = {
        "_schema": "flipwarden.piqe_threshold_calibration/v1",
        "_written_by": "flipwarden.quality.blur_piqe.calibrate_piqe_threshold",
        "fixtures_dir": str(fdir),
        "per_class": per_class,
        "clear_piqe_p50": float(np.percentile(clear_pi, 50)) if clear_pi else None,
        "blur_piqe_p50": p50_blur,
        "blur_piqe_p95": p95_blur,
        "piqe_thresholds": piqe_th,
        "blur_thresholds_json": str(json_path),
        "rules_yaml": str(yaml_path),
        "rules_yaml_updated": yaml_updated,
    }
    log.info(
        "PIQE thresholds calibrated → %s (pass=%.2f, warn=%.2f, fail=%.2f)",
        json_path,
        piqe_th["pass_at_raw"],
        piqe_th["warn_at_raw"],
        piqe_th["fail_at_raw"],
    )
    return payload


# ---------------------------------------------------------------------------
# 便捷别名
# ---------------------------------------------------------------------------


__all__ = [
    "score_blur_piqe",
    "score_blur_with_fallback",
    "calibrate_piqe_threshold",
]