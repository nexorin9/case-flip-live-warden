"""ONNX MobileNetV3-Small 5 类分类器（清晰 / 模糊 / 缺角 / 错位 / 复印痕迹）。

Phase 4 · task 7 · 核心差异化 · 模块 ②
--------------------------------------

工程要点
~~~~~~~~

- **本地 CPU 推理**（onnxruntime 1.17+），零外网依赖；推理延迟 < 50ms / 张
  （1024×1280 输入在 macOS M-series 实测中位 ≈ 5–15ms）。
- **接口契约** ``load_model(onnx_path) → Classifier`` /
  ``predict(tiff_array) → OnnxClassifyResult``；上层（verdict/ledger/api）
  只依赖这两个接口，**真实模型可替换**（信息科训练后改 ``rules/config.yaml``
  的 ``onnx_model_path`` 即可）。
- **mock 模型兼容**：仓库默认 ship 一个 ``rules/mock_mobilenetv3_small.onnx``
  （< 10 MB，固定随机权重，由 ``scripts/gen_mock_onnx.py`` 生成），保证
  pipeline 在无真实模型时也能跑通。真实模型 → ``onnx_class_idx`` 同样映射
  到 5 类标签：{0: clear, 1: blur, 2: corner, 3: skew, 4: copy}。
- **软依赖**：onnxruntime 缺失时 ``has_onnxruntime() == False``；predict
  返回 ``None + warning='onnxruntime_missing'``，**不抛错**。

数据契约
~~~~~~~~

::

    OnnxClassifyResult
        quality_score_class   : float ∈ [0, 100]   # top-1 概率 × 100
        onnx_class_idx        : int ∈ {0,1,2,3,4}
        onnx_class_label      : str ∈ {'clear','blur','corner','skew','copy'}
        top1_prob             : float ∈ [0, 1]
        probs                 : List[float, 5]
        elapsed_ms            : float
        warnings              : List[str]
        model_path            : Optional[str]
        model_kind            : str  # 'mock' or 'real' or 'unknown'

边界用例
~~~~~~~~

- 纯黑 / 纯白页 → onnx_class_idx = 1（模糊）+ warning
- 超小（< 64×64）→ None + warning='tiny_page'
- 超大（>= 30M 像素）→ downscale 到 1024×1280 再喂入
- onnxruntime 未装 → None + warning='onnxruntime_missing'
- 模型路径不存在 → 走 mock fallback（保证 demo 仍可跑通）

预热 (task 26 深化)
~~~~~~~~~~~~~~~~~~~~

首次 onnxruntime 推理常因 thread pool / memory allocator 冷启动而耗时
**显著高于稳态**（典型 5–10×），不利于大屏实时反馈稳定性。提供：

- ``Classifier.warmup(n_dummy_runs=3, dummy_shape=None)``：跑 N 次 dummy 推理
- ``warmup_classifier(onnx_path=None, n_dummy_runs=3, allow_mock_fallback=True)``：
  load_model + warmup 一次性便捷入口；返回 ``None`` 仅当模型加载失败

Service 启动时调用一次 warmup，避免首张 TIFF 触发数十毫秒抖动。

测试
~~~~

- ``tests/test_onnx_classifier.py``：5 类各 10 张 → class ∈ {0..4}、
  top-1 prob ≥ 0.05（mock 放宽）；边界用例 4 件套 + 模型切换 +
  elapsed_ms 分布。

CLI
~~~

::

    flipwarden eval-classifier <tiff_path>
    flipwarden eval-classifier <tiff_path> --model rules/mock_mobilenetv3_small.onnx
    flipwarden benchmark-classifier --fixtures tests/fixtures --per-class 10
"""
from __future__ import annotations

import hashlib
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
# 5 类标签契约（与 scripts/gen_mock_onnx.py CLASS_LABELS 严格对齐）
# ---------------------------------------------------------------------------

CLASS_LABELS: Tuple[str, ...] = ("clear", "blur", "corner", "skew", "copy")
NUM_CLASSES = len(CLASS_LABELS)
LABEL_TO_IDX = {label: i for i, label in enumerate(CLASS_LABELS)}
IDX_TO_LABEL = {i: label for i, label in enumerate(CLASS_LABELS)}

# MobileNetV3-Small 标准输入
MODEL_INPUT_H = 224
MODEL_INPUT_W = 224
MODEL_INPUT_SHAPE = (1, 3, MODEL_INPUT_H, MODEL_INPUT_W)  # NCHW

# 默认 mock 模型路径（由 scripts/gen_mock_onnx.py 生成）
DEFAULT_MOCK_MODEL_PATH = Path("rules/mock_mobilenetv3_small.onnx")

# ---------------------------------------------------------------------------
# 可选依赖检测（onnxruntime）
# ---------------------------------------------------------------------------

_HAS_ONNXRUNTIME = False
try:  # pragma: no cover
    import onnxruntime as _ort  # noqa: F401

    _HAS_ONNXRUNTIME = True
except Exception:  # pragma: no cover
    _ort = None  # type: ignore


def has_onnxruntime() -> bool:
    """返回 onnxruntime 是否可用（用于上层降级路径判断）。"""
    return _HAS_ONNXRUNTIME


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class OnnxClassifyResult:
    """ONNX 5 类分类结果。

    字段语义：
    - ``quality_score_class`` ∈ [0, 100]：top-1 概率 × 100，越大表示模型
      对预测结果越自信。verdict 模块会与 blur/corner/skew 评分做融合。
    - ``onnx_class_idx`` ∈ {0..4}：预测类别，**契约稳定**。
    - ``onnx_class_label`` ∈ CLASS_LABELS：人类可读标签。
    - ``top1_prob`` ∈ [0, 1]：softmax 后 top-1 概率。
    - ``probs``：5 类 softmax 概率列表，保留小数 6 位。
    - ``elapsed_ms``：端到端单张推理耗时（不含图像加载）。
    - ``warnings``：边界用例标记列表。
    - ``model_path`` / ``model_kind``：可追溯性，便于 ledger/ 留痕。
    """

    quality_score_class: float
    onnx_class_idx: int
    onnx_class_label: str
    top1_prob: float
    probs: List[float] = field(default_factory=list)
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
    model_path: Optional[str] = None
    model_kind: str = "unknown"  # 'mock' / 'real' / 'mock_fallback'
    model_sha256_short: str = ""  # task 25：便于 ledger 留痕引用

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Classifier：load_model() 的返回值，提供 predict() 接口
# ---------------------------------------------------------------------------


class Classifier:
    """ONNX 模型包装（封装 InferenceSession + 预处理 + 后处理）。"""

    def __init__(
        self,
        session,
        model_path: Path,
        kind: str,
        input_name: str,
        output_name: str,
        model_sha256_short: str = "",
    ):
        self._session = session
        self.model_path = Path(model_path)
        self.kind = kind
        self.input_name = input_name
        self.output_name = output_name
        self.model_sha256_short = model_sha256_short

    @property
    def model_kind(self) -> str:
        return self.kind

    @property
    def is_mock(self) -> bool:
        return self.kind.startswith("mock")

    def predict(self, tiff: np.ndarray | "Image.Image" | str | Path) -> OnnxClassifyResult:
        """对单张 TIFF 做 5 类分类。

        入参可以是：
        - ``np.ndarray``：灰度或 RGB，dtype=uint8/float32
        - ``PIL.Image.Image``
        - ``str`` / ``Path``：TIFF 文件路径

        返回 ``OnnxClassifyResult``。所有边界用例返回 ``None + warning``
        由 ``score_classifier()`` 顶层收口（保持 Classifier 实例层纯净）。
        """
        # ---- 1. 预处理（numpy / PIL → 灰度 uint8） ----
        arr = _to_grayscale_uint8(tiff)
        if arr is None:
            return OnnxClassifyResult(
                quality_score_class=0.0,
                onnx_class_idx=1,  # 默认标模糊
                onnx_class_label="blur",
                top1_prob=0.0,
                elapsed_ms=0.0,
                warnings=["decode_failed"],
                model_path=str(self.model_path),
                model_kind=self.kind,
                model_sha256_short=self.model_sha256_short,
            )

        # 边界：纯黑 / 纯白
        if _is_all_black(arr):
            return OnnxClassifyResult(
                quality_score_class=0.0,
                onnx_class_idx=1,
                onnx_class_label="blur",
                top1_prob=0.0,
                warnings=["all_black"],
                model_path=str(self.model_path),
                model_kind=self.kind,
                model_sha256_short=self.model_sha256_short,
            )
        if _is_all_white(arr):
            return OnnxClassifyResult(
                quality_score_class=0.0,
                onnx_class_idx=1,
                onnx_class_label="blur",
                top1_prob=0.0,
                warnings=["all_white"],
                model_path=str(self.model_path),
                model_kind=self.kind,
                model_sha256_short=self.model_sha256_short,
            )

        # 边界：超小（< 64×64）—— 不送模型，直接 None
        h, w = arr.shape[:2]
        if h < 64 or w < 64:
            return OnnxClassifyResult(
                quality_score_class=0.0,
                onnx_class_idx=1,
                onnx_class_label="blur",
                top1_prob=0.0,
                warnings=[f"tiny_page (h={h}, w={w})"],
                model_path=str(self.model_path),
                model_kind=self.kind,
                model_sha256_short=self.model_sha256_short,
            )

        # 边界：超大 → downscale（≤ 1024×1280）
        if h * w >= 30_000_000:
            arr = _downscale_max_side(arr, max_side=1280)

        # ---- 2. 预处理为 NCHW float32 ∈ [0, 1] ----
        x = _preprocess_nchw(arr)

        # ---- 3. 推理 ----
        t0 = time.perf_counter()
        try:
            outputs = self._session.run([self.output_name], {self.input_name: x})
        except Exception as e:  # pragma: no cover
            log.warning("onnxruntime 推理失败：%s", e)
            return OnnxClassifyResult(
                quality_score_class=0.0,
                onnx_class_idx=1,
                onnx_class_label="blur",
                top1_prob=0.0,
                warnings=[f"onnxruntime_error:{type(e).__name__}"],
                model_path=str(self.model_path),
                model_kind=self.kind,
                model_sha256_short=self.model_sha256_short,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        logits = np.asarray(outputs[0])
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)

        # softmax（若模型已含 softmax 节点，再做一次数值上等价）
        probs = _softmax(logits[0])

        top1_idx = int(np.argmax(probs))
        top1_prob = float(probs[top1_idx])
        quality_score = top1_prob * 100.0

        warnings = []
        if quality_score < 5.0:
            warnings.append("low_confidence")

        return OnnxClassifyResult(
            quality_score_class=quality_score,
            onnx_class_idx=top1_idx,
            onnx_class_label=IDX_TO_LABEL.get(top1_idx, "blur"),
            top1_prob=top1_prob,
            probs=[round(float(p), 6) for p in probs],
            elapsed_ms=elapsed_ms,
            warnings=warnings,
            model_path=str(self.model_path),
            model_kind=self.kind,
            model_sha256_short=self.model_sha256_short,
        )

    def warmup(
        self,
        n_dummy_runs: int = 3,
        dummy_shape: Optional[Tuple[int, int]] = None,
    ) -> dict:
        """预热 ONNX session，避免首次推理抖动（task 26）。

        onnxruntime 在首次推理时常因 thread pool / memory allocator 冷启动
        而耗时显著高于稳态（典型 5–10×）。Service / 大屏启动时调用一次
        ``warmup()``，避免首张翻拍触发数十毫秒抖动影响红黄绿反馈稳定性。

        参数：
        - ``n_dummy_runs``：dummy 推理次数（默认 3）。次数越多越稳但启动
          时间越长；3 次足以覆盖冷启动 + memory allocator。
        - ``dummy_shape``：dummy 输入图尺寸；默认 ``(MODEL_INPUT_H, MODEL_INPUT_W)``
          = (224, 224) 与模型原生输入一致。

        返回 ``dict``：
        - ``n_dummy_runs``：实际跑的次数
        - ``elapsed_ms_per_run``：每次耗时列表（3 位小数）
        - ``total_elapsed_ms``：总耗时
        - ``mean_elapsed_ms``：平均耗时
        - ``dummy_shape``：实际使用的 dummy 尺寸

        异常：
        - ``ValueError``：n_dummy_runs < 1 或 dummy_shape 含非法值
        - 推理失败 → 把 ``onnxruntime_error:<ExcName>`` 作为单元素 list 返回
        """
        if n_dummy_runs < 1:
            raise ValueError(f"n_dummy_runs 必须 ≥ 1，当前 {n_dummy_runs}")
        if dummy_shape is None:
            dummy_shape = (MODEL_INPUT_H, MODEL_INPUT_W)
        if len(dummy_shape) != 2:
            raise ValueError(f"dummy_shape 必须是 (H, W) 2-tuple，当前 {dummy_shape}")
        h_d, w_d = dummy_shape
        if h_d < 1 or w_d < 1:
            raise ValueError(f"dummy_shape 含非法维度：{dummy_shape}")

        dummy = np.full(dummy_shape, 128, dtype=np.uint8)
        x = _preprocess_nchw(dummy)

        timings: List[float] = []
        errors: List[str] = []
        for _ in range(n_dummy_runs):
            t0 = time.perf_counter()
            try:
                self._session.run([self.output_name], {self.input_name: x})
            except Exception as e:  # pragma: no cover
                errors.append(f"onnxruntime_error:{type(e).__name__}")
                break
            timings.append((time.perf_counter() - t0) * 1000.0)

        return {
            "n_dummy_runs": len(timings),
            "elapsed_ms_per_run": [round(float(t), 3) for t in timings],
            "total_elapsed_ms": round(float(sum(timings)), 3),
            "mean_elapsed_ms": (
                round(float(sum(timings) / len(timings)), 3) if timings else None
            ),
            "dummy_shape": list(dummy_shape),
            "errors": errors,
            "model_kind": self.kind,
            "model_path": str(self.model_path),
        }


# ---------------------------------------------------------------------------
# load_model：主入口
# ---------------------------------------------------------------------------


def load_model(
    onnx_path: str | Path,
    *,
    allow_mock_fallback: bool = True,
    mock_path: Optional[str | Path] = None,
) -> Optional[Classifier]:
    """加载 ONNX 模型；返回 ``Classifier`` 实例。

    失败模式：
    - onnxruntime 未装 → 返回 None
    - onnx_path 不存在 + allow_mock_fallback=True → 退回 mock_path
    - onnx_path 不存在 + allow_mock_fallback=False → 返回 None
    - onnx_path 存在但加载失败 → 抛 ``RuntimeError``（不静默）
    """
    if not _HAS_ONNXRUNTIME:
        log.warning("onnxruntime 未安装；load_model 返回 None")
        return None

    onnx_path = Path(onnx_path)
    mock_path = Path(mock_path) if mock_path is not None else DEFAULT_MOCK_MODEL_PATH

    target = onnx_path
    kind = "unknown"
    is_fallback = False

    if not target.exists():
        if allow_mock_fallback:
            log.warning(
                "ONNX 模型 %s 不存在；退回 mock fallback（%s）",
                onnx_path,
                mock_path,
            )
            target = mock_path
            kind = "mock_fallback"
            is_fallback = True
        else:
            log.error("ONNX 模型 %s 不存在且未启用 mock fallback", onnx_path)
            return None

    if not target.exists():
        log.error("mock 模型 %s 也不存在，请先跑 scripts/gen_mock_onnx.py", target)
        return None

    # 判断 mock vs real：通过 sidecar .meta.json / 大小启发式
    # 若已确认是 fallback 路径，保留 "mock_fallback" 标记（覆盖 detect 结果）
    if not is_fallback:
        kind = _detect_model_kind(target)
    model_sha256_short = _sha256_short(target)

    try:
        sess = _ort.InferenceSession(
            str(target),
            providers=["CPUExecutionProvider"],
        )
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"加载 ONNX 模型失败 {target}: {e}") from e

    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    log.info(
        "✓ loaded ONNX %s [%s] kind=%s in=%s out=%s sha256_short=%s",
        target.name, _human_size(target.stat().st_size), kind,
        in_meta.shape, out_meta.shape, model_sha256_short,
    )

    return Classifier(
        session=sess,
        model_path=target,
        kind=kind,
        input_name=in_meta.name,
        output_name=out_meta.name,
        model_sha256_short=model_sha256_short,
    )


# ---------------------------------------------------------------------------
# score_classifier：顶层便捷入口（内部 load + predict + 收口 None）
# ---------------------------------------------------------------------------


def score_classifier(
    tiff: np.ndarray | "Image.Image" | str | Path,
    *,
    onnx_path: Optional[str | Path] = None,
    allow_mock_fallback: bool = True,
    return_none_on_tiny: bool = True,
) -> Optional[OnnxClassifyResult]:
    """一次性「加载 + 推理」便捷函数。

    - 每次调用都会 load_model（适合 CLI / 测试；服务化场景请外部 cache）
    - onnx_path=None 时用 ``DEFAULT_MOCK_MODEL_PATH``
    - 返回 ``None`` 仅当模型加载失败；其他边界用例返回 ``OnnxClassifyResult``
      含 ``warnings`` 标记。
    - task 26：``return_none_on_tiny=True``（默认）→ 当 predict 输出含
      ``tiny_page`` warning 时，score_classifier 顶层返回 ``None``，便于
      上层（verdict / ledger / API）把「图像太小」当成「无法评估」而不是
      「判为模糊」。``Classifier.predict`` 本身仍返回结构化结果便于内部
      测试与 debug。
    """
    if onnx_path is None:
        onnx_path = DEFAULT_MOCK_MODEL_PATH

    classifier = load_model(
        onnx_path,
        allow_mock_fallback=allow_mock_fallback,
    )
    if classifier is None:
        return None

    result = classifier.predict(tiff)
    if result is None:
        return None
    if return_none_on_tiny and any("tiny_page" in w for w in result.warnings):
        return None
    return result


def warmup_classifier(
    onnx_path: Optional[str | Path] = None,
    *,
    n_dummy_runs: int = 3,
    dummy_shape: Optional[Tuple[int, int]] = None,
    allow_mock_fallback: bool = True,
) -> Optional[dict]:
    """load_model + warmup 一次性便捷入口（task 26）。

    返回 ``None`` 仅当模型加载失败；否则返回 ``Classifier.warmup()`` 的
    dict 结果。CLI 默认 ``onnx_path=None`` 走 ``DEFAULT_MOCK_MODEL_PATH``。

    使用场景：
    - Service / 大屏启动时调用一次，避免首张翻拍触发冷启动抖动
    - 测试中预热 session，让 latency 断言更稳
    """
    if onnx_path is None:
        onnx_path = DEFAULT_MOCK_MODEL_PATH

    classifier = load_model(
        onnx_path,
        allow_mock_fallback=allow_mock_fallback,
    )
    if classifier is None:
        return None

    return classifier.warmup(
        n_dummy_runs=n_dummy_runs,
        dummy_shape=dummy_shape,
    )


# ---------------------------------------------------------------------------
# benchmark：CLI 辅助
# ---------------------------------------------------------------------------


def benchmark_classifier(
    fixtures_dir: str | Path,
    *,
    per_class: int = 10,
    onnx_path: Optional[str | Path] = None,
) -> dict:
    """在 fixtures 上跑 ``per_class`` 张/类 → 耗时 + 准确率 + 混淆矩阵。"""
    fixtures_dir = Path(fixtures_dir)
    classifier = load_model(onnx_path or DEFAULT_MOCK_MODEL_PATH)
    if classifier is None:
        raise RuntimeError("model 加载失败；benchmark 终止")

    classes = ("tiff_clear", "tiff_blur", "tiff_corner", "tiff_skew", "tiff_copy")
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int32)
    elapsed_ms_list: List[float] = []
    per_class_summary = {}

    for cls_name in classes:
        cls_dir = fixtures_dir / cls_name
        if not cls_dir.exists():
            log.warning("缺少目录 %s", cls_dir)
            continue
        files = sorted(cls_dir.glob("*.tif"))[:per_class]
        truth_idx = LABEL_TO_IDX[cls_name.split("_", 1)[1]]  # 'clear' / 'blur' / ...
        correct = 0
        cls_elapsed = []
        for fpath in files:
            res = classifier.predict(fpath)
            if res is None:
                continue
            confusion[truth_idx, res.onnx_class_idx] += 1
            cls_elapsed.append(res.elapsed_ms)
            elapsed_ms_list.append(res.elapsed_ms)
            if res.onnx_class_idx == truth_idx:
                correct += 1
        per_class_summary[cls_name] = {
            "n": len(cls_elapsed),
            "correct": correct,
            "top1_accuracy": round(correct / max(1, len(cls_elapsed)), 4),
            "elapsed_ms_p50": round(float(np.median(cls_elapsed)), 2) if cls_elapsed else None,
            "elapsed_ms_p95": round(float(np.percentile(cls_elapsed, 95)), 2) if cls_elapsed else None,
        }

    overall_top1 = float(np.trace(confusion) / max(1, confusion.sum()))
    summary = {
        "model_kind": classifier.model_kind,
        "model_path": str(classifier.model_path),
        "per_class": per_class_summary,
        "confusion_matrix": confusion.tolist(),
        "class_labels": list(CLASS_LABELS),
        "overall_top1_accuracy": round(overall_top1, 4),
        "elapsed_ms_p50_overall": round(float(np.median(elapsed_ms_list)), 2) if elapsed_ms_list else None,
        "elapsed_ms_p95_overall": round(float(np.percentile(elapsed_ms_list, 95)), 2) if elapsed_ms_list else None,
        "n_total": len(elapsed_ms_list),
        "note": "mock 模型 top-1 准确率不具诊断意义；仅验证管道 + 耗时预算",
    }
    return summary


# ---------------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------------


def _detect_model_kind(onnx_path: Path) -> str:
    """通过 sidecar .meta.json 判断 mock vs real；否则按大小启发式。"""
    meta_path = onnx_path.with_suffix(onnx_path.suffix + ".meta.json")
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            kind = meta.get("kind", "unknown")
            if kind in ("mock", "real"):
                return kind
        except Exception:
            pass

    # 启发式：mock 模型典型 < 1 MB；真实 MobileNetV3-Small ≈ 5–10 MB
    size_mb = onnx_path.stat().st_size / 1024 / 1024
    if size_mb < 1.0:
        return "mock"
    return "real"


def _sha256_short(path: Path, n: int = 12) -> str:
    """计算文件 SHA-256 并截取前 n 字符（用于 ledger 留痕）。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _human_size(n_bytes: int) -> str:
    if n_bytes < 1024:
        return f"{n_bytes}B"
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024:.1f}KB"
    return f"{n_bytes / 1024 / 1024:.2f}MB"


def _to_grayscale_uint8(
    tiff: np.ndarray | "Image.Image" | str | Path,
) -> Optional[np.ndarray]:
    """统一到 2D uint8 灰度数组（None 表示解码失败）。"""
    if isinstance(tiff, (str, Path)):
        try:
            with Image.open(tiff) as im:
                im.load()
                if im.mode != "L":
                    im = im.convert("L")
                return np.array(im, dtype=np.uint8).copy()
        except Exception:
            return None

    if isinstance(tiff, Image.Image):
        try:
            if tiff.mode != "L":
                tiff = tiff.convert("L")
            return np.array(tiff, dtype=np.uint8).copy()
        except Exception:
            return None

    if isinstance(tiff, np.ndarray):
        arr = tiff
        if arr.ndim == 3:
            # RGB → 灰度（ITU-R BT.601）
            if arr.shape[2] >= 3:
                arr = (
                    0.299 * arr[..., 0]
                    + 0.587 * arr[..., 1]
                    + 0.114 * arr[..., 2]
                ).astype(np.uint8)
            else:
                arr = arr[..., 0]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
        return arr.copy()

    return None


def _is_all_black(arr: np.ndarray, threshold: int = 5) -> bool:
    """纯黑页判定：均值 ≤ threshold。"""
    return float(arr.mean()) <= threshold


def _is_all_white(arr: np.ndarray, threshold: int = 250) -> bool:
    """纯白页判定：均值 ≥ threshold。"""
    return float(arr.mean()) >= threshold


def _downscale_max_side(arr: np.ndarray, max_side: int = 1280) -> np.ndarray:
    """把 arr 的较长边 downscale 到 max_side（保持比例）。"""
    h, w = arr.shape[:2]
    if max(h, w) <= max_side:
        return arr
    scale = max_side / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    im = Image.fromarray(arr, mode="L")
    im = im.resize((new_w, new_h), Image.BILINEAR)
    return np.array(im, dtype=np.uint8)


def _preprocess_nchw(arr: np.ndarray) -> np.ndarray:
    """灰度 uint8 [H, W] → NCHW float32 [1, 3, 224, 224]，RGB 三通道复制 + /255。"""
    im = Image.fromarray(arr, mode="L")
    im = im.resize((MODEL_INPUT_W, MODEL_INPUT_H), Image.BILINEAR)
    gray = np.asarray(im, dtype=np.float32) / 255.0  # [224, 224]
    rgb = np.stack([gray, gray, gray], axis=0)  # [3, 224, 224]
    nchw = rgb[None, ...]  # [1, 3, 224, 224]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    """数值稳定 softmax。"""
    x = x.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return (e / e.sum()).astype(np.float32)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_eval_classifier(argv: Optional[list] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="对单张 TIFF 跑 ONNX 5 类分类",
    )
    parser.add_argument("tiff", help="TIFF 文件路径")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="ONNX 模型路径（默认走 mock fallback）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    result = score_classifier(args.tiff, onnx_path=args.model)
    if result is None:
        print(json.dumps({"error": "model_load_failed"}, ensure_ascii=False))
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"class={result.onnx_class_label} (idx={result.onnx_class_idx}), "
            f"top1_prob={result.top1_prob:.4f}, "
            f"quality_score={result.quality_score_class:.2f}, "
            f"elapsed_ms={result.elapsed_ms:.2f}, "
            f"model_kind={result.model_kind}"
        )
        if result.warnings:
            print(f"warnings: {result.warnings}")
    return 0


def _cli_benchmark_classifier(argv: Optional[list] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="在 fixtures 上 benchmark ONNX 5 类分类器",
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path("tests/fixtures"),
        help="fixtures 根目录（含 tiff_clear / tiff_blur / tiff_corner / tiff_skew / tiff_copy）",
    )
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tests/benchmarks/onnx_classifier_bench.json"),
    )
    args = parser.parse_args(argv)

    summary = benchmark_classifier(
        args.fixtures,
        per_class=args.per_class,
        onnx_path=args.model,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"✓ benchmark saved → {args.out} "
        f"(n={summary['n_total']}, top1={summary['overall_top1_accuracy']}, "
        f"p50={summary['elapsed_ms_p50_overall']}ms, "
        f"p95={summary['elapsed_ms_p95_overall']}ms)"
    )
    return 0


def _cli_warmup_classifier(argv: Optional[list] = None) -> int:
    """预热 ONNX session；打印每次耗时 + 累计。

    Service / 大屏启动时建议调用一次，避免首张翻拍触发冷启动抖动。
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="预热 ONNX 5 类分类器 session",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="ONNX 模型路径（默认走 mock fallback）",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=3,
        help="dummy 推理次数（默认 3）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    result = warmup_classifier(args.model, n_dummy_runs=args.n)
    if result is None:
        print(json.dumps({"error": "model_load_failed"}, ensure_ascii=False))
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"✓ warmup done (n={result['n_dummy_runs']}, "
            f"mean={result['mean_elapsed_ms']:.2f}ms, "
            f"total={result['total_elapsed_ms']:.2f}ms, "
            f"model_kind={result['model_kind']})"
        )
        for i, t in enumerate(result["elapsed_ms_per_run"], 1):
            print(f"  run #{i}: {t:.3f}ms")
    return 0