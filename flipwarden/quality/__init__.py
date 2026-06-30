"""Quality scoring layer (Phase 4 · task 5/6/7/8 + 21/22 + 23/24).

Sub-modules:
- blur.py            BRISQUE + PIQE 双实现模糊度评分（task 5）
- blur_brisque.py    BRISQUE-only 单实现（task 21 · baseline 对照）
- blur_piqe.py       PIQE-only 单实现（task 22 · baseline 对照 + 自动回退）
- corner.py          缺角 单路独立化（task 23 · Canny + projection + 自适应阈值）
- skew.py            错位 单路独立化（task 24 · Canny + 透视估计 + minAreaRect + 自适应）
- corner_skew.py     缺角 + 错位 检测（task 6 · Canny + projection + minAreaRect）
- onnx_classifier.py ONNX MobileNetV3-Small 5 类分类器（task 7）
- verdict.py         多算法融合 + pass/warn/fail 阈值聚合（task 8 · 核心差异化收口层）
"""
from __future__ import annotations

from .blur import (  # noqa: F401
    BlurScore,
    DEFAULT_BRISQUE_THRESHOLDS,
    DEFAULT_PIQE_THRESHOLDS,
    calibrate_blur_threshold,
    has_piq,
    has_pyiqa,
    has_torch,
    load_blur_thresholds,
    score_blur,
)
from .blur_brisque import score_blur_brisque  # noqa: F401
from .blur_piqe import (  # noqa: F401
    calibrate_piqe_threshold,
    score_blur_piqe,
    score_blur_with_fallback,
)
from .corner import (  # noqa: F401
    CornerScore as CornerScoreV2,
    score_corner as score_corner_v2,
)
from .corner_skew import (  # noqa: F401
    CornerScore,
    CornerSkewScore,
    SkewScore,
    has_cv2,
    score_corner,
    score_corner_skew,
    score_skew,
)
from .skew import (  # noqa: F401
    SkewScore as SkewScoreV2,
    score_skew as score_skew_v2,
)
from .onnx_classifier import (  # noqa: F401
    CLASS_LABELS,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    NUM_CLASSES,
    DEFAULT_MOCK_MODEL_PATH,
    MODEL_INPUT_H,
    MODEL_INPUT_W,
    Classifier,
    OnnxClassifyResult,
    benchmark_classifier,
    has_onnxruntime,
    load_model,
    score_classifier,
    warmup_classifier,  # task 26: 避免首次推理抖动
)
from .verdict import (  # noqa: F401
    DEFAULT_RULES,
    MetricDecision,
    ONNX_CLASS_HARD_DECISION,
    VERDICT_FAIL,
    VERDICT_PASS,
    VERDICT_UNKNOWN,
    VERDICT_WARN,
    VerdictResult,
    aggregate_from_objects,
    aggregate_verdict,
    load_rules,
)

__all__ = [
    # blur
    "BlurScore",
    "score_blur",
    "score_blur_brisque",  # task 21
    "score_blur_piqe",  # task 22
    "score_blur_with_fallback",  # task 22
    "calibrate_piqe_threshold",  # task 22
    "calibrate_blur_threshold",
    "load_blur_thresholds",
    "DEFAULT_BRISQUE_THRESHOLDS",
    "DEFAULT_PIQE_THRESHOLDS",
    "has_torch",
    "has_piq",
    "has_pyiqa",
    # corner / skew
    "CornerScore",
    "SkewScore",
    "CornerSkewScore",
    "score_corner",
    "score_skew",
    "score_corner_skew",
    "has_cv2",
    # task 23: corner 独立模块（深度独立化）
    "CornerScoreV2",
    "score_corner_v2",
    # task 24: skew 独立模块（深度独立化）
    "SkewScoreV2",
    "score_skew_v2",
    # onnx classifier (task 7)
    "Classifier",
    "OnnxClassifyResult",
    "CLASS_LABELS",
    "IDX_TO_LABEL",
    "LABEL_TO_IDX",
    "NUM_CLASSES",
    "DEFAULT_MOCK_MODEL_PATH",
    "MODEL_INPUT_H",
    "MODEL_INPUT_W",
    "has_onnxruntime",
    "load_model",
    "score_classifier",
    "benchmark_classifier",
    "warmup_classifier",  # task 26: 预热避免首次推理抖动
    # verdict (task 8 · 核心差异化收口层)
    "VERDICT_PASS",
    "VERDICT_WARN",
    "VERDICT_FAIL",
    "VERDICT_UNKNOWN",
    "ONNX_CLASS_HARD_DECISION",
    "DEFAULT_RULES",
    "MetricDecision",
    "VerdictResult",
    "load_rules",
    "aggregate_verdict",
    "aggregate_from_objects",
]