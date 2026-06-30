"""多算法融合 + 阈值聚合产出 pass/warn/fail verdict（核心差异化模块收口层）。

Phase 4 · task 8 · 核心差异化
--------------------------------

工程要点
~~~~~~~~

- **输入融合**：把 ``blur / corner / skew / onnx_class`` 四路评分按统一规则映射成
  ``pass / warn / fail`` 三档局部决策，然后取**最差**作为最终 verdict。
- **方向归一**：blur **高分 = 清晰 = 好**；corner / skew **高分 = 坏**。
  verdict.py 负责把方向归一，使上层只需要关心三档标签。
- **ONNX 5 类硬规则**：ONNX 模型预测非 "clear" 类（idx ∈ {1,2,3,4}）一律视为
  ``fail``；预测 ``copy``（idx=4，复印痕迹）即便置信度低也强制 fail。
  这是「复印痕迹在病案归档中永远不可接受」的硬业务约束。
- **灰度报警**：``warn`` **不阻断**翻拍流程，但写入大屏与 ledger；
  ``fail`` **强制**翻拍员重新翻拍，并把事件以更显著的样式记录。
- **规则版本**：每个 rule YAML 含 ``rule_version_id`` 字段，
  verdict 结果里也带回这个 id，便于 ledger 留痕与回放。
- **优雅降级**：若 blur/corner/skew/onnx 任一路为 ``None``，只基于可用信号聚合；
  全空时返回 ``verdict = 'unknown'`` + warning，**绝不抛错**。
- **配置加载**：阈值来自 ``flipwarden/rules/config.yaml``（详见 rules/config.py）；
  默认阈值（``DEFAULT_RULES``）保证仓库首次启动即可工作。

测试
~~~~

- ``tests/test_verdict.py``：构造 **4 类边界 × 3 档阈值 = 12 个 mock 评分组合**
  验证聚合逻辑稳定；CLI ``flipwarden eval <tiff> --rules <rule_id>`` 可调用。

CLI
~~~

::

    flipwarden eval <tiff_path> --rules <rule_id_or_path>
    flipwarden rules show
    flipwarden rules validate <yaml_path>
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 三档决策常量
# ---------------------------------------------------------------------------

VERDICT_PASS = "pass"
VERDICT_WARN = "warn"
VERDICT_FAIL = "fail"
VERDICT_UNKNOWN = "unknown"

VERDICT_ORDER = {
    VERDICT_PASS: 0,
    VERDICT_WARN: 1,
    VERDICT_FAIL: 2,
    VERDICT_UNKNOWN: -1,
}

# ONNX 5 类索引（与 onnx_classifier.CLASS_LABELS 严格对齐）
# 0=clear, 1=blur, 2=corner, 3=skew, 4=copy
ONNX_CLASS_HARD_DECISION = {
    0: VERDICT_PASS,  # clear → pass
    1: VERDICT_FAIL,  # blur  → fail
    2: VERDICT_FAIL,  # corner → fail
    3: VERDICT_FAIL,  # skew → fail
    4: VERDICT_FAIL,  # copy (复印痕迹) → fail 永远不可接受
}


# ---------------------------------------------------------------------------
# 默认规则（仓库首次启动兜底；配置加载后会覆盖）
# ---------------------------------------------------------------------------

DEFAULT_RULES: Dict[str, Any] = {
    "rule_version_id": "default-v1",
    "rule_description": "出厂默认阈值；信息科可基于飞检口径调整",
    "thresholds": {
        # blur: 高分=清晰=好；pass_at_score≥70 / warn_at_score≥40 / fail_at_score<40
        "blur": {
            "direction": "high_good",
            "pass_at": 70.0,
            "warn_at": 40.0,
            "fail_at": 40.0,
            "weight": 1.0,
        },
        # corner: 高分=缺失多=坏；pass_at_score≤5 / warn_at_score≤15 / fail_at_score>15
        "corner": {
            "direction": "low_good",
            "pass_at": 5.0,
            "warn_at": 15.0,
            "fail_at": 15.0,
            "weight": 1.0,
        },
        # skew: 高分=错位大=坏；与 corner 同口径
        "skew": {
            "direction": "low_good",
            "pass_at": 5.0,
            "warn_at": 15.0,
            "fail_at": 15.0,
            "weight": 1.0,
        },
        # onnx_class: 5 类硬规则；阈值不再用数值
        "onnx_class": {
            "direction": "categorical",
            "pass_at": None,
            "warn_at": None,
            "fail_at": None,
            "weight": 1.5,  # 分类器决策比单一标量更具判别力，权重略高
            "fail_labels": [1, 2, 3, 4],  # 非 clear 一律 fail
        },
    },
}


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class MetricDecision:
    """单路评分的局部决策。

    Attributes
    ----------
    metric
        评分名称（``blur`` / ``corner`` / ``skew`` / ``onnx_class``）。
    score
        原始评分（corner/skew 取 ``quality_score_corner/skew``；blur 取
        ``quality_score_blur``；onnx_class 取 ``onnx_class_idx``）。
    decision
        ``pass`` / ``warn`` / ``fail`` / ``unknown``。
    direction
        ``high_good`` / ``low_good`` / ``categorical``。
    rule_version_id
        本决策使用的规则版本号。
    reason
        一句话解释（例如「blur score=85.0 ≥ pass_at 70」），便于大屏显示。
    warnings
        软告警字符串列表。
    """

    metric: str
    score: Optional[float]
    decision: str
    direction: str
    rule_version_id: str
    reason: str = ""
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VerdictResult:
    """最终聚合 verdict。

    Attributes
    ----------
    verdict
        ``pass`` / ``warn`` / ``fail`` / ``unknown``。
        ``unknown`` 表示所有输入都不可用（依赖缺失、tiny_page 等）。
    rule_version_id
        当前生效的规则版本号。
    decisions
        每路评分的局部决策列表。
    aggregated_score
        取最差决策对应的「坏分」标量（0=pass, 1=warn, 2=fail, -1=unknown）。
    block_reshoot
        ``True`` 时大屏应强制翻拍员重新翻拍（仅 fail 时为 True）。
    dashboard_alert
        ``True`` 时大屏应给出红黄绿中黄/红的视觉提示（warn 或 fail）。
    blur_score / corner_score / skew_score
        输入回显（便于 ledger 留痕）。
    onnx_class_idx / onnx_class_label
        输入回显（便于 ledger 留痕）。
    elapsed_ms
        聚合耗时（ms），目前非常小（< 1ms）但保留字段便于后续加复杂度。
    warnings
        软告警字符串列表。
    """

    verdict: str
    rule_version_id: str
    decisions: List[MetricDecision] = field(default_factory=list)
    aggregated_score: int = -1
    block_reshoot: bool = False
    dashboard_alert: bool = False
    blur_score: Optional[float] = None
    corner_score: Optional[float] = None
    skew_score: Optional[float] = None
    onnx_class_idx: Optional[int] = None
    onnx_class_label: Optional[str] = None
    elapsed_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decisions"] = [m.to_dict() for m in self.decisions]
        return d


# ---------------------------------------------------------------------------
# 单路决策
# ---------------------------------------------------------------------------


def _decide_scalar(
    metric: str,
    score: Optional[float],
    cfg: Dict[str, Any],
    rule_version_id: str,
) -> MetricDecision:
    """对单路标量评分（blur / corner / skew）做三档决策。

    direction
        ``high_good``：score 越大越好（pass_at 是下界）。
        ``low_good``：score 越小越好（pass_at 是上界）。
        ``categorical``：不走此函数（onnx_class 单独处理）。
    """
    direction = cfg.get("direction", "high_good")
    pass_at = cfg.get("pass_at")
    warn_at = cfg.get("warn_at")
    fail_at = cfg.get("fail_at")

    warnings: List[str] = []
    if score is None:
        return MetricDecision(
            metric=metric,
            score=None,
            decision=VERDICT_UNKNOWN,
            direction=direction,
            rule_version_id=rule_version_id,
            reason="score unavailable (None)",
            warnings=warnings + ["metric_missing"],
        )

    if direction == "high_good":
        # score 越大越好
        # pass: score >= pass_at
        # warn: warn_at <= score < pass_at
        # fail: score < warn_at（warn/fail 阈值同值，所以 fall through 一律 fail）
        if pass_at is not None and score >= pass_at:
            decision = VERDICT_PASS
            reason = f"{metric} score={score:.1f} ≥ pass_at {pass_at:.1f}"
        elif warn_at is not None and score >= warn_at:
            decision = VERDICT_WARN
            reason = (
                f"{metric} score={score:.1f} in [warn_at {warn_at:.1f}, "
                f"pass_at {pass_at:.1f})"
            )
        else:
            decision = VERDICT_FAIL
            reason = (
                f"{metric} score={score:.1f} < warn_at "
                f"{warn_at if warn_at is not None else 'n/a'} → fail"
            )
    elif direction == "low_good":
        # score 越小越好
        if pass_at is not None and score <= pass_at:
            decision = VERDICT_PASS
            reason = f"{metric} score={score:.1f} ≤ pass_at {pass_at:.1f}"
        elif warn_at is not None and score <= warn_at:
            decision = VERDICT_WARN
            reason = (
                f"{metric} score={score:.1f} in (pass_at {pass_at:.1f}, "
                f"warn_at {warn_at:.1f}]"
            )
        else:
            decision = VERDICT_FAIL
            reason = (
                f"{metric} score={score:.1f} > warn_at "
                f"{warn_at if warn_at is not None else 'n/a'} → fail"
            )
    else:
        # 未知 direction → 保守 fail
        warnings.append(f"unknown_direction:{direction}")
        decision = VERDICT_FAIL
        reason = f"{metric} direction={direction} 不在白名单 → fail"

    return MetricDecision(
        metric=metric,
        score=float(score),
        decision=decision,
        direction=direction,
        rule_version_id=rule_version_id,
        reason=reason,
        warnings=warnings,
    )


def _decide_onnx(
    class_idx: Optional[int],
    cfg: Dict[str, Any],
    rule_version_id: str,
) -> MetricDecision:
    """对 ONNX 5 类分类做硬规则决策。

    5 类：0=clear / 1=blur / 2=corner / 3=skew / 4=copy。
    任何非 clear 类一律视为 fail（含 copy「复印痕迹」在病案归档中永远不可接受）。
    """
    warnings: List[str] = []
    if class_idx is None:
        return MetricDecision(
            metric="onnx_class",
            score=None,
            decision=VERDICT_UNKNOWN,
            direction="categorical",
            rule_version_id=rule_version_id,
            reason="onnx class_idx unavailable (None)",
            warnings=warnings + ["metric_missing"],
        )

    if not isinstance(class_idx, int) or class_idx < 0 or class_idx > 4:
        warnings.append(f"onnx_class_idx_out_of_range:{class_idx}")
        return MetricDecision(
            metric="onnx_class",
            score=float(class_idx) if class_idx is not None else None,
            decision=VERDICT_FAIL,
            direction="categorical",
            rule_version_id=rule_version_id,
            reason=f"onnx class_idx={class_idx} 越界 → fail",
            warnings=warnings,
        )

    decision = ONNX_CLASS_HARD_DECISION.get(class_idx, VERDICT_FAIL)
    label = ("clear", "blur", "corner", "skew", "copy")[class_idx]
    if decision == VERDICT_PASS:
        reason = f"onnx class={label}(idx={class_idx}) → pass"
    else:
        reason = f"onnx class={label}(idx={class_idx}) → fail (非 clear 永远 fail)"

    return MetricDecision(
        metric="onnx_class",
        score=float(class_idx),
        decision=decision,
        direction="categorical",
        rule_version_id=rule_version_id,
        reason=reason,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 规则加载（轻量版：仅本任务所需；task 12/35 会深化为完整 PyYAML + 字段校验）
# ---------------------------------------------------------------------------


def load_rules(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """加载规则 YAML；缺文件或加载失败时返回 ``DEFAULT_RULES``。

    这是 task 8 的「最小可用」版本，task 12/35 会替换为：
    - PyYAML 完整解析
    - 字段类型校验（threshold ∈ [0, 100]、direction ∈ {"high_good","low_good","categorical"}）
    - 错误配置启动时报错而非 silent fallback
    """
    if path is None:
        return dict(DEFAULT_RULES)
    p = Path(path)
    if not p.exists():
        log.debug("rules file %s 不存在；使用 DEFAULT_RULES", p)
        return dict(DEFAULT_RULES)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning("rules 加载失败 (%s)；使用 DEFAULT_RULES", e)
        return dict(DEFAULT_RULES)
    if not isinstance(data, dict) or "thresholds" not in data:
        log.warning("rules %s 结构非法（缺 thresholds）；使用 DEFAULT_RULES", p)
        return dict(DEFAULT_RULES)
    return data


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def aggregate_verdict(
    *,
    blur_score: Optional[float] = None,
    corner_score: Optional[float] = None,
    skew_score: Optional[float] = None,
    onnx_class_idx: Optional[int] = None,
    rules: Optional[Dict[str, Any]] = None,
    rules_path: Optional[str | Path] = None,
) -> VerdictResult:
    """聚合 4 路评分 → 最终 verdict。

    Parameters
    ----------
    blur_score
        ``quality_score_blur`` ∈ [0, 100]（高=清晰=好），可 None。
    corner_score
        ``quality_score_corner`` ∈ [0, 100]（高=缺失多=坏），可 None。
    skew_score
        ``quality_score_skew`` ∈ [0, 90]（高=错位大=坏），可 None。
    onnx_class_idx
        ONNX top-1 类别索引 ∈ {0..4}，可 None。
    rules
        已加载的规则 dict（与 ``rules_path`` 互斥）。
    rules_path
        规则 YAML 路径；缺省/失败时使用 ``DEFAULT_RULES``。
    """
    import time as _time

    t0 = _time.perf_counter()

    if rules is None:
        rules = load_rules(rules_path)

    rule_version_id = str(rules.get("rule_version_id", "unknown"))
    thresholds = rules.get("thresholds", {}) or {}

    blur_cfg = thresholds.get("blur", {})
    corner_cfg = thresholds.get("corner", {})
    skew_cfg = thresholds.get("skew", {})
    onnx_cfg = thresholds.get("onnx_class", {})

    blur_dec = _decide_scalar("blur", blur_score, blur_cfg, rule_version_id)
    corner_dec = _decide_scalar("corner", corner_score, corner_cfg, rule_version_id)
    skew_dec = _decide_scalar("skew", skew_score, skew_cfg, rule_version_id)
    onnx_dec = _decide_onnx(onnx_class_idx, onnx_cfg, rule_version_id)

    decisions: List[MetricDecision] = [blur_dec, corner_dec, skew_dec, onnx_dec]

    # 聚合：取最差；全 unknown → unknown
    known_decisions = [d for d in decisions if d.decision != VERDICT_UNKNOWN]
    if not known_decisions:
        verdict = VERDICT_UNKNOWN
        aggregated = VERDICT_ORDER[VERDICT_UNKNOWN]
    else:
        # 用 (decision, -weight) 排序：decision 越差 → weight 越大越优先
        def _sort_key(d: MetricDecision) -> Tuple[int, float]:
            # 越大越差
            order = VERDICT_ORDER[d.decision]
            # 权重取负，使得 weight 越大 → 排序越靠前
            weight_map = {"blur": 1.0, "corner": 1.0, "skew": 1.0, "onnx_class": 1.5}
            w = float(weight_map.get(d.metric, 1.0))
            return (order, -w)

        worst = max(known_decisions, key=_sort_key)
        verdict = worst.decision
        aggregated = VERDICT_ORDER[verdict]

    block_reshoot = verdict == VERDICT_FAIL
    dashboard_alert = verdict in (VERDICT_WARN, VERDICT_FAIL)

    elapsed_ms = (_time.perf_counter() - t0) * 1000.0

    return VerdictResult(
        verdict=verdict,
        rule_version_id=rule_version_id,
        decisions=decisions,
        aggregated_score=aggregated,
        block_reshoot=block_reshoot,
        dashboard_alert=dashboard_alert,
        blur_score=blur_score,
        corner_score=corner_score,
        skew_score=skew_score,
        onnx_class_idx=onnx_class_idx,
        onnx_class_label=("clear", "blur", "corner", "skew", "copy")[
            onnx_class_idx
        ]
        if isinstance(onnx_class_idx, int) and 0 <= onnx_class_idx <= 4
        else None,
        elapsed_ms=elapsed_ms,
        warnings=[
            w
            for d in decisions
            for w in d.warnings
        ],
    )


# ---------------------------------------------------------------------------
# 便捷函数：从 BlurScore / CornerSkewScore / OnnxClassifyResult 直接聚合
# ---------------------------------------------------------------------------


def aggregate_from_objects(
    *,
    blur: Optional[Any] = None,
    corner_skew: Optional[Any] = None,
    onnx: Optional[Any] = None,
    rules: Optional[Dict[str, Any]] = None,
    rules_path: Optional[str | Path] = None,
) -> VerdictResult:
    """从 phase 4 各 task 的 dataclass 直接聚 合（接口更顺手）。

    blur
        ``BlurScore``（task 5）；使用 ``.quality_score_blur``。
    corner_skew
        ``CornerSkewScore``（task 6）；使用 ``.quality_score_corner`` / ``.quality_score_skew``。
    onnx
        ``OnnxClassifyResult``（task 7）；使用 ``.onnx_class_idx``。
    """
    blur_s = getattr(blur, "quality_score_blur", None) if blur is not None else None
    corner_s = (
        getattr(corner_skew, "quality_score_corner", None) if corner_skew is not None else None
    )
    skew_s = (
        getattr(corner_skew, "quality_score_skew", None) if corner_skew is not None else None
    )
    onnx_idx = getattr(onnx, "onnx_class_idx", None) if onnx is not None else None
    return aggregate_verdict(
        blur_score=blur_s,
        corner_score=corner_s,
        skew_score=skew_s,
        onnx_class_idx=onnx_idx,
        rules=rules,
        rules_path=rules_path,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_eval(argv: Optional[Sequence[str]] = None) -> int:
    """``flipwarden eval <tiff_path> --rules <rule_id_or_path>`` 调试 CLI。"""
    import argparse

    from PIL import Image  # local import to keep module lightweight

    parser = argparse.ArgumentParser(
        description="对单张 TIFF 跑「模糊+缺角+错位+ONNX」4 路评分 + verdict 聚合",
    )
    parser.add_argument("tiff_path", help="TIFF 文件路径")
    parser.add_argument(
        "--rules",
        default=None,
        help="规则 YAML 路径；缺省走 DEFAULT_RULES / rules/config.yaml",
    )
    parser.add_argument(
        "--onnx-model",
        default=None,
        help="ONNX 模型路径（默认 mock fallback）",
    )
    parser.add_argument(
        "--anchor",
        default=None,
        help="锚定后端名（worm / mock_tsa / rfc3161 / judicial / mock）；"
        "覆盖 rules/config.yaml 的 ledger.anchor_backend 默认值；"
        "非法 / 缺省 → force='mock'（task 33 深化）",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    p = Path(args.tiff_path)
    if not p.exists():
        print(f"FILE_NOT_FOUND: {p}")
        return 2

    # 1) 加载灰度数组
    try:
        with Image.open(p) as im:
            im = im.convert("L")
            arr = __import__("numpy").asarray(im, dtype="uint8")
    except Exception as e:
        print(f"DECODE_ERROR: {e}")
        return 3

    # 2) 跑三路标量评分（依赖缺失时 None）
    blur_score: Optional[float] = None
    corner_score: Optional[float] = None
    skew_score: Optional[float] = None
    onnx_class_idx: Optional[int] = None

    try:
        from .blur import score_blur as _score_blur

        r = _score_blur(arr)
        blur_score = r.quality_score_blur if r else None
    except Exception as e:  # pragma: no cover - 评分库缺失
        print(f"# blur eval skipped: {e}")

    try:
        from .corner_skew import score_corner_skew as _score_cs

        r = _score_cs(arr)
        if r is not None:
            corner_score = r.quality_score_corner
            skew_score = r.quality_score_skew
    except Exception as e:  # pragma: no cover
        print(f"# corner/skew eval skipped: {e}")

    try:
        from .onnx_classifier import score_classifier as _score_onnx

        r = _score_onnx(arr, onnx_path=args.onnx_model)
        if r is not None:
            onnx_class_idx = r.onnx_class_idx
    except Exception as e:  # pragma: no cover
        print(f"# onnx eval skipped: {e}")

    # 3) 聚合 verdict
    rules_path = args.rules or "rules/config.yaml"
    verdict = aggregate_verdict(
        blur_score=blur_score,
        corner_score=corner_score,
        skew_score=skew_score,
        onnx_class_idx=onnx_class_idx,
        rules_path=rules_path,
    )

    if args.json:
        out = verdict.to_dict()
        # task 33 深化：附 anchor 后端选择（CLI 视角）
        from ..ledger.anchor_cli import force_default_anchor

        out["anchor"] = {
            "cli_arg": args.anchor,
            "resolved": force_default_anchor(args.anchor),
            "force_default": "mock",
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        v = verdict.verdict.upper()
        from ..ledger.anchor_cli import force_default_anchor

        anchor_resolved = force_default_anchor(args.anchor)
        print(
            f"[{v}] rule_version={verdict.rule_version_id} "
            f"blur={verdict.blur_score} corner={verdict.corner_score} "
            f"skew={verdict.skew_score} onnx={verdict.onnx_class_label}"
        )
        print(
            f"# anchor backend: cli_arg={args.anchor!r} → resolved={anchor_resolved}"
            f" (force='mock' 默认值兜底)"
        )
        for d in verdict.decisions:
            print(f"  - {d.metric}: {d.decision} ({d.reason})")
        if verdict.block_reshoot:
            print("  >> 强制翻拍员重新翻拍 (block_reshoot=True)")
        elif verdict.dashboard_alert:
            print("  >> 大屏灰度报警 (warn)")
        else:
            print("  >> 通过 (pass)")
    return 0


def _cli_rules_show(argv: Optional[Sequence[str]] = None) -> int:
    """``flipwarden rules show`` 打印当前默认/指定规则。"""
    import argparse

    parser = argparse.ArgumentParser(description="打印当前规则阈值")
    parser.add_argument("--rules", default="rules/config.yaml")
    args = parser.parse_args(argv)

    rules = load_rules(args.rules)
    print(json.dumps(rules, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "VERDICT_PASS",
    "VERDICT_WARN",
    "VERDICT_FAIL",
    "VERDICT_UNKNOWN",
    "VERDICT_ORDER",
    "ONNX_CLASS_HARD_DECISION",
    "DEFAULT_RULES",
    "MetricDecision",
    "VerdictResult",
    "load_rules",
    "aggregate_verdict",
    "aggregate_from_objects",
    "_cli_eval",
    "_cli_rules_show",
]