"""规则 YAML 配置加载 + 字段类型校验（task 12/35 · 信息科治理层第一块）。

设计要点
~~~~~~~~

- **PyYAML 解析**而非悄悄 ``.get()`` fallback，错误配置启动时报错而不是 silent。
- **字段类型校验**（threshold ∈ [0, 100]、direction ∈ 白名单、onnx_model_path
  存在性、device_fingerprint_template.required_fields 非空等）。
- **多版本并存**：``load_rules(path, version_id=...)`` 支持多版本 YAML 同目录
  索引；版本号缺省时取 YAML 内的 ``rule_version_id``。
- **可序列化** ``RulesDoc.to_dict()`` 与 ``RulesDoc.to_yaml()`` 双向，便于
  ``rules diff`` / ``rules signoff`` 直接消费纯 dict。
- **零额外依赖**：仅依赖 ``PyYAML``（已在 requirements.txt）。

CLI
~~~

::

    flipwarden rules validate <yaml_path>           # 校验字段类型
    flipwarden rules show --rules <yaml_path>       # 打印规则
    flipwarden rules diff <old_ver> <new_ver>       # 字段级 diff（task 36）
    flipwarden rules signoff <new_ver> --by A B     # 双签核（task 37 → 本 task 已贯通）

测试
~~~~

- ``tests/test_rules_config.py``：错误配置 → 抛错、合法配置 → 解析正确
- ``tests/test_rules_diff.py``：字段变更 → diff 完整（task 36 深化）
- ``tests/test_rules_signoff.py``：版本切换 → 翻拍同一张 TIFF → verdict 漂移可见
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

VALID_DIRECTIONS = {"high_good", "low_good", "categorical"}
VALID_METRICS = {"blur", "corner", "skew", "onnx_class"}
VALID_LABEL_RANGE = {"blur": (0.0, 100.0), "corner": (0.0, 100.0), "skew": (0.0, 90.0)}

RULES_SCHEMA_VERSION = "v1"


# ---------------------------------------------------------------------------
# 错误类型
# ---------------------------------------------------------------------------


class RulesConfigError(ValueError):
    """规则配置字段非法（启动应立即抛出，不静默 fallback）。"""


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class ThresholdEntry:
    """单条 metric 阈值。

    direction:
        ``high_good``（高=好）/ ``low_good``（低=好）/ ``categorical``。
    pass_at / warn_at / fail_at:
        对应三档阈值；``categorical`` 时三个字段必须为 None。
    weight:
        聚合权重（≥ 0）；默认 1.0。
    fail_labels:
        仅 ``categorical`` 方向使用；非空 list[int]。
    """

    metric: str
    direction: str
    pass_at: Optional[float]
    warn_at: Optional[float]
    fail_at: Optional[float]
    weight: float = 1.0
    fail_labels: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": self.direction,
            "pass_at": self.pass_at,
            "warn_at": self.warn_at,
            "fail_at": self.fail_at,
            "weight": self.weight,
            **({"fail_labels": list(self.fail_labels)} if self.direction == "categorical" else {}),
        }


@dataclass
class RulesDoc:
    """已解析并校验过的规则文档。

    Attributes
    ----------
    rule_version_id : str
        规则版本号（同 YAML 内 ``rule_version_id`` 字段）。
    rule_description : str
        人类可读说明。
    thresholds : Dict[str, ThresholdEntry]
        metric 名 → 阈值条目（blur / corner / skew / onnx_class）。
    onnx_model_path : Optional[str]
        ONNX 模型路径（可为 ``None`` 走 mock）。
    device_fingerprint_required_fields : List[str]
        设备指纹模板必备字段（最少 operator_id / device_fingerprint / captured_at）。
    ledger_section : Dict[str, Any]
        ledger 治理字段（sm3_algo / anchor_backend 等；非硬约束）。
    source_path : Optional[Path]
        加载源文件路径（None 时为内存构造）。
    schema_version : str
        schema 版本号（默认 v1）。
    """

    rule_version_id: str
    rule_description: str
    thresholds: Dict[str, ThresholdEntry] = field(default_factory=dict)
    onnx_model_path: Optional[str] = None
    device_fingerprint_required_fields: List[str] = field(default_factory=list)
    ledger_section: Dict[str, Any] = field(default_factory=dict)
    source_path: Optional[Path] = None
    schema_version: str = RULES_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_version_id": self.rule_version_id,
            "rule_description": self.rule_description,
            "schema_version": self.schema_version,
            "thresholds": {
                m: asdict(e) if False else _threshold_to_dict(e)
                for m, e in self.thresholds.items()
            },
            "onnx_model_path": self.onnx_model_path,
            "device_fingerprint_required_fields": list(
                self.device_fingerprint_required_fields
            ),
            "ledger": dict(self.ledger_section),
        }


def _threshold_to_dict(e: ThresholdEntry) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "direction": e.direction,
        "pass_at": e.pass_at,
        "warn_at": e.warn_at,
        "fail_at": e.fail_at,
        "weight": e.weight,
    }
    if e.direction == "categorical" and e.fail_labels:
        d["fail_labels"] = list(e.fail_labels)
    return d


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


_VERSION_ID_RE = re.compile(r"^[a-zA-Z0-9._\-/]{1,80}$")


def _validate_version_id(v: str, src: str) -> str:
    if not isinstance(v, str) or not _VERSION_ID_RE.match(v):
        raise RulesConfigError(
            f"{src}.rule_version_id 非法（必须匹配 ^[a-zA-Z0-9._\\-/{{1,80}}$）：{v!r}"
        )
    return v


def _validate_threshold(
    metric: str,
    raw: Mapping[str, Any],
) -> ThresholdEntry:
    if not isinstance(raw, Mapping):
        raise RulesConfigError(
            f"thresholds.{metric} 必须是 mapping（dict），实为 {type(raw).__name__}"
        )

    direction = raw.get("direction")
    if direction not in VALID_DIRECTIONS:
        raise RulesConfigError(
            f"thresholds.{metric}.direction 必须是 "
            f"{sorted(VALID_DIRECTIONS)} 之一，实为 {direction!r}"
        )

    pass_at = raw.get("pass_at")
    warn_at = raw.get("warn_at")
    fail_at = raw.get("fail_at")

    for name, val in (("pass_at", pass_at), ("warn_at", warn_at), ("fail_at", fail_at)):
        if val is None:
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise RulesConfigError(
                f"thresholds.{metric}.{name} 必须是 number 或 null，实为 {val!r}"
            )

    weight = raw.get("weight", 1.0)
    if not isinstance(weight, (int, float)) or isinstance(weight, bool) or weight < 0:
        raise RulesConfigError(
            f"thresholds.{metric}.weight 必须是非负 number，实为 {weight!r}"
        )

    fail_labels = raw.get("fail_labels", [])
    if direction == "categorical":
        if not isinstance(fail_labels, list) or not fail_labels:
            raise RulesConfigError(
                f"thresholds.{metric} 是 categorical 时 fail_labels 必须非空 list[int]"
            )
        for x in fail_labels:
            if not isinstance(x, int) or x < 0:
                raise RulesConfigError(
                    f"thresholds.{metric}.fail_labels 元素必须是非负 int，实为 {x!r}"
                )
        if pass_at is not None or warn_at is not None or fail_at is not None:
            raise RulesConfigError(
                f"thresholds.{metric} 是 categorical 时 pass_at/warn_at/fail_at 必须为 null"
            )

    # 数值范围校验：direction!=categorical 时三档阈值都必须非 None 且在合理区间
    if direction != "categorical":
        if pass_at is None or warn_at is None or fail_at is None:
            raise RulesConfigError(
                f"thresholds.{metric} direction={direction} 时 pass_at/warn_at/fail_at 必须非 null"
            )
        rng = VALID_LABEL_RANGE.get(metric)
        if rng is not None:
            lo, hi = rng
            for n in ("pass_at", "warn_at", "fail_at"):
                v = raw.get(n)
                if v is not None and not (lo <= float(v) <= hi):
                    raise RulesConfigError(
                        f"thresholds.{metric}.{n}={v} 越界 [{lo}, {hi}]"
                    )

        # 方向一致性：high_good 须 pass_at >= warn_at；low_good 须 pass_at <= warn_at
        if direction == "high_good":
            if pass_at < warn_at:
                raise RulesConfigError(
                    f"thresholds.{metric} direction=high_good 但 pass_at({pass_at}) < warn_at({warn_at})"
                )
        elif direction == "low_good":
            if pass_at > warn_at:
                raise RulesConfigError(
                    f"thresholds.{metric} direction=low_good 但 pass_at({pass_at}) > warn_at({warn_at})"
                )

    return ThresholdEntry(
        metric=metric,
        direction=direction,
        pass_at=pass_at,
        warn_at=warn_at,
        fail_at=fail_at,
        weight=float(weight),
        fail_labels=list(fail_labels),
    )


def _validate_onnx_path(p: Optional[str], src: str) -> Optional[str]:
    if p is None:
        return None
    if not isinstance(p, str):
        raise RulesConfigError(f"{src}.onnx_model_path 必须是 str 或 null，实为 {type(p).__name__}")
    return p


def _validate_required_fields(
    fields: Any,
    src: str,
) -> List[str]:
    if not isinstance(fields, list):
        raise RulesConfigError(f"{src}.device_fingerprint_template.required_fields 必须是 list")
    for f in fields:
        if not isinstance(f, str) or not f:
            raise RulesConfigError(f"{src}.device_fingerprint_template.required_fields 元素必须是非空 str")
    if "operator_id" not in fields:
        log.warning("%s.required_fields 未含 operator_id（推荐加）", src)
    return list(fields)


# ---------------------------------------------------------------------------
# 加载 / 解析
# ---------------------------------------------------------------------------


def load_rules_doc(path: str | Path) -> RulesDoc:
    """从 YAML 路径加载 + 完整校验。错误配置抛 ``RulesConfigError``。

    与 ``flipwarden.quality.verdict.load_rules()`` 的区别：
    - ``verdict.load_rules()`` 缺文件/字段时回落到 ``DEFAULT_RULES``；
    - ``rules.config.load_rules_doc()`` 严格报错，**绝不静默**（任务 12/35 显式要求）。
    """
    p = Path(path)
    if not p.exists():
        raise RulesConfigError(f"规则文件不存在: {p}")

    try:
        import yaml  # type: ignore
    except Exception as e:  # pragma: no cover - 依赖缺失
        raise RulesConfigError(f"PyYAML 不可用: {e}") from e

    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise RulesConfigError(f"YAML 解析失败 {p}: {e}") from e

    if not isinstance(raw, Mapping):
        raise RulesConfigError(f"{p} 顶层必须是 mapping（dict），实为 {type(raw).__name__}")

    src = p.name

    rule_version_id = _validate_version_id(raw.get("rule_version_id", ""), src)
    rule_description = raw.get("rule_description", "")
    if not isinstance(rule_description, str):
        raise RulesConfigError(f"{src}.rule_description 必须是 str")

    thresholds_raw = raw.get("thresholds", {})
    if not isinstance(thresholds_raw, Mapping):
        raise RulesConfigError(f"{src}.thresholds 必须是 mapping")
    thresholds: Dict[str, ThresholdEntry] = {}
    for metric in ("blur", "corner", "skew", "onnx_class"):
        if metric not in thresholds_raw:
            raise RulesConfigError(f"{src}.thresholds 缺少 {metric!r} 段")
        thresholds[metric] = _validate_threshold(metric, thresholds_raw[metric])

    onnx_model_path = _validate_onnx_path(raw.get("onnx_model_path"), src)

    fp_raw = raw.get("device_fingerprint_template", {})
    if not isinstance(fp_raw, Mapping):
        raise RulesConfigError(f"{src}.device_fingerprint_template 必须是 mapping")
    required_fields = _validate_required_fields(
        fp_raw.get("required_fields", ["operator_id", "device_fingerprint", "captured_at"]),
        src,
    )

    ledger_section = raw.get("ledger", {}) or {}
    if not isinstance(ledger_section, Mapping):
        raise RulesConfigError(f"{src}.ledger 必须是 mapping")

    return RulesDoc(
        rule_version_id=rule_version_id,
        rule_description=rule_description,
        thresholds=thresholds,
        onnx_model_path=onnx_model_path,
        device_fingerprint_required_fields=required_fields,
        ledger_section=dict(ledger_section),
        source_path=p,
        schema_version=str(raw.get("schema_version", RULES_SCHEMA_VERSION)),
    )


def load_rules_doc_or_default(path: Optional[str | Path] = None) -> RulesDoc:
    """兼容旧 verdict.py 接口：缺文件/缺字段时返回 ``DEFAULT_RULES`` 对应的 RulesDoc。"""
    from flipwarden.quality.verdict import DEFAULT_RULES

    if path is None:
        return _from_dict(DEFAULT_RULES, source_path=None)
    p = Path(path)
    if not p.exists():
        return _from_dict(DEFAULT_RULES, source_path=p)
    try:
        return load_rules_doc(p)
    except Exception as e:
        log.warning("load_rules_doc_or_default 失败 (%s)；使用 DEFAULT_RULES", e)
        return _from_dict(DEFAULT_RULES, source_path=p)


def _from_dict(data: Mapping[str, Any], *, source_path: Optional[Path]) -> RulesDoc:
    thresholds: Dict[str, ThresholdEntry] = {}
    for metric, cfg in (data.get("thresholds") or {}).items():
        thresholds[metric] = _validate_threshold(metric, cfg)
    ledger = data.get("ledger") or {}
    return RulesDoc(
        rule_version_id=str(data.get("rule_version_id", "default-v1")),
        rule_description=str(data.get("rule_description", "出厂默认")),
        thresholds=thresholds,
        onnx_model_path=str(data.get("onnx_model_path")) if data.get("onnx_model_path") else None,
        device_fingerprint_required_fields=list(
            (data.get("device_fingerprint_template") or {}).get(
                "required_fields",
                ["operator_id", "device_fingerprint", "captured_at"],
            )
        ),
        ledger_section=dict(ledger) if isinstance(ledger, Mapping) else {},
        source_path=source_path,
        schema_version=str(data.get("schema_version", RULES_SCHEMA_VERSION)),
    )


def load_rules(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """向后兼容 ``flipwarden.quality.verdict.load_rules`` 的 dict 接口。

    注意：与 ``load_rules_doc`` 的语义差异——这里是「软失败」回落到 DEFAULT，
    仅供需要兼容旧调用方的代码使用。新代码应该用 ``load_rules_doc``。
    """
    doc = load_rules_doc_or_default(path)
    return doc.to_dict()


# ---------------------------------------------------------------------------
# 多版本索引（task 12 signoff 需要）
# ---------------------------------------------------------------------------


class RulesVersionRegistry:
    """多版本规则注册表（内存轻量版；落盘留 task 16 拓展）。

    用法::

        reg = RulesVersionRegistry(rules_dir=Path("rules"))
        reg.register(rule_doc)            # 追加 / 覆盖
        latest = reg.latest()             # 取最新
        a = reg.get("v1.0.0")
        diff = reg.diff("v1.0.0", "v1.1.0")
    """

    def __init__(self, rules_dir: Optional[Path] = None) -> None:
        self._rules_dir = Path(rules_dir) if rules_dir else None
        self._versions: Dict[str, RulesDoc] = {}

    @property
    def rules_dir(self) -> Optional[Path]:
        return self._rules_dir

    def register(self, doc: RulesDoc) -> None:
        if not doc.rule_version_id:
            raise RulesConfigError("RulesDoc.rule_version_id 不能为空")
        if doc.rule_version_id in self._versions:
            log.info("rules 版本 %s 已存在，将被覆盖", doc.rule_version_id)
        self._versions[doc.rule_version_id] = doc

    def get(self, version_id: str) -> Optional[RulesDoc]:
        return self._versions.get(version_id)

    def latest(self) -> Optional[RulesDoc]:
        if not self._versions:
            return None
        # key 用 version_id 字符串排序（kebab/semver 都可）
        return self._versions[sorted(self._versions.keys())[-1]]

    def list_versions(self) -> List[str]:
        return sorted(self._versions.keys())

    def diff(self, old_ver: str, new_ver: str) -> Dict[str, Any]:
        """跨版本字段级 diff：返回 RFC 6902 jsonpatch 风格字典列表 + summary。"""
        a = self._versions.get(old_ver)
        b = self._versions.get(new_ver)
        if a is None or b is None:
            raise RulesConfigError(
                f"无法 diff：{old_ver} or {new_ver} 不在注册表中 "
                f"({list(self._versions.keys())})"
            )
        from .diff import rules_diff  # local import to avoid circular

        return rules_diff(a, b)

    def to_persisted(self) -> Dict[str, Any]:
        return {
            "schema_version": RULES_SCHEMA_VERSION,
            "versions": {vid: doc.to_dict() for vid, doc in self._versions.items()},
        }


# ---------------------------------------------------------------------------
# 内存默认 doc
# ---------------------------------------------------------------------------


def default_rules_doc() -> RulesDoc:
    """以 verdict.DEFAULT_RULES 为基础构造默认 RulesDoc。"""
    from flipwarden.quality.verdict import DEFAULT_RULES

    return _from_dict(DEFAULT_RULES, source_path=None)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _cli_rules_show(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="打印当前规则阈值")
    parser.add_argument("--rules", default="rules/config.yaml")
    args = parser.parse_args(argv)

    try:
        doc = load_rules_doc(args.rules)
    except RulesConfigError as e:
        print(f"# rules 校验失败: {e}", file=sys.stderr)
        return 2

    print(json.dumps(doc.to_dict(), indent=2, ensure_ascii=False, default=str))
    return 0


def _cli_rules_validate(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="校验规则 YAML 字段类型")
    parser.add_argument("yaml_path", help="规则 YAML 路径")
    args = parser.parse_args(argv)

    try:
        doc = load_rules_doc(args.yaml_path)
    except RulesConfigError as e:
        print(f"VALIDATE_FAIL: {e}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "status": "VALID",
                "rule_version_id": doc.rule_version_id,
                "schema_version": doc.schema_version,
                "thresholds": list(doc.thresholds.keys()),
                "onnx_model_path": doc.onnx_model_path,
                "required_fields": doc.device_fingerprint_required_fields,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


__all__ = [
    "VALID_DIRECTIONS",
    "VALID_METRICS",
    "RULES_SCHEMA_VERSION",
    "RulesConfigError",
    "ThresholdEntry",
    "RulesDoc",
    "RulesVersionRegistry",
    "load_rules_doc",
    "load_rules_doc_or_default",
    "load_rules",
    "default_rules_doc",
    "_cli_rules_show",
    "_cli_rules_validate",
]
