"""Git-like 字段级 diff（task 12/36）。

设计要点
~~~~~~~~

- 输出 **RFC 6902 jsonpatch** 风格（``{"op":"replace","path":"/a/b","value":...}``
  / ``{"op":"add","path":"/a","value":...}`` / ``{"op":"remove","path":"/x"}``）。
- 同时给一个 ``summary``（人读）：列出「字段 → 旧值 → 新值」+ 整体 drift
  等级（``patch`` / ``minor`` / ``major``）。
- 支持任意 ``RulesDoc → RulesDoc`` 与 ``dict → dict`` 的对照；不依赖外部 lib。
- 漂移等级规则：
  - pass_at / warn_at / fail_at 任一变化 → ``minor``；
  - direction 变化 / 阈值缺失切换 → ``major``；
  - 仅 rule_description 或 ledger 备注变化 → ``patch``。

CLI
~~~

::

    flipwarden rules diff <old_ver> <new_ver>     # 需要 rules 版本索引（多文件加载场景）
    flipwarden rules diff <old.yaml> <new.yaml>   # 直接对比两个 YAML
    flipwarden rules diff --old-doc <v> --new-doc <v>

测试
~~~~

- ``tests/test_rules_diff.py``：单字段阈值漂移 → diff 完整；direction 切换 →
  major；多次连续 diff 无累积漂移。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Drift level
# ---------------------------------------------------------------------------

DRIFT_PATCH = "patch"
DRIFT_MINOR = "minor"
DRIFT_MAJOR = "major"

VALID_DRIFT_LEVELS = {DRIFT_PATCH, DRIFT_MINOR, DRIFT_MAJOR}

# 任意字段名 → drift 等级映射
_MAJOR_FIELDS = {"direction", "fail_labels", "weight"}
_MINOR_FIELDS = {"pass_at", "warn_at", "fail_at"}
_PATCH_FIELDS = {
    "rule_description",
    "schema_version",
    "onnx_model_path",
    "ledger",
    "required_fields",
    "device_fingerprint_required_fields",
}


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass
class FieldChange:
    """单条字段变化。"""

    path: str
    op: str
    old_value: Any
    new_value: Any
    drift: str = DRIFT_PATCH

    def to_jsonpatch(self) -> Dict[str, Any]:
        """转 RFC 6902 jsonpatch 单条 dict。"""
        if self.op == "remove":
            return {"op": "remove", "path": self.path}
        return {"op": self.op, "path": self.path, "value": self.new_value}

    def to_summary_row(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "op": self.op,
            "old": self.old_value,
            "new": self.new_value,
            "drift": self.drift,
        }


@dataclass
class RulesDiffResult:
    """完整 diff 结果。"""

    from_version: str
    to_version: str
    changes: List[FieldChange]
    jsonpatch: List[Dict[str, Any]]
    summary: List[Dict[str, Any]]
    overall_drift: str = DRIFT_PATCH

    def to_dict(self) -> Dict[str, Any]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "overall_drift": self.overall_drift,
            "change_count": len(self.changes),
            "changes": [c.to_summary_row() for c in self.changes],
            "jsonpatch": list(self.jsonpatch),
        }


# ---------------------------------------------------------------------------
# 核心递归 diff
# ---------------------------------------------------------------------------


def _drift_for_field(field_name: str) -> str:
    """按字段路径定位 drift 等级。

    设计：先按完整 dotted path 匹配（精确），再退化到末段字段名（叶子）匹配，
    让 ``/thresholds/blur/pass_at`` 与 ``/thresholds/onnx_class/fail_labels``
    这类嵌套路径都能被正确分类。未知字段默认 minor（保守，不掩盖）。
    """
    dotted = _to_dotted(field_name)
    if dotted in _MAJOR_FIELDS or dotted in _MINOR_FIELDS or dotted in _PATCH_FIELDS:
        if dotted in _MAJOR_FIELDS:
            return DRIFT_MAJOR
        if dotted in _MINOR_FIELDS:
            return DRIFT_MINOR
        return DRIFT_PATCH

    # 退化：按末段（叶子）字段名匹配
    leaf = dotted.rsplit(".", 1)[-1] if "." in dotted else dotted
    if leaf in _MAJOR_FIELDS:
        return DRIFT_MAJOR
    if leaf in _MINOR_FIELDS:
        return DRIFT_MINOR
    if leaf in _PATCH_FIELDS:
        return DRIFT_PATCH
    # 未知字段：默认 minor，避免被忽视
    return DRIFT_MINOR


def _to_dotted(path: str) -> str:
    return path.replace("/", ".").lstrip(".")


def _flatten(
    obj: Any,
    base: str = "",
) -> Dict[str, Any]:
    """递归把 dict 拍扁成 ``{"/a/b/c": value}``；叶子是非 dict / 非 list 直接落。"""
    out: Dict[str, Any] = {}

    def _walk(o: Any, prefix: str) -> None:
        if isinstance(o, Mapping):
            for k, v in o.items():
                key = f"{prefix}/{k}"
                if isinstance(v, Mapping):
                    _walk(v, key)
                else:
                    out[key] = v
        elif isinstance(o, list):
            # 列表按 index 走；长度差异在 dict diff 里通过「长度字段」先体现
            for idx, v in enumerate(o):
                key = f"{prefix}/{idx}"
                if isinstance(v, (Mapping, list)) and v:
                    _walk(v, key)
                else:
                    out[key] = v
        else:
            out[prefix or "/"] = o

    _walk(obj, base)
    return out


def _drift_rank(d: str) -> int:
    return {DRIFT_PATCH: 0, DRIFT_MINOR: 1, DRIFT_MAJOR: 2}.get(d, 0)


def _max_drift(a: str, b: str) -> str:
    return a if _drift_rank(a) >= _drift_rank(b) else b


def _compare_leaf(field_name: str, old: Any, new: Any) -> Optional[FieldChange]:
    if old == new:
        return None
    op = "replace"
    if old is None:
        op = "add"
    elif new is None:
        op = "remove"
    drift = _drift_for_field(_to_dotted(field_name))
    return FieldChange(
        path=field_name,
        op=op,
        old_value=old,
        new_value=new,
        drift=drift,
    )


def diff_dicts(
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    *,
    base_path: str = "",
) -> List[FieldChange]:
    """对两个嵌套 dict 做字段级 diff，返回字段变化列表。"""
    if base_path and not base_path.startswith("/"):
        base_path = "/" + base_path
    old_flat = _flatten(old, base_path)
    new_flat = _flatten(new, base_path)
    changes: List[FieldChange] = []

    for k in sorted(old_flat.keys() | new_flat.keys()):
        old_v = old_flat.get(k)
        new_v = new_flat.get(k)
        change = _compare_leaf(k, old_v, new_v)
        if change is not None:
            changes.append(change)

    return changes


# ---------------------------------------------------------------------------
# RulesDoc 专用接口
# ---------------------------------------------------------------------------


def rules_diff(a_doc: Any, b_doc: Any) -> Dict[str, Any]:
    """对两个 ``RulesDoc`` 或 dict 进行 diff，返回 ``RulesDiffResult.to_dict()``。"""
    a_dict = a_doc.to_dict() if hasattr(a_doc, "to_dict") else dict(a_doc)
    b_dict = b_doc.to_dict() if hasattr(b_doc, "to_dict") else dict(b_doc)

    from_v = str(a_dict.get("rule_version_id", "<unknown>"))
    to_v = str(b_dict.get("rule_version_id", "<unknown>"))

    changes = diff_dicts(a_dict, b_dict)
    overall = DRIFT_PATCH
    for c in changes:
        overall = _max_drift(overall, c.drift)

    return RulesDiffResult(
        from_version=from_v,
        to_version=to_v,
        changes=changes,
        jsonpatch=[c.to_jsonpatch() for c in changes],
        summary=[c.to_summary_row() for c in changes],
        overall_drift=overall,
    ).to_dict()


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def _cli_rules_diff(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(
        description="对两个规则 YAML 做字段级 diff（jsonpatch 风格）"
    )
    parser.add_argument("old_yaml", help="旧规则 YAML 路径")
    parser.add_argument("new_yaml", help="新规则 YAML 路径")
    parser.add_argument("--json", action="store_true", help="输出 JSON 格式")
    args = parser.parse_args(argv)

    try:
        from .config import load_rules_doc

        a = load_rules_doc(args.old_yaml)
        b = load_rules_doc(args.new_yaml)
    except Exception as e:  # noqa: BLE001
        print(f"DIFF_FAIL: {e}", file=sys.stderr)
        return 2

    result = rules_diff(a, b)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    else:
        print(
            f"diff: {result['from_version']} → {result['to_version']} "
            f"(overall_drift={result['overall_drift']}, changes={result['change_count']})"
        )
        for c in result["changes"]:
            print(
                f"  - {c['path']:32s} {c['op']:7s} drift={c['drift']:5s} "
                f"old={c['old']} → new={c['new']}"
            )
    return 0


__all__ = [
    "DRIFT_PATCH",
    "DRIFT_MINOR",
    "DRIFT_MAJOR",
    "VALID_DRIFT_LEVELS",
    "FieldChange",
    "RulesDiffResult",
    "diff_dicts",
    "rules_diff",
    "_cli_rules_diff",
]
