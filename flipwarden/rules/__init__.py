"""Rules submodule (Phase 4 · task 8 scaffold + task 12/35 full version + task 36/37 governance).

Task 12 (本轮) 落地：
- rules/config.py      完整 PyYAML 解析 + 字段类型校验
- rules/diff.py        RFC 6902 jsonpatch 风格字段级 diff
- rules/signoff.py     双签核事件（信息科 A + B）+ 写入 ledger

Task 35/36/37 会在此基础上深化：
- config 字段增加 drift 等级签名
- diff 支持 fixture 注入回归
- signoff 与 rules_version_registry 串联形成完整治理链

历史：
- task 8 落地了 rules/config.yaml + quality/verdict.py 的最小可用解；
  verdict.py 已重定向到 rules.config.load_rules / load_rules_doc 以复用校验。
"""
from __future__ import annotations

# 让上层用 ``from flipwarden.rules.config import load_rules_doc`` 等
from .config import (
    RULES_SCHEMA_VERSION,
    RulesConfigError,
    RulesDoc,
    RulesVersionRegistry,
    ThresholdEntry,
    _cli_rules_show,
    _cli_rules_validate,
    default_rules_doc,
    load_rules,
    load_rules_doc,
    load_rules_doc_or_default,
)
from .diff import (
    DRIFT_MAJOR,
    DRIFT_MINOR,
    DRIFT_PATCH,
    FieldChange,
    RulesDiffResult,
    _cli_rules_diff,
    diff_dicts,
    rules_diff,
)
from .signoff import (
    SignoffError,
    SignoffEvent,
    _cli_rules_signoff,
    build_signoff_event,
    list_signoff_events,
    write_signoff_to_ledger,
)

__all__ = [
    # config
    "RULES_SCHEMA_VERSION",
    "RulesConfigError",
    "RulesDoc",
    "RulesVersionRegistry",
    "ThresholdEntry",
    "default_rules_doc",
    "load_rules",
    "load_rules_doc",
    "load_rules_doc_or_default",
    "_cli_rules_show",
    "_cli_rules_validate",
    # diff
    "DRIFT_PATCH",
    "DRIFT_MINOR",
    "DRIFT_MAJOR",
    "FieldChange",
    "RulesDiffResult",
    "diff_dicts",
    "rules_diff",
    "_cli_rules_diff",
    # signoff
    "SignoffError",
    "SignoffEvent",
    "build_signoff_event",
    "list_signoff_events",
    "write_signoff_to_ledger",
    "_cli_rules_signoff",
]
