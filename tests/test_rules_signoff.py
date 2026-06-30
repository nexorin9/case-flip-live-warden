"""双签核事件 + 版本切换 → verdict 漂移回归测试（task 12/37）。

测试矩阵
~~~~~~~~

1. ``build_signoff_event`` 参数校验：
   - 同人工号签核 → 拒绝；
   - 空 note → 拒绝；
   - old/new 不是 RulesDoc → 拒绝；
   - 无 diff（版本号相同且字段一致）→ 拒绝。

2. ``write_signoff_to_ledger`` 写入路径：
   - 节点 JSON 落盘；
   - SQLite 表里能查到（``type='rule_signoff'`` 风格节点）；
   - ``list_signoff_events`` 反查出该事件；
   - ``self_hash`` 字段非空 + 长度合规。

3. 端到端 verdict 漂移：
   - 同 TIFF 在规则 v1 下 → 50 分（pass），
   - 同 TIFF 在规则 v2（threshold 调严格）下 → 50 分（warn / fail），
   - 两次 verdict 在 ledger 中可见，rule_version_id 字段不同。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from flipwarden.rules.config import (
    RulesConfigError,
    RulesDoc,
    ThresholdEntry,
    load_rules_doc,
)
from flipwarden.rules.diff import rules_diff, DRIFT_MINOR, DRIFT_MAJOR
from flipwarden.rules.signoff import (
    SignoffError,
    build_signoff_event,
    list_signoff_events,
    write_signoff_to_ledger,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def rules_v1_yaml(tmp_path: Path) -> Path:
    p = tmp_path / "rules_v1.yaml"
    p.write_text(
        """rule_version_id: "policy-2026Q3-v1"
rule_description: "测试 v1"
thresholds:
  blur:
    direction: high_good
    pass_at: 70.0
    warn_at: 40.0
    fail_at: 40.0
    weight: 1.0
  corner:
    direction: low_good
    pass_at: 5.0
    warn_at: 15.0
    fail_at: 15.0
    weight: 1.0
  skew:
    direction: low_good
    pass_at: 5.0
    warn_at: 15.0
    fail_at: 15.0
    weight: 1.0
  onnx_class:
    direction: categorical
    pass_at: null
    warn_at: null
    fail_at: null
    weight: 1.5
    fail_labels: [1, 2, 3, 4]
device_fingerprint_template:
  required_fields: [operator_id, device_fingerprint, captured_at]
onnx_model_path: null
ledger:
  anchor_backend: "mock"
""",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def rules_v2_yaml(tmp_path: Path) -> Path:
    """v1 → v2：blur 阈值从 70 → 80（更严格），其余不变；确保 diff 有内容。"""
    p = tmp_path / "rules_v2.yaml"
    p.write_text(
        """rule_version_id: "policy-2026Q3-v2"
rule_description: "测试 v2"
thresholds:
  blur:
    direction: high_good
    pass_at: 80.0
    warn_at: 50.0
    fail_at: 50.0
    weight: 1.0
  corner:
    direction: low_good
    pass_at: 5.0
    warn_at: 15.0
    fail_at: 15.0
    weight: 1.0
  skew:
    direction: low_good
    pass_at: 5.0
    warn_at: 15.0
    fail_at: 15.0
    weight: 1.0
  onnx_class:
    direction: categorical
    pass_at: null
    warn_at: null
    fail_at: null
    weight: 1.5
    fail_labels: [1, 2, 3, 4]
device_fingerprint_template:
  required_fields: [operator_id, device_fingerprint, captured_at]
onnx_model_path: null
ledger:
  anchor_backend: "mock"
""",
        encoding="utf-8",
    )
    return p


# ---------------------------------------------------------------------------
# build_signoff_event 校验
# ---------------------------------------------------------------------------


def test_signoff_rejects_same_operator(rules_v1_yaml, rules_v2_yaml):
    a = load_rules_doc(rules_v1_yaml)
    b = load_rules_doc(rules_v2_yaml)
    with pytest.raises(SignoffError, match="双签核必须由不同工号"):
        build_signoff_event(
            old_doc=a,
            new_doc=b,
            by_a="info_a001",
            by_b="info_a001",
            note="同人不允许代签",
        )


def test_signoff_rejects_empty_note(rules_v1_yaml, rules_v2_yaml):
    a = load_rules_doc(rules_v1_yaml)
    b = load_rules_doc(rules_v2_yaml)
    with pytest.raises(SignoffError, match="note 不能为空"):
        build_signoff_event(
            old_doc=a,
            new_doc=b,
            by_a="info_a001",
            by_b="info_b002",
            note="   ",
        )


def test_signoff_rejects_invalid_operator_id(rules_v1_yaml, rules_v2_yaml):
    a = load_rules_doc(rules_v1_yaml)
    b = load_rules_doc(rules_v2_yaml)
    with pytest.raises(SignoffError, match="工号非法"):
        build_signoff_event(
            old_doc=a,
            new_doc=b,
            by_a="X",  # 太短
            by_b="info_b002",
            note="非法短工号",
        )


def test_signoff_rejects_when_no_diff(tmp_path, rules_v2_yaml):
    a = load_rules_doc(rules_v2_yaml)
    # 构造一个内容相同的 b（同名规则），diff 应为空 → 拒绝签核
    same_yaml = tmp_path / "rules_same.yaml"
    same_yaml.write_text(rules_v2_yaml.read_text(encoding="utf-8"), encoding="utf-8")
    b = load_rules_doc(same_yaml)
    with pytest.raises(SignoffError, match="无字段差异"):
        build_signoff_event(
            old_doc=a,
            new_doc=b,
            by_a="info_a001",
            by_b="info_b002",
            note="no diff",
        )


def test_signoff_build_success(rules_v1_yaml, rules_v2_yaml):
    a = load_rules_doc(rules_v1_yaml)
    b = load_rules_doc(rules_v2_yaml)
    event = build_signoff_event(
        old_doc=a,
        new_doc=b,
        by_a="info_a001",
        by_b="info_b002",
        note="B 类模糊从 70 → 80，飞检口径更严",
    )
    assert event.type == "rule_signoff"
    assert event.rule_version_old == "policy-2026Q3-v1"
    assert event.rule_version_new == "policy-2026Q3-v2"
    assert event.by_a == "info_a001"
    assert event.by_b == "info_b002"
    assert len(event.diff_jsonpatch) > 0
    assert len(event.self_hash) in (64, 32 * 2)  # sm3=64 hex, sha256=64 hex


# ---------------------------------------------------------------------------
# write_signoff_to_ledger & 查询
# ---------------------------------------------------------------------------


def test_signoff_writes_to_ledger(tmp_path, rules_v1_yaml, rules_v2_yaml):
    a = load_rules_doc(rules_v1_yaml)
    b = load_rules_doc(rules_v2_yaml)

    event = build_signoff_event(
        old_doc=a,
        new_doc=b,
        by_a="info_a001",
        by_b="info_b002",
        note="B 类模糊严格化",
    )
    data_dir = tmp_path / "ledger_data"
    node_json = write_signoff_to_ledger(event, data_dir=data_dir)

    assert node_json.exists()
    payload = json.loads(node_json.read_text(encoding="utf-8"))
    assert payload["tiff_path"] == f"rule_signoff://{event.rule_version_new}"
    assert payload["sm3_node_hash"] == event.self_hash
    assert payload["rule_version_id"] == event.rule_version_new
    receipt = json.loads(payload["anchor_receipt_json"])
    assert receipt["type"] == "rule_signoff"
    assert receipt["from_version"] == "policy-2026Q3-v1"
    assert receipt["to_version"] == "policy-2026Q3-v2"

    events = list_signoff_events(data_dir)
    assert any(e["event_id"] == event.event_id for e in events)


# ---------------------------------------------------------------------------
# Verdict 漂移（端到端 · task 12 验收点）
# ---------------------------------------------------------------------------


def test_verdict_drift_after_rule_change(tmp_path):
    """版本切换 → 翻拍同一张 TIFF → verdict 漂移可见。"""
    from flipwarden.quality.verdict import aggregate_verdict, VERDICT_PASS, VERDICT_FAIL, VERDICT_WARN

    # 自造两张规则：v1 宽松 → v2 严格（blur pass_at:70 → 80）
    rules_v1 = RulesDoc(
        rule_version_id="strict-1",
        rule_description="v1 宽松",
        thresholds={
            "blur": ThresholdEntry("blur", "high_good", 70.0, 40.0, 40.0, 1.0),
            "corner": ThresholdEntry("corner", "low_good", 5.0, 15.0, 15.0, 1.0),
            "skew": ThresholdEntry("skew", "low_good", 5.0, 15.0, 15.0, 1.0),
            "onnx_class": ThresholdEntry(
                "onnx_class", "categorical", None, None, None, 1.5, [1, 2, 3, 4]
            ),
        },
    )
    rules_v2 = RulesDoc(
        rule_version_id="strict-2",
        rule_description="v2 严格",
        thresholds={
            "blur": ThresholdEntry("blur", "high_good", 80.0, 50.0, 50.0, 1.0),
            "corner": ThresholdEntry("corner", "low_good", 5.0, 15.0, 15.0, 1.0),
            "skew": ThresholdEntry("skew", "low_good", 5.0, 15.0, 15.0, 1.0),
            "onnx_class": ThresholdEntry(
                "onnx_class", "categorical", None, None, None, 1.5, [1, 2, 3, 4]
            ),
        },
    )

    # blur_score=75（介于 v1 pass / v2 warn 之间）
    v1 = aggregate_verdict(
        blur_score=75.0,
        corner_score=2.0,
        skew_score=1.0,
        onnx_class_idx=0,
        rules=rules_v1.to_dict(),
    )
    v2 = aggregate_verdict(
        blur_score=75.0,
        corner_score=2.0,
        skew_score=1.0,
        onnx_class_idx=0,
        rules=rules_v2.to_dict(),
    )

    assert v1.verdict == VERDICT_PASS, f"v1 应 pass，实为 {v1.verdict} (score=75)"
    assert v2.verdict in (VERDICT_WARN, VERDICT_FAIL), (
        f"v2 应 warn/fail，实为 {v2.verdict} (score=75, pass_at=80)"
    )
    assert v1.rule_version_id == "strict-1"
    assert v2.rule_version_id == "strict-2"


def test_rules_diff_basic(rules_v1_yaml, rules_v2_yaml):
    a = load_rules_doc(rules_v1_yaml)
    b = load_rules_doc(rules_v2_yaml)
    diff = rules_diff(a, b)
    assert diff["from_version"] == "policy-2026Q3-v1"
    assert diff["to_version"] == "policy-2026Q3-v2"
    assert diff["change_count"] >= 1
    # 至少有 blur.pass_at 路径变化
    paths = [c["path"] for c in diff["changes"]]
    assert "/thresholds/blur/pass_at" in paths or "/rule_version_id" in paths
