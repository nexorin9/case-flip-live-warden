"""rules/config.py 校验测试（task 12/35）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from flipwarden.rules.config import RulesConfigError, load_rules_doc, default_rules_doc


def test_default_rules_doc_is_valid():
    doc = default_rules_doc()
    assert doc.rule_version_id
    assert set(doc.thresholds.keys()) == {"blur", "corner", "skew", "onnx_class"}


def test_load_rejects_nonexistent(tmp_path: Path):
    with pytest.raises(RulesConfigError, match="规则文件不存在"):
        load_rules_doc(tmp_path / "nope.yaml")


def test_load_rejects_invalid_direction(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        """rule_version_id: "v1"
thresholds:
  blur:
    direction: banana      # 非法
    pass_at: 50.0
    warn_at: 30.0
    fail_at: 30.0
    weight: 1.0
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, pass_at: null, warn_at: null, fail_at: null, weight: 1.5, fail_labels: [1,2,3,4] }
""",
        encoding="utf-8",
    )
    with pytest.raises(RulesConfigError, match="direction"):
        load_rules_doc(p)


def test_load_rejects_high_good_inverted(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        """rule_version_id: "v1"
thresholds:
  blur:
    direction: high_good
    pass_at: 30.0
    warn_at: 70.0    # 越界：high_good 要求 pass_at >= warn_at
    fail_at: 30.0
    weight: 1.0
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, pass_at: null, warn_at: null, fail_at: null, weight: 1.5, fail_labels: [1,2,3,4] }
""",
        encoding="utf-8",
    )
    with pytest.raises(RulesConfigError, match="high_good"):
        load_rules_doc(p)


def test_load_validates_threshold_range(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        """rule_version_id: "v1"
thresholds:
  blur:
    direction: high_good
    pass_at: 200.0      # 越界 [0, 100]
    warn_at: 30.0
    fail_at: 30.0
    weight: 1.0
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, pass_at: null, warn_at: null, fail_at: null, weight: 1.5, fail_labels: [1,2,3,4] }
""",
        encoding="utf-8",
    )
    with pytest.raises(RulesConfigError, match="越界"):
        load_rules_doc(p)


def test_load_validates_categorical_requires_fail_labels(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        """rule_version_id: "v1"
thresholds:
  blur: { direction: high_good, pass_at: 70.0, warn_at: 40.0, fail_at: 40.0, weight: 1.0 }
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class:
    direction: categorical
    weight: 1.5
    # fail_labels 缺省应报错
""",
        encoding="utf-8",
    )
    with pytest.raises(RulesConfigError, match="fail_labels"):
        load_rules_doc(p)


def test_load_valid_yaml_succeeds(tmp_path: Path):
    p = tmp_path / "good.yaml"
    p.write_text(
        """rule_version_id: "k1"
rule_description: "测试"
thresholds:
  blur: { direction: high_good, pass_at: 70.0, warn_at: 40.0, fail_at: 40.0, weight: 1.0 }
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, weight: 1.5, fail_labels: [1,2,3,4] }
device_fingerprint_template:
  required_fields: [operator_id, device_fingerprint, captured_at]
onnx_model_path: null
""",
        encoding="utf-8",
    )
    doc = load_rules_doc(p)
    assert doc.rule_version_id == "k1"
    assert doc.thresholds["onnx_class"].direction == "categorical"
    assert doc.thresholds["onnx_class"].fail_labels == [1, 2, 3, 4]
