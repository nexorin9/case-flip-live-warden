"""Git-like 字段级 diff · RFC 6902 jsonpatch 风格（task 36）。

测试矩阵
~~~~~~~~

1. **单字段阈值漂移**（任务示例）：blur.pass_at 60 → 50
   - diff 捕获该字段变化
   - jsonpatch 输出 ``{"op":"replace","path":"/thresholds/blur/pass_at","value":50.0}``
   - drift 等级 = ``minor``（pass_at/warn_at/fail_at ∈ _MINOR_FIELDS）

2. **多字段同时改**
   - 阈值 + description + fail_labels 同时改 → diff 全部捕获
   - 任意字段遗漏即 fail

3. **drift 等级语义**
   - ``patch``：rule_description / schema_version / onnx_model_path / ledger 字段
   - ``minor``：pass_at / warn_at / fail_at
   - ``major``：direction / fail_labels / weight
   - 整体 ``overall_drift`` 取所有变更中漂移最严重的等级

4. **jsonpatch 格式契约**
   - RFC 6902 字典结构 ``{op, path, [value]}``
   - 删除字段 → ``{"op":"remove","path":"/xxx"}``
   - 新增字段 → ``{"op":"add","path":"/xxx","value":...}``
   - 替换字段 → ``{"op":"replace","path":"/xxx","value":...}``

5. **CLI 入口**
   - ``flipwarden rules diff <old_yaml> <new_yaml>`` 跑通
   - ``--json`` 输出完整 jsonpatch dict 列表
   - 失败（路径不存在 / YAML 非法）→ exit 2 + stderr 报错

6. **入 ledger（与 task 12/37 衔接）**
   - 签核事件包含 diff_jsonpatch 写入 ledger 节点
   - ``rule_signoff://<new_version>`` 节点可被 ``list_signoff_events`` 反查
   - 反查节点 ``anchor_receipt_json.diff_jsonpatch`` 等于 ``rules_diff`` 产出

7. **漂移等级边界**
   - 同字段同值 → 0 changes / overall_drift='patch'
   - 阈值漂移 + direction 漂移 → overall_drift='major'（取 max）
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from flipwarden.rules.config import (
    RulesDoc,
    ThresholdEntry,
    default_rules_doc,
    load_rules_doc,
)
from flipwarden.rules.diff import (
    DRIFT_MAJOR,
    DRIFT_MINOR,
    DRIFT_PATCH,
    FieldChange,
    RulesDiffResult,
    diff_dicts,
    rules_diff,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def base_rules_doc() -> RulesDoc:
    """基准规则：blur.pass_at=60 + corner.pass_at=5 + onnx fail_labels=[1,2,3,4]。"""
    return RulesDoc(
        rule_version_id="base-v1",
        rule_description="基准",
        thresholds={
            "blur": ThresholdEntry("blur", "high_good", 60.0, 30.0, 30.0, 1.0),
            "corner": ThresholdEntry("corner", "low_good", 5.0, 15.0, 15.0, 1.0),
            "skew": ThresholdEntry("skew", "low_good", 5.0, 15.0, 15.0, 1.0),
            "onnx_class": ThresholdEntry(
                "onnx_class", "categorical", None, None, None, 1.5, [1, 2, 3, 4]
            ),
        },
    )


@pytest.fixture
def rules_yaml_blur_60(tmp_path: Path) -> Path:
    """blur.pass_at=60 的 YAML（任务示例：60 → 50 漂移）。

    rule_description 与 rules_yaml_blur_50 共享；rule_version_id 不同以
    跟踪 from/to；其它字段全一致；唯一真实漂移 = /thresholds/blur/pass_at。
    """
    p = tmp_path / "rules_blur_60.yaml"
    p.write_text(
        """rule_version_id: "blur-policy-v1"
rule_description: "blur pass_at 漂移测试"
thresholds:
  blur:
    direction: high_good
    pass_at: 60.0
    warn_at: 30.0
    fail_at: 30.0
    weight: 1.0
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, weight: 1.5, fail_labels: [1,2,3,4] }
""",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def rules_yaml_blur_50(tmp_path: Path) -> Path:
    """blur.pass_at=50 的 YAML（任务示例终点）。"""
    p = tmp_path / "rules_blur_50.yaml"
    p.write_text(
        """rule_version_id: "blur-policy-v2"
rule_description: "blur pass_at 漂移测试"
thresholds:
  blur:
    direction: high_good
    pass_at: 50.0
    warn_at: 30.0
    fail_at: 30.0
    weight: 1.0
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, weight: 1.5, fail_labels: [1,2,3,4] }
""",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def rules_yaml_multi(tmp_path: Path) -> Path:
    """多字段同时改：version + description + blur.pass_at + onnx.fail_labels + weight。"""
    p = tmp_path / "rules_multi.yaml"
    p.write_text(
        """rule_version_id: "multi-v3"
rule_description: "多字段同时改 + onnx fail_labels 缩窄"
thresholds:
  blur:
    direction: high_good
    pass_at: 50.0
    warn_at: 25.0
    fail_at: 25.0
    weight: 0.8
  corner: { direction: low_good, pass_at: 4.0, warn_at: 12.0, fail_at: 12.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, weight: 1.5, fail_labels: [1,2,4] }
""",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def rules_yaml_base_for_multi(tmp_path: Path) -> Path:
    p = tmp_path / "rules_multi_base.yaml"
    p.write_text(
        """rule_version_id: "multi-v2"
rule_description: "多字段同时改 base"
thresholds:
  blur:
    direction: high_good
    pass_at: 60.0
    warn_at: 30.0
    fail_at: 30.0
    weight: 1.0
  corner: { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  skew:   { direction: low_good, pass_at: 5.0, warn_at: 15.0, fail_at: 15.0, weight: 1.0 }
  onnx_class: { direction: categorical, weight: 1.5, fail_labels: [1,2,3,4] }
""",
        encoding="utf-8",
    )
    return p


# ---------------------------------------------------------------------------
# 1. 单字段阈值漂移（任务示例：60 → 50）
# ---------------------------------------------------------------------------


def test_diff_single_threshold_blur_60_to_50(rules_yaml_blur_60, rules_yaml_blur_50):
    """任务示例：blur.pass_at 60 → 50 改一字段 → diff 正确。"""
    a = load_rules_doc(rules_yaml_blur_60)
    b = load_rules_doc(rules_yaml_blur_50)

    result = rules_diff(a, b)

    # 整体字段：from/to version 必须对得上
    assert result["from_version"] == "blur-policy-v1"
    assert result["to_version"] == "blur-policy-v2"

    # 阈值变化必含；rule_version_id 也变（视为 patch，整体仍 minor）
    paths = {c["path"] for c in result["changes"]}
    assert "/thresholds/blur/pass_at" in paths
    # rule_description 不变 → 不在 diff 里
    assert "/rule_description" not in paths

    # /thresholds/blur/pass_at 那条字段断言
    blur_change = next(c for c in result["changes"] if c["path"] == "/thresholds/blur/pass_at")
    assert blur_change["op"] == "replace"
    assert blur_change["old"] == 60.0
    assert blur_change["new"] == 50.0
    # pass_at 末段 ∈ _MINOR_FIELDS → minor
    assert blur_change["drift"] == DRIFT_MINOR

    # 整体漂移：含 1 minor + 1 patch(rule_version_id) → 取最大 = minor
    assert result["overall_drift"] == DRIFT_MINOR


def test_diff_single_threshold_jsonpatch_format(rules_yaml_blur_60, rules_yaml_blur_50):
    """RFC 6902 jsonpatch 格式契约。"""
    a = load_rules_doc(rules_yaml_blur_60)
    b = load_rules_doc(rules_yaml_blur_50)

    result = rules_diff(a, b)
    jsonpatch = result["jsonpatch"]

    # 至少含 blur.pass_at 这一条
    blur_patches = [p for p in jsonpatch if p.get("path") == "/thresholds/blur/pass_at"]
    assert len(blur_patches) == 1
    patch = blur_patches[0]
    # RFC 6902 必需字段
    assert set(patch.keys()) >= {"op", "path"}
    assert patch["op"] == "replace"
    assert patch["value"] == 50.0
    # 不得混入非法字段
    assert "from" not in patch
    assert "drift" not in patch  # drift 属于 summary，不在 jsonpatch


# ---------------------------------------------------------------------------
# 2. 多字段同时改 → diff 全部捕获
# ---------------------------------------------------------------------------


def test_diff_multi_field_captures_all(rules_yaml_base_for_multi, rules_yaml_multi):
    """多字段同时改：version/description/blur.pass_at/blur.weight/blur.warn_at/blur.fail_at/onnx.fail_labels 全捕获。"""
    a = load_rules_doc(rules_yaml_base_for_multi)
    b = load_rules_doc(rules_yaml_multi)

    result = rules_diff(a, b)
    paths = {c["path"] for c in result["changes"]}

    expected_paths = {
        "/rule_version_id",
        "/rule_description",
        "/thresholds/blur/pass_at",  # 60 → 50
        "/thresholds/blur/warn_at",  # 30 → 25
        "/thresholds/blur/fail_at",  # 30 → 25
        "/thresholds/blur/weight",   # 1.0 → 0.8
        "/thresholds/corner/pass_at",  # 5 → 4
        "/thresholds/corner/warn_at",  # 15 → 12
        "/thresholds/corner/fail_at",  # 15 → 12
        "/thresholds/onnx_class/fail_labels",  # [1,2,3,4] → [1,2,4]
    }
    assert expected_paths <= paths, (
        f"diff 缺字段。期望: {expected_paths}, 实有: {paths}"
    )

    # overall_drift = max(major_weight + minor_thresholds + minor_fail_labels)
    # weight + fail_labels 都是 major
    assert result["overall_drift"] == DRIFT_MAJOR

    # 每个 change 的 op 必须是 RFC 6902 合法值
    valid_ops = {"replace", "add", "remove"}
    for c in result["changes"]:
        assert c["op"] in valid_ops


# ---------------------------------------------------------------------------
# 3. drift 等级语义
# ---------------------------------------------------------------------------


def test_drift_levels_classification(base_rules_doc):
    """三类字段漂移：patch / minor / major 各自正确归类。"""
    # 仅 rule_description 变 → patch
    patch_doc = RulesDoc(
        rule_version_id="base-v1",
        rule_description="基准（新描述）",
        thresholds=base_rules_doc.thresholds,
    )
    res = rules_diff(base_rules_doc, patch_doc)
    assert res["change_count"] == 1
    assert res["changes"][0]["drift"] == DRIFT_PATCH
    assert res["overall_drift"] == DRIFT_PATCH

    # blur.pass_at 60 → 70 → minor
    minor_doc = RulesDoc(
        rule_version_id="base-v1",
        rule_description="基准",
        thresholds={
            **base_rules_doc.thresholds,
            "blur": ThresholdEntry("blur", "high_good", 70.0, 30.0, 30.0, 1.0),
        },
    )
    res = rules_diff(base_rules_doc, minor_doc)
    assert res["changes"][0]["drift"] == DRIFT_MINOR
    assert res["overall_drift"] == DRIFT_MINOR

    # direction 变 high_good → low_good → major
    major_doc = RulesDoc(
        rule_version_id="base-v1",
        rule_description="基准",
        thresholds={
            **base_rules_doc.thresholds,
            "blur": ThresholdEntry("blur", "low_good", 60.0, 30.0, 30.0, 1.0),
        },
    )
    res = rules_diff(base_rules_doc, major_doc)
    assert res["changes"][0]["drift"] == DRIFT_MAJOR
    assert res["overall_drift"] == DRIFT_MAJOR


def test_drift_overall_takes_max(base_rules_doc):
    """多变更混合 → overall_drift 取最大漂移。"""
    mixed_doc = RulesDoc(
        rule_version_id="base-v2",  # patch
        rule_description="新描述",  # patch
        thresholds={
            **base_rules_doc.thresholds,
            "blur": ThresholdEntry("blur", "low_good", 70.0, 30.0, 30.0, 0.8),
            # direction: major + weight: major + pass_at: minor
        },
    )
    res = rules_diff(base_rules_doc, mixed_doc)
    # 至少 1 个 major → overall major
    assert res["overall_drift"] == DRIFT_MAJOR


def test_diff_same_doc_yields_empty(base_rules_doc):
    """同字段同值 → 0 changes / overall_drift=patch。"""
    res = rules_diff(base_rules_doc, base_rules_doc)
    assert res["change_count"] == 0
    assert res["changes"] == []
    assert res["jsonpatch"] == []
    assert res["overall_drift"] == DRIFT_PATCH


# ---------------------------------------------------------------------------
# 4. jsonpatch op 区分 add / replace / remove
# ---------------------------------------------------------------------------


def test_jsonpatch_op_add_when_field_added():
    """新增字段 → op='add'。"""
    a = {"rule_version_id": "v1", "thresholds": {"blur": {"pass_at": 60.0}}}
    b = {"rule_version_id": "v1", "thresholds": {"blur": {"pass_at": 60.0}}, "schema_version": "v1"}
    changes = diff_dicts(a, b)
    assert len(changes) == 1
    c = changes[0]
    assert c.op == "add"
    assert c.old_value is None
    assert c.new_value == "v1"


def test_jsonpatch_op_remove_when_field_removed():
    """删除字段 → op='remove'。"""
    a = {"rule_version_id": "v1", "thresholds": {"blur": {"pass_at": 60.0}}, "deprecated_field": "x"}
    b = {"rule_version_id": "v1", "thresholds": {"blur": {"pass_at": 60.0}}}
    changes = diff_dicts(a, b)
    assert len(changes) == 1
    c = changes[0]
    assert c.op == "remove"
    assert c.new_value is None
    # remove 的 jsonpatch 不带 value
    patch = c.to_jsonpatch()
    assert patch == {"op": "remove", "path": "/deprecated_field"}


def test_jsonpatch_op_replace_value_changes():
    """替换字段 → op='replace' + 含 value。"""
    a = {"thresholds": {"blur": {"pass_at": 60.0}}}
    b = {"thresholds": {"blur": {"pass_at": 50.0}}}
    changes = diff_dicts(a, b)
    assert changes[0].op == "replace"
    assert changes[0].to_jsonpatch() == {
        "op": "replace",
        "path": "/thresholds/blur/pass_at",
        "value": 50.0,
    }


# ---------------------------------------------------------------------------
# 5. CLI 入口（人读输出）
# ---------------------------------------------------------------------------


def test_cli_rules_diff_human_readable(rules_yaml_blur_60, rules_yaml_blur_50):
    """CLI: flipwarden rules diff <old> <new> 跑通 + 人读输出含字段路径。"""
    project_root = Path(__file__).resolve().parent.parent
    env = {**__import__("os").environ, "PYTHONPATH": str(project_root)}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flipwarden",
            "rules",
            "diff",
            str(rules_yaml_blur_60),
            str(rules_yaml_blur_50),
        ],
        capture_output=True,
        text=True,
        cwd=str(project_root),
        env=env,
    )
    assert result.returncode == 0, f"CLI 失败: {result.stderr}"
    out = result.stdout

    # 人读格式: "diff: v1 → v2 (overall_drift=minor, changes=1)"
    assert "diff: blur-policy-v1 → blur-policy-v2" in out
    assert "overall_drift=minor" in out
    # 字段行: "  - /thresholds/blur/pass_at  replace drift=minor old=60.0 → new=50.0"
    assert "/thresholds/blur/pass_at" in out
    assert "replace" in out
    assert "drift=minor" in out


def test_cli_rules_diff_json_output(rules_yaml_blur_60, rules_yaml_blur_50):
    """CLI --json: 输出严格合法 JSON，包含 jsonpatch + summary + overall_drift。"""
    project_root = Path(__file__).resolve().parent.parent
    env = {**__import__("os").environ, "PYTHONPATH": str(project_root)}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flipwarden",
            "rules",
            "diff",
            str(rules_yaml_blur_60),
            str(rules_yaml_blur_50),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=str(project_root),
        env=env,
    )
    assert result.returncode == 0, f"CLI 失败: {result.stderr}"
    payload = json.loads(result.stdout)
    assert payload["from_version"] == "blur-policy-v1"
    assert payload["to_version"] == "blur-policy-v2"
    assert payload["change_count"] >= 1
    assert payload["overall_drift"] == DRIFT_MINOR
    assert isinstance(payload["jsonpatch"], list)
    paths = [p["path"] for p in payload["jsonpatch"]]
    assert "/thresholds/blur/pass_at" in paths


def test_cli_rules_diff_invalid_yaml_returns_2(tmp_path):
    """CLI: YAML 不存在 → exit 2 + stderr 报错（不允许静默）。"""
    project_root = Path(__file__).resolve().parent.parent
    env = {**__import__("os").environ, "PYTHONPATH": str(project_root)}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flipwarden",
            "rules",
            "diff",
            str(tmp_path / "nope1.yaml"),
            str(tmp_path / "nope2.yaml"),
        ],
        capture_output=True,
        text=True,
        cwd=str(project_root),
        env=env,
    )
    assert result.returncode == 2
    assert "DIFF_FAIL" in result.stderr or "FAIL" in result.stderr


def test_cli_rules_diff_multi_field_output(rules_yaml_base_for_multi, rules_yaml_multi):
    """CLI 多字段 diff：人读输出包含所有变化字段行。"""
    project_root = Path(__file__).resolve().parent.parent
    env = {**__import__("os").environ, "PYTHONPATH": str(project_root)}
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "flipwarden",
            "rules",
            "diff",
            str(rules_yaml_base_for_multi),
            str(rules_yaml_multi),
        ],
        capture_output=True,
        text=True,
        cwd=str(project_root),
        env=env,
    )
    assert result.returncode == 0, f"CLI 失败: {result.stderr}"
    out = result.stdout
    # 多字段都在
    assert "/rule_version_id" in out
    assert "/thresholds/blur/pass_at" in out
    assert "/thresholds/onnx_class/fail_labels" in out
    # 多变更 → overall_drift=major（fail_labels 与 weight 都是 major）
    assert "overall_drift=major" in out


# ---------------------------------------------------------------------------
# 6. 入 ledger（type='rule_diff' 经由 rule_signoff 落地）
# ---------------------------------------------------------------------------


def test_diff_persists_to_ledger_via_signoff(tmp_path, rules_yaml_blur_60, rules_yaml_blur_50):
    """签核事件包含 diff_jsonpatch，写入 ledger 节点；list_signoff_events 可反查。"""
    from flipwarden.rules.signoff import (
        build_signoff_event,
        list_signoff_events,
        write_signoff_to_ledger,
    )

    a = load_rules_doc(rules_yaml_blur_60)
    b = load_rules_doc(rules_yaml_blur_50)

    event = build_signoff_event(
        old_doc=a,
        new_doc=b,
        by_a="info_a001",
        by_b="info_b002",
        note="blur pass_at 60 → 50，飞检更严",
    )

    # diff_jsonpatch 与 rules_diff 输出一致
    expected_diff = rules_diff(a, b)
    assert event.diff_jsonpatch == expected_diff["jsonpatch"]
    # 至少含 blur.pass_at 这一条（rule_version_id 也含但属 patch 不影响）
    paths = [p["path"] for p in event.diff_jsonpatch]
    assert "/thresholds/blur/pass_at" in paths

    # 落 ledger
    data_dir = tmp_path / "ledger_diff"
    node_json = write_signoff_to_ledger(event, data_dir=data_dir)
    assert node_json.exists()

    # 反查
    events = list_signoff_events(data_dir)
    found = [e for e in events if e["event_id"] == event.event_id]
    assert len(found) == 1
    assert found[0]["diff_count"] >= 1
    assert found[0]["from_version"] == "blur-policy-v1"
    assert found[0]["to_version"] == "blur-policy-v2"


def test_ledger_node_carries_full_diff_payload(tmp_path, rules_yaml_blur_60, rules_yaml_blur_50):
    """ledger 节点 anchor_receipt_json 含完整 diff_jsonpatch（人读/机读通用）。"""
    from flipwarden.rules.signoff import (
        build_signoff_event,
        write_signoff_to_ledger,
    )

    a = load_rules_doc(rules_yaml_blur_60)
    b = load_rules_doc(rules_yaml_blur_50)
    event = build_signoff_event(
        old_doc=a,
        new_doc=b,
        by_a="info_a001",
        by_b="info_b002",
        note="strict",
    )
    data_dir = tmp_path / "ledger_diff2"
    node_json = write_signoff_to_ledger(event, data_dir=data_dir)

    payload = json.loads(node_json.read_text(encoding="utf-8"))
    assert payload["tiff_path"].startswith("rule_signoff://")
    receipt = json.loads(payload["anchor_receipt_json"])
    # diff_jsonpatch 完整且含 blur.pass_at
    paths = [p["path"] for p in receipt["diff_jsonpatch"]]
    assert "/thresholds/blur/pass_at" in paths
    blur_patch = next(p for p in receipt["diff_jsonpatch"] if p["path"] == "/thresholds/blur/pass_at")
    assert blur_patch["value"] == 50.0
    # self_hash 必含
    assert receipt["self_hash"]
    # type = rule_signoff（与 task 37 双签核事件一致；diff 写入 ledger 即通过该通道）
    assert receipt["type"] == "rule_signoff"


# ---------------------------------------------------------------------------
# 7. diff_dicts 边界用例
# ---------------------------------------------------------------------------


def test_diff_dicts_handles_nested_paths():
    """嵌套字段 → path 用 / 分隔。"""
    a = {"x": {"y": {"z": 1}}}
    b = {"x": {"y": {"z": 2}}}
    changes = diff_dicts(a, b)
    assert len(changes) == 1
    assert changes[0].path == "/x/y/z"
    assert changes[0].old_value == 1
    assert changes[0].new_value == 2


def test_diff_dicts_handles_empty():
    """空 dict → 0 changes。"""
    assert diff_dicts({}, {}) == []


def test_diff_dicts_handles_unicode():
    """中文 description 字段对比。"""
    a = {"rule_description": "默认"}
    b = {"rule_description": "严格"}
    changes = diff_dicts(a, b)
    assert len(changes) == 1
    assert changes[0].old_value == "默认"
    assert changes[0].new_value == "严格"
    # rule_description ∈ _PATCH_FIELDS
    assert changes[0].drift == DRIFT_PATCH


def test_diff_rules_doc_to_dict_consistent():
    """rules_diff 入口支持 RulesDoc 或 dict。"""
    doc = default_rules_doc()
    # RulesDoc 入口
    res_doc = rules_diff(doc, doc)
    # dict 入口（用 to_dict() 输出）
    res_dict = rules_diff(doc.to_dict(), doc.to_dict())
    assert res_doc["change_count"] == res_dict["change_count"] == 0


def test_field_change_dataclass_to_summary():
    """FieldChange.to_summary_row() 输出可读 dict。"""
    fc = FieldChange(
        path="/thresholds/blur/pass_at",
        op="replace",
        old_value=60.0,
        new_value=50.0,
        drift="minor",
    )
    row = fc.to_summary_row()
    assert row == {
        "path": "/thresholds/blur/pass_at",
        "op": "replace",
        "old": 60.0,
        "new": 50.0,
        "drift": "minor",
    }


def test_rules_diff_result_dataclass_roundtrip():
    """RulesDiffResult.to_dict() 输出所有字段。"""
    a = {"x": 1, "y": 2}
    b = {"x": 1, "y": 3}
    changes = diff_dicts(a, b)
    res = RulesDiffResult(
        from_version="a",
        to_version="b",
        changes=changes,
        jsonpatch=[c.to_jsonpatch() for c in changes],
        summary=[c.to_summary_row() for c in changes],
        overall_drift=DRIFT_MINOR,
    )
    d = res.to_dict()
    assert d["from_version"] == "a"
    assert d["to_version"] == "b"
    assert d["change_count"] == 1
    assert d["overall_drift"] == DRIFT_MINOR
    assert isinstance(d["changes"], list)
    assert isinstance(d["jsonpatch"], list)