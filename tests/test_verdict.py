"""Verdict 聚合层测试（task 8 · 核心差异化 · 质量评分收口层）。

测试目标
~~~~~~~~

- **12 类 mock 评分组合 = 4 类边界 × 3 档阈值**，全跑通且断言稳定。
    - 4 类边界 = (1) 全 pass 输入 (2) 全 fail 输入 (3) warn 主导输入 (4) ONNX fail 主导输入
    - 3 档阈值 = DEFAULT / 宽松 / 严格
- 单元测试覆盖：
    - 方向归一（blur high=good vs corner/skew low=good）
    - 三档决策（pass/warn/fail）
    - ONNX 5 类硬规则（含 copy 永远 fail）
    - 优雅降级（部分 metric 为 None / 全 None → unknown）
    - rule_version_id 字段随结果返回
    - CLI ``flipwarden eval`` 入口
- 不依赖真实 TIFF 文件（用纯 dict 输入）。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from flipwarden.quality.verdict import (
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


REPO_ROOT = Path(__file__).resolve().parent.parent
RULES_YAML = REPO_ROOT / "flipwarden" / "rules" / "config.yaml"


# ---------------------------------------------------------------------------
# Fixture：四类边界输入
# ---------------------------------------------------------------------------


@pytest.fixture
def all_pass_input():
    """所有 4 路评分都判 pass 的输入。"""
    return {
        "blur_score": 85.0,        # ≥ 70 → pass
        "corner_score": 2.0,       # ≤ 5 → pass
        "skew_score": 1.0,         # ≤ 5 → pass
        "onnx_class_idx": 0,       # clear → pass
        "expected_verdict": VERDICT_PASS,
        "expected_block": False,
        "expected_alert": False,
    }


@pytest.fixture
def all_fail_input():
    """所有 4 路评分都判 fail 的输入。"""
    return {
        "blur_score": 20.0,        # < 40 → fail
        "corner_score": 30.0,      # > 15 → fail
        "skew_score": 25.0,        # > 15 → fail
        "onnx_class_idx": 1,       # blur → fail
        "expected_verdict": VERDICT_FAIL,
        "expected_block": True,
        "expected_alert": True,
    }


@pytest.fixture
def warn_dominant_input():
    """只有 blur 落入 warn 区，其它 pass。"""
    return {
        "blur_score": 55.0,        # 40..70 → warn
        "corner_score": 3.0,       # pass
        "skew_score": 2.0,         # pass
        "onnx_class_idx": 0,       # clear → pass
        "expected_verdict": VERDICT_WARN,
        "expected_block": False,
        "expected_alert": True,
    }


@pytest.fixture
def onnx_fail_dominant_input():
    """ONNX 预测 copy（idx=4，复印痕迹）→ 即使其它都 pass，整体仍 fail。"""
    return {
        "blur_score": 80.0,        # pass
        "corner_score": 4.0,       # pass
        "skew_score": 3.0,         # pass
        "onnx_class_idx": 4,       # copy → fail（硬规则）
        "expected_verdict": VERDICT_FAIL,
        "expected_block": True,
        "expected_alert": True,
    }


# ---------------------------------------------------------------------------
# 三档阈值（DEFAULT / LOOSE / STRICT）
# ---------------------------------------------------------------------------


@pytest.fixture
def loose_rules():
    """放宽阈值（pass_at 降低、warn_at 降低）：更多图通过。"""
    return {
        "rule_version_id": "loose-v1",
        "thresholds": {
            "blur": {"direction": "high_good", "pass_at": 50.0, "warn_at": 25.0, "fail_at": 25.0, "weight": 1.0},
            "corner": {"direction": "low_good", "pass_at": 10.0, "warn_at": 25.0, "fail_at": 25.0, "weight": 1.0},
            "skew": {"direction": "low_good", "pass_at": 10.0, "warn_at": 25.0, "fail_at": 25.0, "weight": 1.0},
            "onnx_class": {"direction": "categorical", "pass_at": None, "warn_at": None, "fail_at": None, "weight": 1.5, "fail_labels": [1, 2, 3, 4]},
        },
    }


@pytest.fixture
def strict_rules():
    """严格阈值（pass_at 提高、warn_at 提高）：更多图被判 fail。"""
    return {
        "rule_version_id": "strict-v1",
        "thresholds": {
            "blur": {"direction": "high_good", "pass_at": 90.0, "warn_at": 60.0, "fail_at": 60.0, "weight": 1.0},
            "corner": {"direction": "low_good", "pass_at": 1.0, "warn_at": 5.0, "fail_at": 5.0, "weight": 1.0},
            "skew": {"direction": "low_good", "pass_at": 1.0, "warn_at": 5.0, "fail_at": 5.0, "weight": 1.0},
            "onnx_class": {"direction": "categorical", "pass_at": None, "warn_at": None, "fail_at": None, "weight": 1.5, "fail_labels": [1, 2, 3, 4]},
        },
    }


# ---------------------------------------------------------------------------
# 主测试：12 个 mock 评分组合（4 类边界 × 3 档阈值）
# ---------------------------------------------------------------------------


def _run_one(boundary_input, rules, rules_id_label):
    """单次聚合，返回 verdict。"""
    return aggregate_verdict(
        blur_score=boundary_input["blur_score"],
        corner_score=boundary_input["corner_score"],
        skew_score=boundary_input["skew_score"],
        onnx_class_idx=boundary_input["onnx_class_idx"],
        rules=rules,
    )


# ---- 4 × 3 = 12 个组合（用 parametrize 表达） ----

_BOUNDARIES = ["all_pass", "all_fail", "warn_dominant", "onnx_fail_dominant"]
_RULE_VARIANTS = ["default", "loose", "strict"]


@pytest.mark.parametrize("boundary_name", _BOUNDARIES)
@pytest.mark.parametrize("rule_variant", _RULE_VARIANTS)
def test_12_boundary_combinations(boundary_name, rule_variant, request, loose_rules, strict_rules):
    """4 类边界 × 3 档阈值 = 12 组合；每组合断言 verdict 符合预期语义。

    - **all_pass**: 不论阈值档如何，都应 pass。
    - **all_fail**: 不论阈值档如何，都应 fail（ONNX 索引 1）。
    - **warn_dominant**: 默认 → warn；loose → pass（因为 blur=55 在 loose pass_at=50 之上）；strict → warn。
    - **onnx_fail_dominant**: 不论阈值档如何，都应 fail（ONNX 索引 4 = copy，硬规则）。
    """
    boundary = request.getfixturevalue(f"{boundary_name}_input")

    if rule_variant == "default":
        rules = None  # 走 DEFAULT_RULES / 内置兜底
        expected = boundary["expected_verdict"]
    elif rule_variant == "loose":
        rules = loose_rules
        if boundary_name == "warn_dominant":
            # blur=55 ≥ loose pass_at=50 → pass（升级）
            expected = VERDICT_PASS
        else:
            expected = boundary["expected_verdict"]
    elif rule_variant == "strict":
        rules = strict_rules
        if boundary_name == "all_pass":
            # blur=80 < strict pass_at=90 → warn；corner=4 > strict pass_at=1 → warn
            expected = VERDICT_WARN
        elif boundary_name == "warn_dominant":
            # blur=55 < strict warn_at=60 → fail（其它都升档或降档）
            expected = VERDICT_FAIL
        else:
            expected = boundary["expected_verdict"]
    else:
        pytest.fail(f"unknown rule variant {rule_variant}")

    v = _run_one(boundary, rules, rule_variant)
    assert v.verdict == expected, (
        f"{boundary_name} × {rule_variant}: expected {expected}, got {v.verdict}\n"
        f"  decisions={[(d.metric, d.decision, d.reason) for d in v.decisions]}"
    )
    # block_reshoot 与 dashboard_alert 必须严格匹配 verdict
    if expected == VERDICT_FAIL:
        assert v.block_reshoot is True
        assert v.dashboard_alert is True
    elif expected == VERDICT_WARN:
        assert v.block_reshoot is False
        assert v.dashboard_alert is True
    elif expected == VERDICT_PASS:
        assert v.block_reshoot is False
        assert v.dashboard_alert is False


# ---------------------------------------------------------------------------
# 单元测试：方向归一 / ONNX 硬规则 / 优雅降级 / rule_version_id
# ---------------------------------------------------------------------------


def test_blur_high_good_direction():
    """blur 高分 = 清晰 = pass；低分 = fail。"""
    high = aggregate_verdict(blur_score=85.0, corner_score=0.0, skew_score=0.0, onnx_class_idx=0)
    low = aggregate_verdict(blur_score=20.0, corner_score=0.0, skew_score=0.0, onnx_class_idx=0)
    assert high.verdict == VERDICT_PASS
    assert low.verdict == VERDICT_FAIL


def test_corner_low_good_direction():
    """corner 低分 = 好 = pass；高分（缺失多）= fail。"""
    low = aggregate_verdict(blur_score=80.0, corner_score=2.0, skew_score=0.0, onnx_class_idx=0)
    high = aggregate_verdict(blur_score=80.0, corner_score=30.0, skew_score=0.0, onnx_class_idx=0)
    assert low.verdict == VERDICT_PASS
    assert high.verdict == VERDICT_FAIL


def test_skew_low_good_direction():
    """skew 低分 = 错位小 = pass；高分 = fail。"""
    low = aggregate_verdict(blur_score=80.0, corner_score=0.0, skew_score=1.0, onnx_class_idx=0)
    high = aggregate_verdict(blur_score=80.0, corner_score=0.0, skew_score=25.0, onnx_class_idx=0)
    assert low.verdict == VERDICT_PASS
    assert high.verdict == VERDICT_FAIL


def test_onnx_5_class_hard_rule_clear_passes():
    """ONNX 预测 clear (idx=0) → pass。"""
    v = aggregate_verdict(blur_score=80.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0)
    assert v.verdict == VERDICT_PASS
    onnx_dec = next(d for d in v.decisions if d.metric == "onnx_class")
    assert onnx_dec.decision == VERDICT_PASS


@pytest.mark.parametrize("bad_class_idx", [1, 2, 3, 4])
def test_onnx_5_class_hard_rule_non_clear_fails(bad_class_idx):
    """ONNX 预测 blur/corner/skew/copy → 一律 fail（硬约束）。"""
    v = aggregate_verdict(
        blur_score=80.0,  # 其它都完美
        corner_score=2.0,
        skew_score=1.0,
        onnx_class_idx=bad_class_idx,
    )
    assert v.verdict == VERDICT_FAIL
    onnx_dec = next(d for d in v.decisions if d.metric == "onnx_class")
    assert onnx_dec.decision == VERDICT_FAIL
    # block_reshoot 与 dashboard_alert 都应触发
    assert v.block_reshoot is True
    assert v.dashboard_alert is True


def test_onnx_out_of_range_fails():
    """ONNX 索引越界 → 视为 fail（不抛错）。"""
    v = aggregate_verdict(blur_score=80.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=99)
    assert v.verdict == VERDICT_FAIL
    onnx_dec = next(d for d in v.decisions if d.metric == "onnx_class")
    assert onnx_dec.decision == VERDICT_FAIL
    assert any("out_of_range" in w for w in v.warnings)


def test_partial_metric_missing_still_aggregates():
    """部分 metric 为 None 时，基于可用信号聚合。"""
    # blur=None, corner=0 (pass), skew=0 (pass), onnx=0 (pass) → pass
    v = aggregate_verdict(blur_score=None, corner_score=0.0, skew_score=0.0, onnx_class_idx=0)
    assert v.verdict == VERDICT_PASS

    # blur=None, corner=30 (fail), skew=0, onnx=0 → fail（由 corner 主导）
    v = aggregate_verdict(blur_score=None, corner_score=30.0, skew_score=0.0, onnx_class_idx=0)
    assert v.verdict == VERDICT_FAIL


def test_all_metrics_missing_returns_unknown():
    """全 None → verdict=unknown，block_reshoot=False（不阻断）。"""
    v = aggregate_verdict(blur_score=None, corner_score=None, skew_score=None, onnx_class_idx=None)
    assert v.verdict == VERDICT_UNKNOWN
    assert v.block_reshoot is False
    assert v.dashboard_alert is False
    assert v.aggregated_score == -1  # unknown → -1


def test_rule_version_id_propagated():
    """rule_version_id 随结果返回，便于 ledger 留痕。"""
    v = aggregate_verdict(
        blur_score=80.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0,
        rules={"rule_version_id": "info-dept-2026-06-15", "thresholds": {}},
    )
    # 缺 thresholds 时每路决策都是 unknown，整体 unknown，但 rule_version_id 仍应回传
    assert v.rule_version_id == "info-dept-2026-06-15"


def test_decision_metric_dataclass():
    """MetricDecision dataclass 字段齐全 + to_dict 可序列化。"""
    v = aggregate_verdict(blur_score=85.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0)
    blur_dec = next(d for d in v.decisions if d.metric == "blur")
    assert isinstance(blur_dec, MetricDecision)
    assert blur_dec.metric == "blur"
    assert blur_dec.decision == VERDICT_PASS
    assert blur_dec.direction == "high_good"
    assert "≥ pass_at" in blur_dec.reason or "pass_at" in blur_dec.reason
    # to_dict 必须 JSON 可序列化
    d = blur_dec.to_dict()
    json.dumps(d)  # 不抛错即通过


def test_verdict_result_to_dict_roundtrip():
    """VerdictResult.to_dict() 可 JSON 序列化。"""
    v = aggregate_verdict(blur_score=85.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0)
    d = v.to_dict()
    s = json.dumps(d, ensure_ascii=False)
    parsed = json.loads(s)
    assert parsed["verdict"] == VERDICT_PASS
    assert parsed["onnx_class_label"] == "clear"
    assert len(parsed["decisions"]) == 4


def test_aggregate_from_objects_helper():
    """aggregate_from_objects 从 BlurScore / CornerSkewScore / OnnxClassifyResult 直接聚合。"""
    # 构造最小 dataclass-like 对象
    class _Blur:
        quality_score_blur = 85.0
    class _CS:
        quality_score_corner = 2.0
        quality_score_skew = 1.0
    class _Onnx:
        onnx_class_idx = 0

    v = aggregate_from_objects(blur=_Blur(), corner_skew=_CS(), onnx=_Onnx())
    assert v.verdict == VERDICT_PASS
    assert v.blur_score == 85.0
    assert v.onnx_class_label == "clear"


def test_load_rules_default_when_no_path():
    """load_rules() 不传路径 → DEFAULT_RULES。"""
    rules = load_rules()
    assert rules["rule_version_id"] == DEFAULT_RULES["rule_version_id"]


def test_load_rules_missing_file_returns_default():
    """load_rules(<missing>) → DEFAULT_RULES，不抛错。"""
    rules = load_rules("/tmp/this/path/does/not/exist.yaml")
    assert rules == DEFAULT_RULES or rules["rule_version_id"] == DEFAULT_RULES["rule_version_id"]


def test_rules_yaml_loadable():
    """仓库默认 rules/config.yaml 可被 load_rules 加载。"""
    if not RULES_YAML.exists():
        pytest.skip(f"rules/config.yaml not found at {RULES_YAML}")
    rules = load_rules(RULES_YAML)
    assert rules["rule_version_id"] == "default-v1"
    assert "thresholds" in rules
    assert "blur" in rules["thresholds"]
    assert "corner" in rules["thresholds"]
    assert "skew" in rules["thresholds"]
    assert "onnx_class" in rules["thresholds"]


# ---------------------------------------------------------------------------
# CLI 测试（task 8 要求 ``flipwarden eval <tiff_path> --rules <rule_id>``）
# ---------------------------------------------------------------------------


def test_cli_eval_help():
    """flipwarden eval --help 应可调用（CLI 注册成功）。"""
    res = subprocess.run(
        [sys.executable, "-m", "flipwarden", "eval", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=30,
    )
    assert res.returncode == 0
    assert "tiff_path" in res.stdout.lower() or "tiff" in res.stdout.lower()


def test_cli_rules_show_help():
    """flipwarden rules show --help 应可调用。"""
    res = subprocess.run(
        [sys.executable, "-m", "flipwarden", "rules", "show", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=30,
    )
    assert res.returncode == 0


def test_cli_rules_show_prints_default_rules():
    """``flipwarden rules show --rules rules/config.yaml`` 应输出合法 JSON。"""
    res = subprocess.run(
        [
            sys.executable, "-m", "flipwarden", "rules", "show",
            "--rules", str(RULES_YAML),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    # stdout 必须是合法 JSON（rules dict）
    parsed = json.loads(res.stdout)
    assert "rule_version_id" in parsed
    assert "thresholds" in parsed


def test_cli_eval_on_existing_fixture():
    """flipwarden eval <tiff> --rules rules/config.yaml 在 fixtures/tiff_clear/ 上应跑通。

    不强制 verdict 一定为 pass（评分库可能缺失），但 verdict 字段必须是合法值。
    """
    clear_dir = REPO_ROOT / "tests" / "fixtures" / "tiff_clear"
    if not clear_dir.exists():
        pytest.skip("tests/fixtures/tiff_clear not found")
    tiffs = sorted(clear_dir.glob("*.tif"))
    if not tiffs:
        pytest.skip("no tiff_clear fixtures available")
    sample = tiffs[0]

    res = subprocess.run(
        [
            sys.executable, "-m", "flipwarden", "eval", str(sample),
            "--rules", str(RULES_YAML),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
    )
    # 评分库缺失时 CLI 仍返回 0，但 verdict 字段是 unknown 或部分 None
    # 这里只断言 stdout 是合法 JSON 且 verdict ∈ {pass, warn, fail, unknown}
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError:
        pytest.fail(f"CLI did not output valid JSON.\nstdout={res.stdout}\nstderr={res.stderr}")
    assert parsed["verdict"] in {VERDICT_PASS, VERDICT_WARN, VERDICT_FAIL, VERDICT_UNKNOWN}
    assert parsed["rule_version_id"] == "default-v1"
    assert len(parsed["decisions"]) == 4


# ---------------------------------------------------------------------------
# 反向 / 边界用例
# ---------------------------------------------------------------------------


def test_worst_metric_wins_not_average():
    """验证聚合是「取最差」而非「求平均」（业务约束：任一 fail 即 fail）。"""
    # 3 路 pass + 1 路 fail → 应整体 fail
    v = aggregate_verdict(
        blur_score=85.0,      # pass
        corner_score=2.0,     # pass
        skew_score=1.0,       # pass
        onnx_class_idx=4,     # copy → fail
    )
    assert v.verdict == VERDICT_FAIL


def test_warn_does_not_block_reshoot():
    """warn 不阻断翻拍（block_reshoot=False）但大屏报警（dashboard_alert=True）。"""
    v = aggregate_verdict(
        blur_score=55.0,      # warn
        corner_score=2.0,     # pass
        skew_score=1.0,       # pass
        onnx_class_idx=0,     # pass
    )
    assert v.verdict == VERDICT_WARN
    assert v.block_reshoot is False
    assert v.dashboard_alert is True


def test_fail_blocks_reshoot():
    """fail 强制翻拍员重新翻拍（block_reshoot=True + dashboard_alert=True）。"""
    v = aggregate_verdict(
        blur_score=10.0,      # fail
        corner_score=2.0,
        skew_score=1.0,
        onnx_class_idx=0,
    )
    assert v.verdict == VERDICT_FAIL
    assert v.block_reshoot is True
    assert v.dashboard_alert is True


def test_onnx_hard_decision_table():
    """5 类硬规则常量表正确。"""
    assert ONNX_CLASS_HARD_DECISION[0] == VERDICT_PASS  # clear
    assert ONNX_CLASS_HARD_DECISION[1] == VERDICT_FAIL  # blur
    assert ONNX_CLASS_HARD_DECISION[2] == VERDICT_FAIL  # corner
    assert ONNX_CLASS_HARD_DECISION[3] == VERDICT_FAIL  # skew
    assert ONNX_CLASS_HARD_DECISION[4] == VERDICT_FAIL  # copy（复印痕迹永远 fail）


def test_verdict_elapsed_ms_small():
    """聚合耗时极小（< 50ms），便于大屏实时反馈。"""
    v = aggregate_verdict(blur_score=85.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0)
    assert v.elapsed_ms < 50.0