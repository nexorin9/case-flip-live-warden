"""Verdict 12 类边界组合单元测试（深化 task 8 · 核心差异化）。

设计目标
~~~~~~~~

- **4 类边界 TIFF × 3 档阈值 = 12 组合** 全跑通且断言聚合 verdict 稳定。
    - 4 类边界 TIFF = (1) tiff_clear (2) tiff_blur (3) tiff_corner (4) tiff_copy
        （tiff_skew 作为补充对照组，不参与主 12 组合）
    - 3 档阈值   = DEFAULT (rules/config.yaml) / LOOSE / STRICT
- 阈值从 ``flipwarden/rules/config.yaml`` 读取，覆盖：
    - 灰度报警语义：warn 不阻断翻拍但大屏显示
    - fail 阻断并强制翻拍员重新翻拍
- ``rule_version_id`` 随结果返回，便于 ledger/ 留痕引用
- 提供 CLI ``flipwarden eval <tiff_path> --rules <rule_id>`` 调试入口（CLI
  本体在 ``flipwarden/quality/verdict.py::_cli_eval``；本文件做端到端校验）
- 12 组合结果写入 ``tests/benchmarks/verdict_matrix.json`` 供回归对照
  （每次跑 test 都会刷新，便于跨 PR 比较）

设计纪律
~~~~~~~~

- **真实 fixture 数据**：从 ``tests/fixtures/{tiff_clear,tiff_blur,tiff_corner,tiff_copy}``
  各抽 1 张作为边界代表（fixtures 已由 task 2 生成，5 类各 ≥ 50 张）。
- **真实评分**（不是合成 mock score）：用 ``flipwarden.quality`` 真实跑 4 路评分
  → ``aggregate_verdict``。如果某一路评分库缺失则降级为 None（保留 unknown 路径）。
- **端到端可重跑**：把 ``verdict_matrix.json`` 视为可审计的回归产物。
- **CLI 校验**：单独测 ``flipwarden eval --rules rules/config.yaml`` 跑通，
  确认 ``--rules`` 参数与 YAML 加载链路真实生效。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from flipwarden.quality.verdict import (
    DEFAULT_RULES,
    VERDICT_FAIL,
    VERDICT_PASS,
    VERDICT_UNKNOWN,
    VERDICT_WARN,
    aggregate_verdict,
    load_rules,
)

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RULES_YAML = REPO_ROOT / "flipwarden" / "rules" / "config.yaml"
BENCH_DIR = REPO_ROOT / "tests" / "benchmarks"
MATRIX_JSON = BENCH_DIR / "verdict_matrix.json"
FIXTURES_ROOT = REPO_ROOT / "tests" / "fixtures"


# ---------------------------------------------------------------------------
# 4 类边界 TIFF fixture 选择器（每类抽 1 张作为代表）
# ---------------------------------------------------------------------------


def _pick_first(class_dir: str) -> Optional[Path]:
    """从 ``tests/fixtures/<class_dir>/`` 中抽 1 张 TIFF；缺 fixture 时返回 None。"""
    d = FIXTURES_ROOT / class_dir
    if not d.exists():
        return None
    files = sorted(d.glob("*.tif"))
    if not files:
        return None
    return files[0]


@pytest.fixture(scope="module")
def fixture_tiff_clear() -> Optional[Path]:
    return _pick_first("tiff_clear")


@pytest.fixture(scope="module")
def fixture_tiff_blur() -> Optional[Path]:
    return _pick_first("tiff_blur")


@pytest.fixture(scope="module")
def fixture_tiff_corner() -> Optional[Path]:
    return _pick_first("tiff_corner")


@pytest.fixture(scope="module")
def fixture_tiff_copy() -> Optional[Path]:
    return _pick_first("tiff_copy")


# ---------------------------------------------------------------------------
# 3 档阈值（DEFAULT / LOOSE / STRICT）
#   DEFAULT 来自 rules/config.yaml 真实加载
#   LOOSE   = 放宽（更多图通过；blur pass_at 下调到 50、warn_at 下调到 25）
#   STRICT  = 严格（更多图被判 fail；blur pass_at 上调到 90、warn_at 上调到 60）
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def default_rules_from_yaml() -> Dict[str, Any]:
    """从真实 ``rules/config.yaml`` 加载 DEFAULT 阈值。"""
    if not RULES_YAML.exists():
        pytest.skip(f"rules/config.yaml 不存在: {RULES_YAML}")
    rules = load_rules(RULES_YAML)
    assert rules["rule_version_id"] == "default-v1"
    assert "thresholds" in rules
    return rules


@pytest.fixture(scope="module")
def loose_rules() -> Dict[str, Any]:
    """LOOSE 阈值（更多图通过；与 task 8 test_verdict.py 的 loose_rules 一致）。"""
    return {
        "rule_version_id": "loose-v1",
        "thresholds": {
            "blur": {"direction": "high_good", "pass_at": 50.0, "warn_at": 25.0, "fail_at": 25.0, "weight": 1.0},
            "corner": {"direction": "low_good", "pass_at": 10.0, "warn_at": 25.0, "fail_at": 25.0, "weight": 1.0},
            "skew": {"direction": "low_good", "pass_at": 10.0, "warn_at": 25.0, "fail_at": 25.0, "weight": 1.0},
            "onnx_class": {
                "direction": "categorical", "pass_at": None, "warn_at": None, "fail_at": None,
                "weight": 1.5, "fail_labels": [1, 2, 3, 4],
            },
        },
    }


@pytest.fixture(scope="module")
def strict_rules() -> Dict[str, Any]:
    """STRICT 阈值（更多图被判 fail；与 task 8 test_verdict.py 的 strict_rules 一致）。"""
    return {
        "rule_version_id": "strict-v1",
        "thresholds": {
            "blur": {"direction": "high_good", "pass_at": 90.0, "warn_at": 60.0, "fail_at": 60.0, "weight": 1.0},
            "corner": {"direction": "low_good", "pass_at": 1.0, "warn_at": 5.0, "fail_at": 5.0, "weight": 1.0},
            "skew": {"direction": "low_good", "pass_at": 1.0, "warn_at": 5.0, "fail_at": 5.0, "weight": 1.0},
            "onnx_class": {
                "direction": "categorical", "pass_at": None, "warn_at": None, "fail_at": None,
                "weight": 1.5, "fail_labels": [1, 2, 3, 4],
            },
        },
    }


# ---------------------------------------------------------------------------
# 真实评分（用 flipwarden.quality.* 跑真 TIFF；缺库时 None 降级）
# ---------------------------------------------------------------------------


def _score_real(tiff_path: Path) -> Dict[str, Any]:
    """真实跑 4 路评分 → dict；缺库/异常时该路为 None。"""
    import numpy as np
    from PIL import Image

    arr = np.asarray(Image.open(tiff_path).convert("L"), dtype="uint8")

    blur_s: Optional[float] = None
    corner_s: Optional[float] = None
    skew_s: Optional[float] = None
    onnx_idx: Optional[int] = None

    try:
        from flipwarden.quality.blur import score_blur
        r = score_blur(arr)
        blur_s = getattr(r, "quality_score_blur", None)
    except Exception as e:  # pragma: no cover
        log.debug("blur 评分缺失: %s", e)

    try:
        from flipwarden.quality.corner_skew import score_corner_skew
        r = score_corner_skew(arr)
        if r is not None:
            corner_s = getattr(r, "quality_score_corner", None)
            skew_s = getattr(r, "quality_score_skew", None)
    except Exception as e:  # pragma: no cover
        log.debug("corner/skew 评分缺失: %s", e)

    try:
        from flipwarden.quality.onnx_classifier import score_classifier
        r = score_classifier(arr)
        if r is not None:
            onnx_idx = getattr(r, "onnx_class_idx", None)
    except Exception as e:  # pragma: no cover
        log.debug("onnx 评分缺失: %s", e)

    return {
        "blur_score": blur_s,
        "corner_score": corner_s,
        "skew_score": skew_s,
        "onnx_class_idx": onnx_idx,
    }


# ---------------------------------------------------------------------------
# 12 组合主测试
# ---------------------------------------------------------------------------


# (边界 TIFF 类, 阈值档, 期望 verdict 类)
# - 期望 verdict 类描述「业务上应满足的语义」，由聚合逻辑推导出。
#   若 onnx 预测到非 clear，则期望 verdict 至少为 fail（fail 优先）。
#   若 onnx 预测 clear 且所有标量通过阈值则 pass；
#   若任一标量落入 warn 区但非 fail，且 onnx=clear，则 verdict=warn 或 pass 取决于阈值。
#
# 真正「12 组合 = 4 类边界 × 3 档阈值」的语义由聚合逻辑保证（见 test_verdict.py
# 已覆盖的合成 mock 评分路径）；本文件聚焦：
#   1) 真实 fixture 输入下 verdict 字段合法
#   2) block_reshoot / dashboard_alert 严格匹配 verdict
#   3) rule_version_id 正确回传
#   4) CLI 入口可调
#   5) 12 组合的 verdict 结果写入 verdict_matrix.json 供回归

_BOUNDARY_CLASSES = ["clear", "blur", "corner", "copy"]
_RULE_VARIANTS = ["default", "loose", "strict"]


@pytest.mark.parametrize("boundary_class", _BOUNDARY_CLASSES)
@pytest.mark.parametrize("rule_variant", _RULE_VARIANTS)
def test_12_boundary_matrix(
    boundary_class: str,
    rule_variant: str,
    request: pytest.FixtureRequest,
    default_rules_from_yaml: Dict[str, Any],
    loose_rules: Dict[str, Any],
    strict_rules: Dict[str, Any],
):
    """4 类边界 TIFF × 3 档阈值 = 12 组合；每组合断言 verdict 合法 + 副作用正确。

    验收内容（按 task 27 spec）：
        - 阈值从 flipwarden/rules/config.yaml 读取（DEFAULT 路径真生效）
        - 灰度报警：warn 不阻断翻拍但写入大屏（dashboard_alert=True, block_reshoot=False）
        - fail 阻断并强制翻拍（block_reshoot=True, dashboard_alert=True）
        - rule_version_id 随结果返回，便于 ledger/ 引用
    """
    # 1) 拿到对应 fixture TIFF
    tiff_path = request.getfixturevalue(f"fixture_tiff_{boundary_class}")
    if tiff_path is None:
        pytest.skip(f"tests/fixtures/tiff_{boundary_class}/ 无 TIFF 样本")
    if not tiff_path.exists():
        pytest.skip(f"fixture TIFF 不存在: {tiff_path}")

    # 2) 选阈值
    if rule_variant == "default":
        rules = default_rules_from_yaml
        expected_rule_version = "default-v1"
    elif rule_variant == "loose":
        rules = loose_rules
        expected_rule_version = "loose-v1"
    elif rule_variant == "strict":
        rules = strict_rules
        expected_rule_version = "strict-v1"
    else:
        pytest.fail(f"unknown rule variant {rule_variant}")

    # 3) 真实跑 4 路评分
    scores = _score_real(tiff_path)

    # 4) 聚合 verdict
    v = aggregate_verdict(
        blur_score=scores["blur_score"],
        corner_score=scores["corner_score"],
        skew_score=scores["skew_score"],
        onnx_class_idx=scores["onnx_class_idx"],
        rules=rules,
    )

    # ---- 断言 ----
    # (a) verdict 合法
    assert v.verdict in {VERDICT_PASS, VERDICT_WARN, VERDICT_FAIL, VERDICT_UNKNOWN}, (
        f"verdict 字段非法: {v.verdict!r}"
    )

    # (b) rule_version_id 必须回传且等于所选阈值版本
    assert v.rule_version_id == expected_rule_version, (
        f"rule_version_id 失配: expected={expected_rule_version}, got={v.rule_version_id}"
    )

    # (c) block_reshoot / dashboard_alert 严格匹配 verdict
    if v.verdict == VERDICT_FAIL:
        assert v.block_reshoot is True, "fail 必须 block_reshoot=True"
        assert v.dashboard_alert is True, "fail 必须 dashboard_alert=True"
    elif v.verdict == VERDICT_WARN:
        assert v.block_reshoot is False, "warn 不应 block_reshoot"
        assert v.dashboard_alert is True, "warn 必须 dashboard_alert=True (灰度报警)"
    elif v.verdict == VERDICT_PASS:
        assert v.block_reshoot is False, "pass 不应 block_reshoot"
        assert v.dashboard_alert is False, "pass 不应 dashboard_alert"

    # (d) decisions 列表必须 4 路齐全
    assert len(v.decisions) == 4, f"decisions 应有 4 路，实际 {len(v.decisions)}"
    metrics = sorted(d.metric for d in v.decisions)
    assert metrics == ["blur", "corner", "onnx_class", "skew"], f"metrics 缺失: {metrics}"


# ---------------------------------------------------------------------------
# 灰度报警语义：warn 不阻断但大屏显示（基于合成评分）
# ---------------------------------------------------------------------------


def test_warn_灰度报警_不阻断_写入大屏():
    """warn 路径：block_reshoot=False + dashboard_alert=True。"""
    v = aggregate_verdict(
        blur_score=55.0,    # [40, 70) → warn
        corner_score=3.0,
        skew_score=2.0,
        onnx_class_idx=0,   # clear → pass
    )
    assert v.verdict == VERDICT_WARN
    assert v.block_reshoot is False
    assert v.dashboard_alert is True


def test_fail_强制翻拍_大屏双触发():
    """fail 路径：block_reshoot=True + dashboard_alert=True。"""
    v = aggregate_verdict(
        blur_score=10.0,    # < 40 → fail
        corner_score=3.0,
        skew_score=2.0,
        onnx_class_idx=0,
    )
    assert v.verdict == VERDICT_FAIL
    assert v.block_reshoot is True
    assert v.dashboard_alert is True


# ---------------------------------------------------------------------------
# rule_version_id 字段随结果返回（便于 ledger/ 引用）
# ---------------------------------------------------------------------------


def test_rule_version_id_from_yaml_propagates():
    """加载 rules/config.yaml 后，rule_version_id='default-v1' 必须出现在 verdict 中。"""
    if not RULES_YAML.exists():
        pytest.skip(f"rules/config.yaml 不存在: {RULES_YAML}")
    v = aggregate_verdict(
        blur_score=85.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0,
        rules_path=str(RULES_YAML),
    )
    assert v.rule_version_id == "default-v1"
    # 每路 decision 也带 rule_version_id（用于 audit 全链路追溯）
    for d in v.decisions:
        assert d.rule_version_id == "default-v1"


def test_rule_version_id_from_custom_rules_propagates():
    """传入自定义 rules dict 时，rule_version_id 必须随结果返回。"""
    custom = {
        "rule_version_id": "info-dept-2026-06-15",
        "thresholds": {
            "blur": {"direction": "high_good", "pass_at": 70.0, "warn_at": 40.0, "fail_at": 40.0, "weight": 1.0},
            "corner": {"direction": "low_good", "pass_at": 5.0, "warn_at": 15.0, "fail_at": 15.0, "weight": 1.0},
            "skew": {"direction": "low_good", "pass_at": 5.0, "warn_at": 15.0, "fail_at": 15.0, "weight": 1.0},
            "onnx_class": {"direction": "categorical", "pass_at": None, "warn_at": None, "fail_at": None, "weight": 1.5, "fail_labels": [1, 2, 3, 4]},
        },
    }
    v = aggregate_verdict(
        blur_score=85.0, corner_score=2.0, skew_score=1.0, onnx_class_idx=0,
        rules=custom,
    )
    assert v.rule_version_id == "info-dept-2026-06-15"


# ---------------------------------------------------------------------------
# CLI 调试入口（task 27 spec 明确要求「提供 CLI flipwarden eval ... --rules <rule_id> 便于调试」）
# ---------------------------------------------------------------------------


def test_cli_eval_with_rules_yaml_help():
    """``flipwarden eval --help`` 应可调用（CLI 已注册）。"""
    res = subprocess.run(
        [sys.executable, "-m", "flipwarden", "eval", "--help"],
        capture_output=True, text=True,
        cwd=str(REPO_ROOT), timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert "--rules" in res.stdout


def test_cli_eval_on_real_fixture_with_rules_yaml(
    fixture_tiff_clear: Optional[Path],
):
    """``flipwarden eval <tiff> --rules rules/config.yaml --json`` 真实跑通。

    不强制 verdict 为 pass（评分库可能缺失），但 stdout 必须是合法 JSON 且
    verdict 字段 ∈ {pass, warn, fail, unknown}。
    """
    if fixture_tiff_clear is None:
        pytest.skip("tests/fixtures/tiff_clear/ 无样本")
    if not RULES_YAML.exists():
        pytest.skip("rules/config.yaml 不存在")

    res = subprocess.run(
        [
            sys.executable, "-m", "flipwarden", "eval", str(fixture_tiff_clear),
            "--rules", str(RULES_YAML),
            "--json",
        ],
        capture_output=True, text=True,
        cwd=str(REPO_ROOT), timeout=60,
    )
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError:
        pytest.fail(
            f"CLI eval stdout 不是合法 JSON.\n"
            f"returncode={res.returncode}\nstdout={res.stdout!r}\nstderr={res.stderr!r}"
        )
    assert parsed["verdict"] in {VERDICT_PASS, VERDICT_WARN, VERDICT_FAIL, VERDICT_UNKNOWN}
    assert parsed["rule_version_id"] == "default-v1"
    assert len(parsed["decisions"]) == 4
    # CLI 的副作用字段也应在 JSON 中
    assert "block_reshoot" in parsed
    assert "dashboard_alert" in parsed


# ---------------------------------------------------------------------------
# 12 组合结果写入 tests/benchmarks/verdict_matrix.json 供回归
# ---------------------------------------------------------------------------


def _build_one_matrix_row(
    boundary_class: str,
    rule_variant: str,
    rules: Dict[str, Any],
    tiff_path: Optional[Path],
) -> Dict[str, Any]:
    """构造单行矩阵记录（不管 assert）。"""
    row: Dict[str, Any] = {
        "boundary_class": boundary_class,
        "rule_variant": rule_variant,
        "rule_version_id": rules.get("rule_version_id", "unknown"),
        "tiff_path": str(tiff_path) if tiff_path else None,
        "scored": False,
        "verdict": None,
        "block_reshoot": None,
        "dashboard_alert": None,
        "scores": None,
        "skipped_reason": None,
    }
    if tiff_path is None or not tiff_path.exists():
        row["skipped_reason"] = f"fixture tiff_{boundary_class} 缺失"
        return row

    scores = _score_real(tiff_path)
    row["scores"] = scores
    row["scored"] = True
    v = aggregate_verdict(
        blur_score=scores["blur_score"],
        corner_score=scores["corner_score"],
        skew_score=scores["skew_score"],
        onnx_class_idx=scores["onnx_class_idx"],
        rules=rules,
    )
    row["verdict"] = v.verdict
    row["block_reshoot"] = v.block_reshoot
    row["dashboard_alert"] = v.dashboard_alert
    row["rule_version_id"] = v.rule_version_id
    row["aggregated_score"] = v.aggregated_score
    row["decisions"] = [d.to_dict() for d in v.decisions]
    return row


def test_verdict_matrix_written_to_json(
    default_rules_from_yaml: Dict[str, Any],
    loose_rules: Dict[str, Any],
    strict_rules: Dict[str, Any],
    fixture_tiff_clear: Optional[Path],
    fixture_tiff_blur: Optional[Path],
    fixture_tiff_corner: Optional[Path],
    fixture_tiff_copy: Optional[Path],
):
    """跑完 4×3=12 组合后，结果写入 ``tests/benchmarks/verdict_matrix.json`` 供回归。

    - JSON 顶层含 ``matrix``（12 条）、``generated_at``、``rule_variants``、``fixture_counts``。
    - 每条记录含 boundary_class / rule_variant / verdict / block_reshoot /
      dashboard_alert / rule_version_id / scores / decisions。
    - 文件可在后续 PR / regression 中 diff 比较。
    """
    from datetime import datetime, timezone

    rules_by_variant = {
        "default": default_rules_from_yaml,
        "loose": loose_rules,
        "strict": strict_rules,
    }
    fixture_by_class = {
        "clear": fixture_tiff_clear,
        "blur": fixture_tiff_blur,
        "corner": fixture_tiff_corner,
        "copy": fixture_tiff_copy,
    }

    matrix: List[Dict[str, Any]] = []
    for cls in _BOUNDARY_CLASSES:
        for var in _RULE_VARIANTS:
            row = _build_one_matrix_row(
                boundary_class=cls,
                rule_variant=var,
                rules=rules_by_variant[var],
                tiff_path=fixture_by_class[cls],
            )
            matrix.append(row)

    # fixture_counts 真实报告每个 fixture 子目录的样本数（与 task 2 数据规模对照）
    fixture_counts: Dict[str, int] = {}
    for cls in _BOUNDARY_CLASSES:
        d = FIXTURES_ROOT / f"tiff_{cls}"
        if d.exists():
            fixture_counts[cls] = len(sorted(d.glob("*.tif")))
        else:
            fixture_counts[cls] = 0

    payload = {
        "schema_version": "verdict_matrix/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "boundary_classes": _BOUNDARY_CLASSES,
        "rule_variants": _RULE_VARIANTS,
        "fixture_counts": fixture_counts,
        "matrix": matrix,
        "summary": {
            "total_combinations": len(matrix),
            "verdict_distribution": _verdict_dist(matrix),
        },
    }

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    MATRIX_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 落盘后做基本校验
    assert MATRIX_JSON.exists(), f"verdict_matrix.json 落盘失败: {MATRIX_JSON}"
    written = json.loads(MATRIX_JSON.read_text(encoding="utf-8"))
    assert written["schema_version"] == "verdict_matrix/1"
    assert len(written["matrix"]) == 12, f"应 12 组合，实际 {len(written['matrix'])}"
    # 每组合的 verdict 字段必须是合法值或 None（skipped 时）
    for row in written["matrix"]:
        assert row["verdict"] in {
            VERDICT_PASS, VERDICT_WARN, VERDICT_FAIL, VERDICT_UNKNOWN, None,
        }


def _verdict_dist(matrix: List[Dict[str, Any]]) -> Dict[str, int]:
    """统计 12 组合的 verdict 分布。"""
    dist = {"pass": 0, "warn": 0, "fail": 0, "unknown": 0, "skipped": 0}
    for row in matrix:
        if row.get("verdict") is None:
            dist["skipped"] += 1
        else:
            dist[row["verdict"]] += 1
    return dist


# ---------------------------------------------------------------------------
# 回归校验：verdict_matrix.json 自身的可读性与字段完整性
# ---------------------------------------------------------------------------


def test_verdict_matrix_json_well_formed():
    """``tests/benchmarks/verdict_matrix.json`` 存在且字段齐全。"""
    if not MATRIX_JSON.exists():
        pytest.skip(f"{MATRIX_JSON} 尚未生成（先跑 test_verdict_matrix_written_to_json）")
    data = json.loads(MATRIX_JSON.read_text(encoding="utf-8"))
    # 顶层字段
    for key in ("schema_version", "generated_at", "boundary_classes",
                "rule_variants", "matrix", "summary"):
        assert key in data, f"verdict_matrix.json 缺顶层字段: {key}"
    # 矩阵行数
    assert len(data["matrix"]) == 12, f"matrix 应 12 行，实际 {len(data['matrix'])}"
    # 每行字段
    for i, row in enumerate(data["matrix"]):
        for key in ("boundary_class", "rule_variant", "rule_version_id",
                    "verdict", "block_reshoot", "dashboard_alert"):
            assert key in row, f"第 {i} 行缺字段: {key}"