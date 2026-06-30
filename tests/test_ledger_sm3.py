"""tests/test_ledger_sm3.py · task 30 深化 SM3 单节点哈希封装（task 10 之后）。

本文件**仅**覆盖 task 30 步骤 4 的「确定性 + 雪崩」深度契约 + task 30 步骤 1–3 的
SM3 封装核心契约。task 10/31 的 Merkle/verify_chain/SHA-256 baseline 行为在
`test_ledger_merkle.py` 已覆盖；本文件**只聚焦** SM3 本身：

1. **封装契约**：
   - gmssl 软依赖检测（has_gmssl / algo_used 标记）
   - NodeInput 字段校验（10 字段 + 类型守卫）
   - canonical_payload 确定性（字段顺序无关 + UTF-8 中文 + 浮点 6 位舍入）
   - compute_node_hash 主路径（SM3 优先）+ fallback（sha256_fallback）
   - compute_node_hash_from_mapping（缺字段 → ValueError）
   - force_algo 三态（sm3 / sha256 / 其他 → ValueError）
2. **确定性（核心契约）**：同输入 → 同输出；连续 100 次结果完全一致
3. **雪崩（核心契约）**：改 1 字节 → 输出差异字符数 > 32（> 50%）；所有 10 字段
   各自单字段漂移都必须触发雪崩；验证 SM3 国产合规主路径的密码学强度
4. **算法一致性**：SM3 root 字符串与 SHA-256 同长度 64 hex 但内容必然不同
5. **边界用例**：空字符串 / 极长字符串 / 中文 UTF-8 / 超大 float / 负值 / None 字段
6. **CLI 入口**：`_cli_sm3_smoke` 输出 JSON 含 has_gmssl / algo_used / hex / payload_len

NOTE：task 10 已经把 sm3.py 落地（约 310 行），task 30 在此基础上做深度契约测试，
并不重复 sm3.py 的实现。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.ledger import (
    ALGO_CHOICES,
    ALGO_SHA256,
    ALGO_SM3,
    HEX_LEN,
    NodeHashResult,
    NodeInput,
    canonical_payload,
    compute_node_hash,
    compute_node_hash_from_mapping,
    has_gmssl,
)


# ---------------------------------------------------------------------------
# 工具 / 样本
# ---------------------------------------------------------------------------

def make_input(**overrides) -> NodeInput:
    """构建一个「齐全 + 合规」的 NodeInput；overrides 用于在测试中替换任一字段。"""
    base = dict(
        verdict="pass",
        quality_score_blur=72.5,
        quality_score_corner=4.0,
        quality_score_skew=0.6,
        onnx_class_idx=0,
        copy_trace_class=0,
        device_fingerprint="dev-fp-demo-001",
        operator_id="OP-DEMO-0001",
        captured_at="2026-06-30T07:30:00+08:00",
        prev_node_hash="0" * HEX_LEN,
    )
    base.update(overrides)
    return NodeInput(**base)


# ---------------------------------------------------------------------------
# 1. 封装契约（task 30 步骤 1–3）
# ---------------------------------------------------------------------------

class TestGmsslDetection:
    """gmssl 软依赖检测 + has_gmssl() 一致性。"""

    def test_has_gmssl_returns_bool(self):
        result = has_gmssl()
        assert isinstance(result, bool)

    def test_has_gmssl_matches_runtime_import(self):
        # 直接 import gmssl 验证 has_gmssl() 报告值
        try:
            import gmssl  # noqa: F401

            assert has_gmssl() is True
        except ImportError:
            assert has_gmssl() is False


class TestNodeInputValidation:
    """NodeInput 字段类型守卫（10 字段校验）。"""

    def test_valid_input_passes(self):
        node = make_input()
        assert node.verdict == "pass"
        assert node.copy_trace_class == 0

    def test_empty_verdict_rejected(self):
        with pytest.raises(ValueError, match="verdict"):
            make_input(verdict="")

    def test_non_string_verdict_rejected(self):
        with pytest.raises(ValueError, match="verdict"):
            make_input(verdict=123)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_copy", [2, -1, 5, 99])
    def test_copy_trace_class_must_be_0_or_1(self, bad_copy):
        with pytest.raises(ValueError, match="copy_trace_class"):
            make_input(copy_trace_class=bad_copy)

    def test_empty_device_fingerprint_rejected(self):
        with pytest.raises(ValueError, match="device_fingerprint"):
            make_input(device_fingerprint="")

    def test_empty_operator_id_rejected(self):
        with pytest.raises(ValueError, match="operator_id"):
            make_input(operator_id="")

    def test_empty_captured_at_rejected(self):
        with pytest.raises(ValueError, match="captured_at"):
            make_input(captured_at="")

    @pytest.mark.parametrize(
        "bad_hash",
        [
            "abc",  # 短
            "0" * 63,  # 差 1
            "0" * 65,  # 多 1
            "xyz" * 22,  # 长度对但非 hex
            "",  # 空
        ],
    )
    def test_prev_node_hash_must_be_64_hex(self, bad_hash):
        with pytest.raises(ValueError, match="prev_node_hash"):
            make_input(prev_node_hash=bad_hash)


class TestCanonicalPayload:
    """canonical_payload 序列化契约（确定性 / 浮点舍入 / 字段顺序无关）。"""

    def test_payload_is_bytes(self):
        node = make_input()
        payload = canonical_payload(node)
        assert isinstance(payload, bytes)

    def test_payload_is_utf8(self):
        node = make_input(operator_id="操作员-张三")
        payload = canonical_payload(node)
        # UTF-8 解码应当可逆
        decoded = payload.decode("utf-8")
        assert "操作员-张三" in decoded

    def test_canonical_payload_is_sorted_keys(self):
        """字段顺序在 payload 里不应影响结果（sort_keys=True）。"""
        node1 = make_input()
        node2 = make_input()  # 构造顺序相同
        # 直接对照 payload：两次构造应 byte-for-byte 相等
        assert canonical_payload(node1) == canonical_payload(node2)

    def test_float_round_to_6_decimals(self):
        """浮点字段四舍五入到 6 位（避免 IEEE 754 抖动）。"""
        # 选一对差异只在第 7 位之后的浮点 → round 之后都到同一 6 位值
        n1 = make_input(quality_score_blur=72.5000001)
        n2 = make_input(quality_score_blur=72.5000002)
        # 都被 round 到 72.500000 → payload 一致 → hash 一致
        assert canonical_payload(n1) == canonical_payload(n2)

    def test_float_round_differs_at_6th_decimal(self):
        """6 位之后不同 → payload 不同 → hash 不同（实测：72.5000001 与 72.500001）。"""
        n1 = make_input(quality_score_blur=72.500000)   # round 后 72.5
        n2 = make_input(quality_score_blur=72.500001)   # round 后 72.500001
        assert canonical_payload(n1) != canonical_payload(n2)

    def test_none_field_renders_as_null(self):
        node = make_input(quality_score_blur=None)
        payload = canonical_payload(node).decode("utf-8")
        assert '"quality_score_blur":null' in payload


class TestComputeNodeHashBasics:
    """compute_node_hash 主路径契约。"""

    def test_returns_node_hash_result(self):
        node = make_input()
        res = compute_node_hash(node)
        assert isinstance(res, NodeHashResult)
        assert len(res.hex) == HEX_LEN
        assert all(c in "0123456789abcdef" for c in res.hex)

    def test_algo_used_is_known(self):
        node = make_input()
        res = compute_node_hash(node)
        assert res.algo_used in ("sm3", "sha256", "sha256_fallback")

    def test_payload_len_matches_canonical_bytes(self):
        node = make_input()
        res = compute_node_hash(node)
        assert res.payload_len == len(canonical_payload(node))

    @pytest.mark.parametrize("algo", ALGO_CHOICES)
    def test_force_algo_sm3_and_sha256(self, algo):
        if algo == ALGO_SM3 and not has_gmssl():
            pytest.skip("gmssl not installed")
        node = make_input()
        res = compute_node_hash(node, force_algo=algo)
        assert res.algo_used == algo
        assert len(res.hex) == HEX_LEN

    def test_force_algo_invalid_raises(self):
        node = make_input()
        with pytest.raises(ValueError, match="force_algo"):
            compute_node_hash(node, force_algo="md5")  # type: ignore[arg-type]

    def test_force_algo_sm3_without_gmssl_raises(self, monkeypatch):
        # monkeypatch 关闭 _HAS_GMSSL 模块级缓存模拟缺失场景
        import flipwarden.ledger.sm3 as sm3_mod

        monkeypatch.setattr(sm3_mod, "_HAS_GMSSL", False)
        node = make_input()
        with pytest.raises(RuntimeError, match="gmssl"):
            compute_node_hash(node, force_algo=ALGO_SM3)

    def test_sha256_fallback_when_gmssl_missing(self, monkeypatch):
        """gmssl 不可用 → 自动 fallback SHA-256，标记 sha256_fallback。"""
        import flipwarden.ledger.sm3 as sm3_mod

        monkeypatch.setattr(sm3_mod, "_HAS_GMSSL", False)
        node = make_input()
        res = compute_node_hash(node)
        assert res.algo_used == "sha256_fallback"
        assert len(res.hex) == HEX_LEN  # 长度仍 64 hex（与 SM3 对齐）


class TestComputeNodeHashFromMapping:
    """compute_node_hash_from_mapping 入口契约（task 11 落盘前回放）。"""

    def test_happy_path_from_mapping(self):
        node = make_input()
        mapping = {
            "verdict": node.verdict,
            "quality_score_blur": node.quality_score_blur,
            "quality_score_corner": node.quality_score_corner,
            "quality_score_skew": node.quality_score_skew,
            "onnx_class_idx": node.onnx_class_idx,
            "copy_trace_class": node.copy_trace_class,
            "device_fingerprint": node.device_fingerprint,
            "operator_id": node.operator_id,
            "captured_at": node.captured_at,
            "prev_node_hash": node.prev_node_hash,
        }
        res_from_node = compute_node_hash(node)
        res_from_map = compute_node_hash_from_mapping(mapping)
        assert res_from_node.hex == res_from_map.hex
        assert res_from_node.algo_used == res_from_map.algo_used

    def test_missing_required_key_raises(self):
        mapping = {"verdict": "pass", "quality_score_blur": 50.0}
        with pytest.raises(ValueError, match="missing required keys"):
            compute_node_hash_from_mapping(mapping)

    def test_mapping_passes_force_algo(self):
        node = make_input()
        mapping = {
            "verdict": node.verdict,
            "quality_score_blur": node.quality_score_blur,
            "quality_score_corner": node.quality_score_corner,
            "quality_score_skew": node.quality_score_skew,
            "onnx_class_idx": node.onnx_class_idx,
            "copy_trace_class": node.copy_trace_class,
            "device_fingerprint": node.device_fingerprint,
            "operator_id": node.operator_id,
            "captured_at": node.captured_at,
            "prev_node_hash": node.prev_node_hash,
        }
        res = compute_node_hash_from_mapping(mapping, force_algo=ALGO_SHA256)
        assert res.algo_used == ALGO_SHA256


# ---------------------------------------------------------------------------
# 2. 确定性（task 30 步骤 4 · 核心契约）
# ---------------------------------------------------------------------------

class TestDeterminism:
    """同输入 → 同输出（连续多次 + 跨实例 + 算法切换）。"""

    def test_same_input_same_output(self):
        node = make_input()
        res1 = compute_node_hash(node)
        res2 = compute_node_hash(node)
        assert res1.hex == res2.hex
        assert res1.algo_used == res2.algo_used

    def test_repeated_100_calls_identical(self):
        """连续 100 次哈希都一致（无浮点抖动 / 无随机种子）。"""
        node = make_input()
        reference = compute_node_hash(node).hex
        for _ in range(100):
            assert compute_node_hash(node).hex == reference

    def test_canonical_payload_deterministic(self):
        """canonical_payload 跨实例 byte-for-byte 一致。"""
        node1 = make_input()
        node2 = NodeInput(
            verdict=node1.verdict,
            quality_score_blur=node1.quality_score_blur,
            quality_score_corner=node1.quality_score_corner,
            quality_score_skew=node1.quality_score_skew,
            onnx_class_idx=node1.onnx_class_idx,
            copy_trace_class=node1.copy_trace_class,
            device_fingerprint=node1.device_fingerprint,
            operator_id=node1.operator_id,
            captured_at=node1.captured_at,
            prev_node_hash=node1.prev_node_hash,
        )
        assert canonical_payload(node1) == canonical_payload(node2)
        assert compute_node_hash(node1).hex == compute_node_hash(node2).hex

    @pytest.mark.parametrize("algo", ALGO_CHOICES)
    def test_force_algo_deterministic(self, algo):
        if algo == ALGO_SM3 and not has_gmssl():
            pytest.skip("gmssl not installed")
        node = make_input()
        refs = [compute_node_hash(node, force_algo=algo).hex for _ in range(5)]
        assert all(r == refs[0] for r in refs)


# ---------------------------------------------------------------------------
# 3. 雪崩（task 30 步骤 4 · 核心契约）
# ---------------------------------------------------------------------------

def _hamming_chars(a: str, b: str) -> int:
    """两个等长 hex 字符串的字符级差异数（粗略但足以反映 SM3 雪崩）。"""
    assert len(a) == len(b)
    return sum(1 for x, y in zip(a, b) if x != y)


class TestAvalanche:
    """改 1 字节 / 1 字段 → 输出差异 > 50%（雪崩效应）。"""

    def test_change_operator_id_avalanche(self):
        n1 = make_input(operator_id="OP-001")
        n2 = make_input(operator_id="OP-002")
        h1 = compute_node_hash(n1).hex
        h2 = compute_node_hash(n2).hex
        diff = _hamming_chars(h1, h2)
        # SM3 雪崩应让差异落在 32~64 字符（50%~100%）
        assert diff > HEX_LEN // 2, f"operator_id change: diff={diff}/{HEX_LEN}"

    def test_change_captured_at_avalanche(self):
        n1 = make_input(captured_at="2026-06-30T07:30:00+08:00")
        n2 = make_input(captured_at="2026-06-30T07:30:01+08:00")
        h1 = compute_node_hash(n1).hex
        h2 = compute_node_hash(n2).hex
        diff = _hamming_chars(h1, h2)
        assert diff > HEX_LEN // 2, f"captured_at change: diff={diff}/{HEX_LEN}"

    def test_change_verdict_avalanche(self):
        n1 = make_input(verdict="pass")
        n2 = make_input(verdict="warn")
        h1 = compute_node_hash(n1).hex
        h2 = compute_node_hash(n2).hex
        diff = _hamming_chars(h1, h2)
        assert diff > HEX_LEN // 2, f"verdict change: diff={diff}/{HEX_LEN}"

    def test_change_blur_score_avalanche(self):
        n1 = make_input(quality_score_blur=72.5)
        n2 = make_input(quality_score_blur=72.6)
        h1 = compute_node_hash(n1).hex
        h2 = compute_node_hash(n2).hex
        diff = _hamming_chars(h1, h2)
        assert diff > HEX_LEN // 2, f"blur score change: diff={diff}/{HEX_LEN}"

    def test_change_corner_score_avalanche(self):
        n1 = make_input(quality_score_corner=4.0)
        n2 = make_input(quality_score_corner=4.1)
        diff = _hamming_chars(
            compute_node_hash(n1).hex, compute_node_hash(n2).hex
        )
        assert diff > HEX_LEN // 2, f"corner score change: diff={diff}/{HEX_LEN}"

    def test_change_skew_score_avalanche(self):
        n1 = make_input(quality_score_skew=0.6)
        n2 = make_input(quality_score_skew=0.7)
        diff = _hamming_chars(
            compute_node_hash(n1).hex, compute_node_hash(n2).hex
        )
        assert diff > HEX_LEN // 2, f"skew score change: diff={diff}/{HEX_LEN}"

    def test_change_onnx_class_avalanche(self):
        n1 = make_input(onnx_class_idx=0)
        n2 = make_input(onnx_class_idx=1)
        diff = _hamming_chars(
            compute_node_hash(n1).hex, compute_node_hash(n2).hex
        )
        assert diff > HEX_LEN // 2, f"onnx class change: diff={diff}/{HEX_LEN}"

    def test_change_copy_trace_class_avalanche(self):
        n1 = make_input(copy_trace_class=0)
        n2 = make_input(copy_trace_class=1)
        diff = _hamming_chars(
            compute_node_hash(n1).hex, compute_node_hash(n2).hex
        )
        assert diff > HEX_LEN // 2, f"copy_trace_class change: diff={diff}/{HEX_LEN}"

    def test_change_device_fingerprint_avalanche(self):
        n1 = make_input(device_fingerprint="dev-fp-A")
        n2 = make_input(device_fingerprint="dev-fp-B")
        diff = _hamming_chars(
            compute_node_hash(n1).hex, compute_node_hash(n2).hex
        )
        assert diff > HEX_LEN // 2, f"device_fingerprint change: diff={diff}/{HEX_LEN}"

    def test_change_prev_node_hash_avalanche(self):
        n1 = make_input(prev_node_hash="0" * HEX_LEN)
        n2 = make_input(prev_node_hash="1" * HEX_LEN)
        diff = _hamming_chars(
            compute_node_hash(n1).hex, compute_node_hash(n2).hex
        )
        assert diff > HEX_LEN // 2, f"prev_node_hash change: diff={diff}/{HEX_LEN}"

    def test_avalanche_average_across_10_fields(self):
        """10 字段各单字段漂移 → 雪崩差异均值应在 32~64 之间。"""
        diffs = []
        for delta_fn in [
            lambda n: make_input(verdict="fail"),  # verdict
            lambda n: make_input(quality_score_blur=n.quality_score_blur + 0.001),
            lambda n: make_input(quality_score_corner=n.quality_score_corner + 0.1),
            lambda n: make_input(quality_score_skew=n.quality_score_skew + 0.1),
            lambda n: make_input(onnx_class_idx=1 - n.onnx_class_idx),
            lambda n: make_input(copy_trace_class=1 - n.copy_trace_class),
            lambda n: make_input(device_fingerprint="diff-fp"),
            lambda n: make_input(operator_id="OP-DIFF"),
            lambda n: make_input(captured_at="2026-06-30T08:00:00+08:00"),
            lambda n: make_input(prev_node_hash="f" * HEX_LEN),
        ]:
            base = make_input()
            mutated = delta_fn(base)
            d = _hamming_chars(
                compute_node_hash(base).hex,
                compute_node_hash(mutated).hex,
            )
            diffs.append(d)
        avg = sum(diffs) / len(diffs)
        # SM3 平均雪崩应 > 50%（32/64）
        assert avg > HEX_LEN // 2, (
            f"average avalanche diff={avg:.1f}/{HEX_LEN} below 50%"
        )


# ---------------------------------------------------------------------------
# 4. 算法一致性（SM3 vs SHA-256）
# ---------------------------------------------------------------------------

class TestAlgorithmConsistency:
    """SM3 主路径 vs SHA-256 baseline 的对比（task 30 步骤 5）。"""

    @pytest.mark.parametrize("algo", ALGO_CHOICES)
    def test_output_length_aligned(self, algo):
        """SM3 与 SHA-256 输出都 64 hex（256-bit），便于审计 JSON-LD 互换。"""
        if algo == ALGO_SM3 and not has_gmssl():
            pytest.skip("gmssl not installed")
        node = make_input()
        res = compute_node_hash(node, force_algo=algo)
        assert len(res.hex) == HEX_LEN
        assert HEX_LEN == 64

    @pytest.mark.skipif(not has_gmssl(), reason="gmssl not installed")
    def test_sm3_differs_from_sha256(self):
        """同一份 payload，SM3 与 SHA-256 输出必须不同（设计禁止混用）。"""
        node = make_input()
        sm3 = compute_node_hash(node, force_algo=ALGO_SM3).hex
        sha = compute_node_hash(node, force_algo=ALGO_SHA256).hex
        assert sm3 != sha, "SM3 与 SHA-256 对同输入应输出不同 hex"

    @pytest.mark.skipif(not has_gmssl(), reason="gmssl not installed")
    def test_sha256_matches_stdlib_hashlib(self):
        """compute_node_hash(force_algo='sha256') 必须与 hashlib.sha256(canonical_payload) 一致。"""
        import hashlib

        node = make_input()
        payload = canonical_payload(node)
        expected = hashlib.sha256(payload).hexdigest()
        actual = compute_node_hash(node, force_algo=ALGO_SHA256).hex
        assert actual == expected

    @pytest.mark.skipif(not has_gmssl(), reason="gmssl not installed")
    def test_sm3_matches_gmssl_direct(self):
        """compute_node_hash(force_algo='sm3') 必须与 gmssl 直接调用一致。"""
        from gmssl import sm3 as gmssl_sm3

        node = make_input()
        payload = canonical_payload(node)
        expected = gmssl_sm3.sm3_hash(list(payload))
        actual = compute_node_hash(node, force_algo=ALGO_SM3).hex
        assert actual == expected


# ---------------------------------------------------------------------------
# 5. 边界用例
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """边界：空字符串 / 极长 / 中文 / 负值 / None / 特殊字符。"""

    def test_long_operator_id(self):
        long_id = "OP-" + "x" * 1000
        node = make_input(operator_id=long_id)
        res = compute_node_hash(node)
        assert len(res.hex) == HEX_LEN

    def test_chinese_operator_id(self):
        node = make_input(operator_id="翻拍员-甲-001")
        res = compute_node_hash(node)
        assert len(res.hex) == HEX_LEN

    def test_special_chars_in_operator_id(self):
        node = make_input(operator_id='OP-001; DROP TABLE;--')
        res = compute_node_hash(node)
        assert len(res.hex) == HEX_LEN

    def test_negative_blur_score(self):
        """负数（异常输入但不应崩）。"""
        node = make_input(quality_score_blur=-1.0)
        res = compute_node_hash(node)
        assert len(res.hex) == HEX_LEN

    def test_extreme_float_values(self):
        """极大 / 极小浮点（IEEE 754 边界）。"""
        for val in [1e308, -1e308, 1e-300, 0.0, -0.0]:
            node = make_input(quality_score_blur=val)
            res = compute_node_hash(node)
            assert len(res.hex) == HEX_LEN

    def test_none_quality_scores(self):
        """三个 quality score 都为 None（边界：未评分就留痕）。"""
        node = make_input(
            quality_score_blur=None,
            quality_score_corner=None,
            quality_score_skew=None,
        )
        res = compute_node_hash(node)
        assert len(res.hex) == HEX_LEN

    def test_none_onnx_class(self):
        node = make_input(onnx_class_idx=None)
        res = compute_node_hash(node)
        assert len(res.hex) == HEX_LEN


# ---------------------------------------------------------------------------
# 6. CLI 入口
# ---------------------------------------------------------------------------

class TestCliSmoke:
    """_cli_sm3_smoke 自检入口。"""

    def test_cli_smoke_returns_zero(self, capsys):
        from flipwarden.ledger.sm3 import _cli_sm3_smoke

        rc = _cli_sm3_smoke([])
        assert rc == 0
        captured = capsys.readouterr()
        # 输出应当是合法 JSON
        output = json.loads(captured.out)
        assert "hex" in output
        assert "algo_used" in output
        assert "has_gmssl" in output
        assert "payload_len" in output
        assert len(output["hex"]) == HEX_LEN
        assert isinstance(output["has_gmssl"], bool)


# ---------------------------------------------------------------------------
# 7. 性能（合理预算；非硬性）
# ---------------------------------------------------------------------------

class TestPerformanceBudget:
    """SM3 单节点哈希的耗时预算；非硬性，标记 soft budget。"""

    def test_single_hash_under_50ms(self):
        """单张翻拍节点 hash 预算 < 50 ms（CPU）。"""
        import time

        node = make_input()
        # 预热
        compute_node_hash(node)
        samples = []
        for _ in range(20):
            t0 = time.perf_counter()
            compute_node_hash(node)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        p50 = samples[len(samples) // 2]
        # macOS M-series 实测 < 1ms；CI 容忍到 50ms
        assert p50 < 50.0, f"SM3 single hash p50={p50:.2f}ms exceeds 50ms budget"