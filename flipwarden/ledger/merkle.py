"""Merkle 批量节点构造 + 根计算 + verify_chain 自校验。

设计要点（与 task 10 步骤严格对齐）：
- **节点批量构造**：每张 TIFF 一个 leaf（hash 由 `ledger.sm3.compute_node_hash` 给出），
  形成有序 list。
- **内部节点**：把左右子节点拼接后再次 hash（与 leaf 同算法；task 30/31 深化）。
- **奇数叶子处理**：复制最后一个 leaf 配对（Bitcoin 风格），避免批次末段 silent zero。
- **`compute_root(node_list)`**：纯函数；返回 64 hex + 算法标识。
- **`verify_chain(leaf, path, expected_root)`**：自校验路径 + 错误位置诊断
  （返回结构化结果，便于审计导出脚本 task 14 直接 JSON 序列化）。
- **算法支持**：`sm3` / `sha256`；不允许混用（同一棵树必须同一算法）。

NOTE：本模块不读 / 写 SQLite 与文件系统；纯计算。task 11/32 的
ledger/store.py 会消费 `compute_root` 与 `MerklePath`，把 Merkle 根写入 SQLite
并附在批次末节点；task 14 的 export/verify_chain.py 会消费 `verify_chain`
做离线自校验。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

from .sm3 import (
    ALGO_CHOICES,
    ALGO_SHA256,
    ALGO_SM3,
    HEX_LEN,
    NodeHashResult,
    has_gmssl,
)

# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------

class Dir(str, Enum):
    """Merkle 证明路径中 sibling 节点相对于当前节点的方位。

    LEFT = sibling 在左；上推时拼成 HASH(sibling || current)
    RIGHT = sibling 在右；上推时拼成 HASH(current || sibling)
    """

    LEFT = "L"
    RIGHT = "R"


@dataclass(frozen=True)
class MerkleStep:
    """Merkle 证明路径上的一步。"""

    sibling_hex: str
    direction: Dir

    def to_dict(self) -> dict:
        return {"sibling_hex": self.sibling_hex, "direction": self.direction.value}


@dataclass(frozen=True)
class MerklePath:
    """单 leaf 到根的完整证明路径。

    含叶子索引（用于 verify_chain 报告错误位置）+ 算法标识 + 步骤列表。
    """

    leaf_index: int
    leaf_hex: str
    root_hex: str
    algo: str
    steps: Tuple[MerkleStep, ...]

    def to_dict(self) -> dict:
        return {
            "leaf_index": self.leaf_index,
            "leaf_hex": self.leaf_hex,
            "root_hex": self.root_hex,
            "algo": self.algo,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class VerifyResult:
    """verify_chain 自校验结果。

    task 31 深化字段：leaf_index / failed_step / total_steps 给出
    「明确错误位置」——审计导出包（task 14）能直接定位
    「批次中第几张 TIFF + 路径第几步」不匹配。
    """

    passed: bool
    leaf_hex: str
    expected_root_hex: str
    computed_root_hex: str
    error: Optional[str] = None  # 失败时的可读错误（含错误发生位置）
    algo: str = ""
    # task 31 step 4：明确错误位置
    leaf_index: int = -1        # 叶子在批次中的位置（-1 = 未提供）
    failed_step: int = -1       # 错误发生于路径的第几步（-1 = 整条链不一致 / leaf_hex 不匹配）
    total_steps: int = 0        # 路径总步数（0 = 单 leaf 链 / 未提供 path）

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "leaf_hex": self.leaf_hex,
            "expected_root_hex": self.expected_root_hex,
            "computed_root_hex": self.computed_root_hex,
            "error": self.error,
            "algo": self.algo,
            "leaf_index": self.leaf_index,
            "failed_step": self.failed_step,
            "total_steps": self.total_steps,
        }

    def error_location(self) -> str:
        """人类可读的「错误位置」短句；用于审计报告与日志。"""
        if self.passed:
            return "ok"
        if self.leaf_index < 0 and self.failed_step < 0:
            return "unknown"
        if self.failed_step < 0:
            return f"leaf_index={self.leaf_index}"
        return f"leaf_index={self.leaf_index}, step={self.failed_step}/{self.total_steps}"


# ---------------------------------------------------------------------------
# 哈希原语（与 ledger/sm3 同源；不在 sm3.py 里复用以避免循环）
# ---------------------------------------------------------------------------

def _sm3_hex(data: bytes) -> str:
    from gmssl import sm3 as _sm3

    return _sm3.sm3_hash(list(data))


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_pair(left_hex: str, right_hex: str, algo: str) -> str:
    """拼接两个 hex 节点后再次 hash；统一输入域 = bytes。"""
    pair = bytes.fromhex(left_hex) + bytes.fromhex(right_hex)
    if algo == ALGO_SM3:
        return _sm3_hex(pair)
    if algo == ALGO_SHA256:
        return _sha256_hex(pair)
    raise ValueError(f"algo must be one of {ALGO_CHOICES}, got {algo!r}")


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def _validate_hex(hex_str: str, *, label: str) -> None:
    if not isinstance(hex_str, str) or len(hex_str) != HEX_LEN:
        raise ValueError(f"{label} must be a {HEX_LEN}-hex string")
    try:
        int(hex_str, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be valid hex: {hex_str!r}") from exc


def _validate_algo(algo: str) -> str:
    a = algo.lower()
    if a not in ALGO_CHOICES:
        raise ValueError(f"algo must be one of {ALGO_CHOICES}, got {algo!r}")
    if a == ALGO_SM3 and not has_gmssl():
        raise RuntimeError(
            "algo='sm3' requested but gmssl is not installed; "
            "install gmssl or use algo='sha256'"
        )
    return a


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def compute_root(
    node_list: Sequence[str],
    *,
    algo: str = ALGO_SM3,
) -> NodeHashResult:
    """把一组 leaf hash 折叠成 Merkle 根。

    Args:
        node_list: 每张 TIFF 一个 64-hex leaf hash（list / tuple 均可；空 → ValueError）
        algo: "sm3" 或 "sha256"；与 leaf 必须同源（同一棵树必须同一算法）

    Returns:
        NodeHashResult(hex=根, algo_used=algo, payload_len=...)

    奇数叶子处理：复制最后一个配对（Bitcoin 风格；确定性 + 避免 silent zero）。
    """
    if not node_list:
        raise ValueError("node_list must be non-empty")
    use_algo = _validate_algo(algo)
    leaves = list(node_list)
    for i, h in enumerate(leaves):
        _validate_hex(h, label=f"node_list[{i}]")

    # payload_len 记入「原始叶子数」便于审计理解深度
    payload_len = len(leaves)
    level = leaves[:]
    while len(level) > 1:
        nxt: List[str] = []
        i = 0
        n = len(level)
        while i < n:
            if i + 1 < n:
                nxt.append(_hash_pair(level[i], level[i + 1], use_algo))
                i += 2
            else:
                # 奇数末段：复制最后一片（Bitcoin 约定；确定性）
                nxt.append(_hash_pair(level[i], level[i], use_algo))
                i += 1
        level = nxt

    return NodeHashResult(hex=level[0], algo_used=use_algo, payload_len=payload_len)


def _build_path_levels(node_list: Sequence[str], algo: str) -> List[List[str]]:
    """逐层建表（含奇数叶子复制策略），供 build_path 用。"""
    use_algo = _validate_algo(algo)
    for i, h in enumerate(node_list):
        _validate_hex(h, label=f"node_list[{i}]")
    levels: List[List[str]] = [list(node_list)]
    while len(levels[-1]) > 1:
        prev = levels[-1]
        nxt: List[str] = []
        i = 0
        n = len(prev)
        while i < n:
            if i + 1 < n:
                nxt.append(_hash_pair(prev[i], prev[i + 1], use_algo))
                i += 2
            else:
                nxt.append(_hash_pair(prev[i], prev[i], use_algo))
                i += 1
        levels.append(nxt)
    return levels


def build_path(
    leaf_index: int,
    node_list: Sequence[str],
    *,
    algo: str = ALGO_SM3,
) -> MerklePath:
    """构造单 leaf 到根的 Merkle 证明路径。

    Args:
        leaf_index: 叶子在 node_list 中的索引（0-based）
        node_list: 同 compute_root 的叶子列表
        algo: 同 compute_root

    Returns:
        MerklePath（含 root_hex + steps）

    Raises:
        ValueError: leaf_index 越界 / 字段非法
    """
    if not node_list:
        raise ValueError("node_list must be non-empty")
    if not (0 <= leaf_index < len(node_list)):
        raise ValueError(
            f"leaf_index {leaf_index} out of range [0, {len(node_list)})"
        )
    use_algo = _validate_algo(algo)
    levels = _build_path_levels(node_list, use_algo)
    root_hex = levels[-1][0]
    current_idx = leaf_index
    leaf_hex = node_list[leaf_index]
    steps: List[MerkleStep] = []

    for level in levels[:-1]:
        if current_idx % 2 == 0:
            # sibling 在右
            sibling_idx = current_idx + 1
            if sibling_idx >= len(level):
                # 奇数末段：复制自己
                sibling_hex = level[current_idx]
            else:
                sibling_hex = level[sibling_idx]
            direction = Dir.RIGHT
        else:
            # sibling 在左
            sibling_idx = current_idx - 1
            sibling_hex = level[sibling_idx]
            direction = Dir.LEFT
        steps.append(MerkleStep(sibling_hex=sibling_hex, direction=direction))
        current_idx //= 2

    return MerklePath(
        leaf_index=leaf_index,
        leaf_hex=leaf_hex,
        root_hex=root_hex,
        algo=use_algo,
        steps=tuple(steps),
    )


def verify_chain(
    leaf_hex: str,
    path: MerklePath,
    expected_root_hex: str,
) -> VerifyResult:
    """用 Merkle 路径重算根并与 expected_root_hex 对比；输出结构化结果。

    关键诊断：失败时 `error` 字段含「在哪一步、哪一 sibling 不匹配」的可读信息，
    便于审计导出包（task 14）在 verify_chain.py 自校验脚本里直接报告。

    task 31 深化：VerifyResult 增加 `leaf_index` / `failed_step` / `total_steps`
    三个字段，明确错误位置——审计包能直接定位「批次中第几张 TIFF + 路径第几步」
    不匹配，无需解析 `error` 字符串。

    算法：与 path.algo 保持一致；不会自动尝试对侧算法。
    """
    _validate_hex(leaf_hex, label="leaf_hex")
    _validate_hex(expected_root_hex, label="expected_root_hex")
    total_steps = len(path.steps)
    leaf_idx = path.leaf_index
    if path.leaf_hex.lower() != leaf_hex.lower():
        return VerifyResult(
            passed=False,
            leaf_hex=leaf_hex,
            expected_root_hex=expected_root_hex,
            computed_root_hex="",
            algo=path.algo,
            error=(
                f"leaf_hex mismatch at leaf_index={leaf_idx}: "
                f"path expects {path.leaf_hex!r}, got {leaf_hex!r}"
            ),
            leaf_index=leaf_idx,
            failed_step=-1,
            total_steps=total_steps,
        )
    algo = _validate_algo(path.algo)
    current = leaf_hex
    for step_idx, step in enumerate(path.steps):
        _validate_hex(step.sibling_hex, label=f"steps[{step_idx}].sibling_hex")
        if step.direction == Dir.RIGHT:
            new = _hash_pair(current, step.sibling_hex, algo)
        elif step.direction == Dir.LEFT:
            new = _hash_pair(step.sibling_hex, current, algo)
        else:
            return VerifyResult(
                passed=False,
                leaf_hex=leaf_hex,
                expected_root_hex=expected_root_hex,
                computed_root_hex="",
                algo=algo,
                error=(
                    f"steps[{step_idx}].direction invalid at "
                    f"leaf_index={leaf_idx}: {step.direction!r}"
                ),
                leaf_index=leaf_idx,
                failed_step=step_idx,
                total_steps=total_steps,
            )
        current = new
    if current.lower() != expected_root_hex.lower():
        return VerifyResult(
            passed=False,
            leaf_hex=leaf_hex,
            expected_root_hex=expected_root_hex,
            computed_root_hex=current,
            algo=algo,
            error=(
                f"computed root mismatch at leaf_index={leaf_idx} "
                f"step={total_steps}/{total_steps}: "
                f"expected {expected_root_hex!r}, got {current!r}"
            ),
            leaf_index=leaf_idx,
            failed_step=total_steps,  # 根不一致 = 路径最后一步不通过
            total_steps=total_steps,
        )
    return VerifyResult(
        passed=True,
        leaf_hex=leaf_hex,
        expected_root_hex=expected_root_hex,
        computed_root_hex=current,
        algo=algo,
        leaf_index=leaf_idx,
        failed_step=-1,
        total_steps=total_steps,
    )


def verify_chain_from_dicts(
    leaf_hex: str,
    path_dict: dict,
    expected_root_hex: str,
) -> VerifyResult:
    """接受 dict 入口；便于 task 14 export/verify_chain.py 反序列化审计包。"""
    steps_raw = path_dict.get("steps", [])
    if not isinstance(steps_raw, list):
        raise ValueError("path.steps must be a list")
    steps = tuple(
        MerkleStep(
            sibling_hex=str(s["sibling_hex"]),
            direction=Dir(str(s["direction"]).upper()),
        )
        for s in steps_raw
    )
    path = MerklePath(
        leaf_index=int(path_dict["leaf_index"]),
        leaf_hex=str(path_dict["leaf_hex"]),
        root_hex=str(path_dict["root_hex"]),
        algo=str(path_dict["algo"]),
        steps=steps,
    )
    return verify_chain(leaf_hex, path, expected_root_hex)


# ---------------------------------------------------------------------------
# 自检 / CLI
# ---------------------------------------------------------------------------

def _cli_merkle_smoke(args: list[str]) -> int:
    """`flipwarden ledger merkle-smoke` · 一次性 4 leaf → root 演示。"""
    leaves = [
        "a" * HEX_LEN,
        "b" * HEX_LEN,
        "c" * HEX_LEN,
        "d" * HEX_LEN,
    ]
    root = compute_root(leaves, algo=ALGO_SHA256)
    path = build_path(1, leaves, algo=ALGO_SHA256)
    vr = verify_chain(leaves[1], path, root.hex)
    print(
        json.dumps(
            {
                "algo": root.algo_used,
                "root_hex": root.hex,
                "path": path.to_dict(),
                "verify": vr.to_dict(),
                "has_gmssl": has_gmssl(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0