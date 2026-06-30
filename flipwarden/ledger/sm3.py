"""SM3 单节点哈希构造 · 病案翻拍质控盒的国产合规哈希主路径。

设计要点（与 task 10 步骤严格对齐）：
- **输入域**：每个 leaf 节点的内容 = 翻拍员按下「确认」那一刻的所有事实切片：
    `verdict` + `quality_score_blur` + `quality_score_corner` +
    `quality_score_skew` + `onnx_class_idx` + `copy_trace_class` +
    `device_fingerprint` + `operator_id` + `captured_at` + `prev_node_hash`。
- **算法**：主路径 = `SM3`（国产合规、商密；gmssl 封装）；baseline 对照 =
  `SHA-256`（国际兼容、广泛工具链支持；用于审计自校验的回退基准）。
- **输出**：64 hex（SM3 与 SHA-256 均为 256-bit 截短），便于审计 JSON-LD 与跨工具
  互换。
- **确定性**：纯函数；同输入 → 同输出（pytest 已断言「确定性」与「雪崩」）。
- **不可变性**：节点内容一旦落盘即视为不可改写；任何字段漂移应通过 task 36/37
  的 rules/diff + signoff 路径留痕，而不是直接修改已 hash 的字段。

NOTE：本模块不接触 SQLite、不写文件、不发 HTTP；纯计算，便于审计回放与单测。
task 11/32 的 ledger/store.py 与 ledger/anchor.py 会消费本模块的 `compute_node_hash`。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

ALGO_SM3 = "sm3"
ALGO_SHA256 = "sha256"
ALGO_CHOICES = (ALGO_SM3, ALGO_SHA256)

# 输出长度恒为 64 hex（256 bit）；两种算法对齐长度便于审计导出 / 互换
HEX_LEN = 64


# ---------------------------------------------------------------------------
# gmssl 软依赖检测
# ---------------------------------------------------------------------------

def has_gmssl() -> bool:
    """gmssl 是否可用。

    SM3 是主路径，但 gmssl 缺失时 `compute_node_hash` 会自动 fallback 到
    SHA-256 并把 `algo_used` 标记为 `sha256_fallback` —— 留痕链不依赖主路径
    也能跑通，便于开发期与 CI 在无 gmssl 环境下继续集成。
    """
    try:
        from gmssl import sm3 as _sm3  # noqa: F401  (probe only)

        return True
    except Exception:
        return False


_HAS_GMSSL = has_gmssl()


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeInput:
    """单张翻拍 TIFF 的「事实切片」契约。

    所有字段都会被序列化进 `canonical_payload` 再喂给 hash 函数；字段顺序与
    命名必须保持稳定，否则同一节点会产生不同 hash，破坏留痕链。

    字段语义（与 plan.md §4 / spec.md §7 对齐）：
    - `verdict` ∈ {"pass","warn","fail","unknown"}（task 8 输出）
    - `quality_score_blur` ∈ [0, 100]，可空（None → "none"）
    - `quality_score_corner` ∈ [0, 100]
    - `quality_score_skew` ∈ [0, 90]
    - `onnx_class_idx` ∈ {0,1,2,3,4}，可空（None → "none"）
    - `copy_trace_class` ∈ {0,1}（0=非复印痕迹，1=复印痕迹；由 ONNX 推断）
    - `device_fingerprint`：UUID 字符串（task 18/3 meta.py 写入）
    - `operator_id`：翻拍员工号（task 18 meta.py）
    - `captured_at`：ISO 8601 时间戳（task 18 meta.py）
    - `prev_node_hash`：上一个 leaf 的 hash；首节点为 "0"*64
    """

    verdict: str
    quality_score_blur: Optional[float]
    quality_score_corner: Optional[float]
    quality_score_skew: Optional[float]
    onnx_class_idx: Optional[int]
    copy_trace_class: int
    device_fingerprint: str
    operator_id: str
    captured_at: str
    prev_node_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, str) or not self.verdict:
            raise ValueError("NodeInput.verdict must be a non-empty str")
        if self.copy_trace_class not in (0, 1):
            raise ValueError(
                f"NodeInput.copy_trace_class must be 0 or 1, got {self.copy_trace_class!r}"
            )
        if not isinstance(self.device_fingerprint, str) or not self.device_fingerprint:
            raise ValueError("NodeInput.device_fingerprint must be a non-empty str")
        if not isinstance(self.operator_id, str) or not self.operator_id:
            raise ValueError("NodeInput.operator_id must be a non-empty str")
        if not isinstance(self.captured_at, str) or not self.captured_at:
            raise ValueError("NodeInput.captured_at must be a non-empty ISO 8601 str")
        if not isinstance(self.prev_node_hash, str) or len(self.prev_node_hash) != HEX_LEN:
            raise ValueError(
                f"NodeInput.prev_node_hash must be a {HEX_LEN}-hex string, "
                f"got len={len(self.prev_node_hash) if isinstance(self.prev_node_hash, str) else 'n/a'}"
            )


# ---------------------------------------------------------------------------
# 序列化（确定性 canonical payload）
# ---------------------------------------------------------------------------

def canonical_payload(node: NodeInput) -> bytes:
    """把 NodeInput 序列化为稳定的 canonical bytes（JSON + UTF-8 + sort_keys + 紧凑分隔）。

    排序与无空格是确定性的关键；UTF-8 是中文字段的硬要求（operator_id/device_fingerprint
    都可能含非 ASCII）。
    """
    obj = {
        "verdict": node.verdict,
        "quality_score_blur": _opt_float(node.quality_score_blur),
        "quality_score_corner": _opt_float(node.quality_score_corner),
        "quality_score_skew": _opt_float(node.quality_score_skew),
        "onnx_class_idx": _opt_int(node.onnx_class_idx),
        "copy_trace_class": int(node.copy_trace_class),
        "device_fingerprint": node.device_fingerprint,
        "operator_id": node.operator_id,
        "captured_at": node.captured_at,
        "prev_node_hash": node.prev_node_hash,
    }
    # sort_keys=True 保证字段顺序无关；separators 紧凑无空格
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return text.encode("utf-8")


def _opt_float(v: Optional[float]) -> Optional[float]:
    """None / 非数字字段在 JSON 中渲染为 None；float 则四舍五入到 6 位避免浮点抖动。"""
    if v is None:
        return None
    try:
        return round(float(v), 6)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected float-like, got {v!r}") from exc


def _opt_int(v: Optional[int]) -> Optional[int]:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected int-like, got {v!r}") from exc


# ---------------------------------------------------------------------------
# 哈希原语
# ---------------------------------------------------------------------------

def _sm3_hex(payload: bytes) -> str:
    """gmssl.sm3.sm3_hash 接受 list[int]，所以 bytes → list 后调用。"""
    from gmssl import sm3 as _sm3

    return _sm3.sm3_hash(list(payload))


def _sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeHashResult:
    """单节点哈希计算结果；供 ledger/store.py 与 ledger/merkle.py 复用。"""

    hex: str
    algo_used: str  # "sm3" / "sha256" / "sha256_fallback"
    payload_len: int


def compute_node_hash(
    node: NodeInput,
    *,
    force_algo: Optional[str] = None,
) -> NodeHashResult:
    """计算单张 TIFF 的 leaf 哈希。

    Args:
        node: NodeInput 实例（必填字段已校验）
        force_algo: 强制指定算法（"sm3" / "sha256" / None）。None 时主路径
                    尝试 SM3，gmssl 不可用时自动 fallback 到 SHA-256。

    Returns:
        NodeHashResult，含 hex / algo_used / payload_len
    """
    payload = canonical_payload(node)

    # 强制算法分支
    if force_algo is not None:
        algo = force_algo.lower()
        if algo == ALGO_SM3:
            if not _HAS_GMSSL:
                raise RuntimeError(
                    "force_algo='sm3' requested but gmssl is not installed"
                )
            hex_ = _sm3_hex(payload)
            return NodeHashResult(hex=hex_, algo_used=ALGO_SM3, payload_len=len(payload))
        if algo == ALGO_SHA256:
            hex_ = _sha256_hex(payload)
            return NodeHashResult(hex=hex_, algo_used=ALGO_SHA256, payload_len=len(payload))
        raise ValueError(
            f"force_algo must be one of {ALGO_CHOICES}, got {force_algo!r}"
        )

    # 默认路径：SM3 优先
    if _HAS_GMSSL:
        return NodeHashResult(
            hex=_sm3_hex(payload),
            algo_used=ALGO_SM3,
            payload_len=len(payload),
        )

    # fallback 路径：gmssl 缺失 / 安装失败
    return NodeHashResult(
        hex=_sha256_hex(payload),
        algo_used="sha256_fallback",
        payload_len=len(payload),
    )


def compute_node_hash_from_mapping(
    payload: Mapping[str, Any],
    *,
    force_algo: Optional[str] = None,
) -> NodeHashResult:
    """接受 Mapping 入口（task 11 落盘前回放 / ledger 补录会用）。

    字段名与 NodeInput 完全一致；缺失必填字段 → ValueError。
    """
    required = (
        "verdict",
        "quality_score_blur",
        "quality_score_corner",
        "quality_score_skew",
        "onnx_class_idx",
        "copy_trace_class",
        "device_fingerprint",
        "operator_id",
        "captured_at",
        "prev_node_hash",
    )
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"NodeInput mapping missing required keys: {missing}")
    node = NodeInput(
        verdict=str(payload["verdict"]),
        quality_score_corner=payload["quality_score_corner"],
        quality_score_skew=payload["quality_score_skew"],
        quality_score_blur=payload["quality_score_blur"],
        onnx_class_idx=payload["onnx_class_idx"],
        copy_trace_class=int(payload["copy_trace_class"]),
        device_fingerprint=str(payload["device_fingerprint"]),
        operator_id=str(payload["operator_id"]),
        captured_at=str(payload["captured_at"]),
        prev_node_hash=str(payload["prev_node_hash"]),
    )
    return compute_node_hash(node, force_algo=force_algo)


# ---------------------------------------------------------------------------
# 自检 / CLI
# ---------------------------------------------------------------------------

def _cli_sm3_smoke(args: list[str]) -> int:
    """`flipwarden ledger sm3-smoke` · 一次性自检入口。"""
    node = NodeInput(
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
    res = compute_node_hash(node)
    print(
        json.dumps(
            {
                "algo_used": res.algo_used,
                "hex": res.hex,
                "payload_len": res.payload_len,
                "has_gmssl": _HAS_GMSSL,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0