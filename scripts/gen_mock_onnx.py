"""Mock MobileNetV3-Small 5 类 ONNX 分类器生成器。

Phase 4 · task 7 · 核心差异化 · 模块 ②
--------------------------------------

生成一个**轻量 mock** ONNX 模型，接口契约与真实 MobileNetV3-Small
完全一致：

- 输入：``float32[N, 3, 224, 224]``，NCHW，RGB ∈ [0, 1]
- 输出：``float32[N, 5]``，logits（5 类 = 清晰 / 模糊 / 缺角 / 错位 / 复印痕迹）

实现选择：直接用 onnx + numpy 构造最小计算图（global average pool →
flatten → matmul → softmax），权重全部固定（np.random.default_rng(20260630)），
所以：

1. 输出是**完全可复现**的——同样的 TIFF → 同样的 logits（与 task 9 基准对齐）
2. **不依赖** torch / onnxruntime 在生成阶段；仅依赖 ``onnx`` 与 ``numpy``
3. 模型大小远小于 10 MB（典型 < 50 KB）

为什么需要 mock？

- 信息科真实训练的 5 类模型属于**外部资产**，仓库内不便塞入
- mock 模型保证 ``quality/onnx_classifier.py`` 主路径可跑通 → pipeline
  在无真实模型时也能输出合法 class id 与 top-1 概率
- 信息科训练好真实模型后，只需替换 ``rules/config.yaml`` 中的
  ``onnx_model_path`` 即可，**接口契约不变**（README §9.5 详述）

CLI
~~~

::

    python scripts/gen_mock_onnx.py --out rules/mock_mobilenetv3_small.onnx
    python scripts/gen_mock_onnx.py --out rules/mock_mobilenetv3_small.onnx --seed 7
    python scripts/gen_mock_onnx.py --out rules/mock_mobilenetv3_small.onnx --verify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

log = logging.getLogger("flipwarden.scripts.gen_mock_onnx")

# 默认种子：与 task 9 基准对齐（让 mock 输出对同一张 TIFF 完全可复现）
DEFAULT_SEED = 20260630
DEFAULT_OUT = Path("rules/mock_mobilenetv3_small.onnx")

# 5 类标签：清晰 / 模糊 / 缺角 / 错位 / 复印痕迹
CLASS_LABELS = ("clear", "blur", "corner", "skew", "copy")
NUM_CLASSES = len(CLASS_LABELS)

# MobileNetV3-Small 标准输入尺寸
INPUT_H = 224
INPUT_W = 224


def _try_import_onnx():
    """软导入 onnx；缺失则给出明确指引。"""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "缺少 onnx 包，请先 `pip install 'onnx>=1.14,<2.0'`。"
            f"原始错误：{e}"
        )
    return onnx, helper, numpy_helper, TensorProto


def build_mock_graph(
    seed: int = DEFAULT_SEED,
) -> Tuple["object", dict]:
    """构造 mock MobileNetV3-Small 5 类分类图。

    图结构：
        input [N,3,224,224] (float32)
            → ReduceMean spatial (GAP)        [N, 3]
            → Flatten / reshape              [N, 3]
            → MatMul W [3,5] + b [5]         [N, 5]
            → Softmax (axis=1)               [N, 5]
            → output [N,5]

    训练阶段被刻意绕开；matmul 权重与偏置均为固定 np.random.default_rng(seed)
    生成的常数，**没有真实学习意义**，仅保证管道可跑通 + 概率分布非退化。
    """
    onnx, helper, numpy_helper, TensorProto = _try_import_onnx()

    rng = np.random.default_rng(seed)

    # ---- 权重 ----
    W = rng.standard_normal((3, NUM_CLASSES)).astype(np.float32) * 0.5
    b = rng.standard_normal((NUM_CLASSES,)).astype(np.float32) * 0.1

    # ---- 输入 / 输出 ----
    input_tensor = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 3, INPUT_H, INPUT_W]
    )
    output_tensor = helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, NUM_CLASSES]
    )

    # ---- 初始化器 ----
    W_init = numpy_helper.from_array(W, name="fc_weight")
    b_init = numpy_helper.from_array(b, name="fc_bias")

    # ---- 节点 ----
    # 1) ReduceMean (GAP over spatial dims)
    gap_node = helper.make_node(
        "ReduceMean",
        inputs=["input"],
        outputs=["gap_out"],
        name="gap",
        axes=[2, 3],
        keepdims=0,
    )

    # 2) MatMul + Add
    matmul_node = helper.make_node(
        "MatMul",
        inputs=["gap_out", "fc_weight"],
        outputs=["logits"],
        name="matmul",
    )
    add_node = helper.make_node(
        "Add",
        inputs=["logits", "fc_bias"],
        outputs=["logits_bias"],
        name="bias_add",
    )

    # 3) Softmax (axis=1)
    softmax_node = helper.make_node(
        "Softmax",
        inputs=["logits_bias"],
        outputs=["output"],
        name="softmax",
        axis=1,
    )

    # ---- 图 ----
    graph = helper.make_graph(
        nodes=[gap_node, matmul_node, add_node, softmax_node],
        name="MockMobileNetV3Small_5cls",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[W_init, b_init],
    )

    # ---- opset (17 与 onnxruntime 1.17+ 兼容) ----
    opset = onnx.OperatorSetIdProto()
    opset.domain = ""
    opset.version = 17

    # ---- 模型 ----
    model = helper.make_model(
        graph,
        opset_imports=[opset],
        producer_name="flipwarden-mock-onnx",
        producer_version="1.0.0",
    )
    model.ir_version = 8
    onnx.checker.check_model(model)  # 验证图合法

    # 模型大小（粗估）
    raw = model.SerializeToString()
    size_bytes = len(raw)

    # 元信息
    meta = {
        "kind": "mock",
        "input_shape": [1, 3, INPUT_H, INPUT_W],
        "output_shape": [1, NUM_CLASSES],
        "num_classes": NUM_CLASSES,
        "class_labels": list(CLASS_LABELS),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 2),
        "size_mb": round(size_bytes / 1024 / 1024, 4),
        "seed": seed,
        "opsets": [{"domain": o.domain or "ai.onnx", "version": o.version} for o in model.opset_import],
        "weight_hash_sha256": hashlib.sha256(W.tobytes() + b.tobytes()).hexdigest()[:16],
        "notes": (
            "mock 模型：GAP + MatMul(3→5) + Softmax；固定随机权重，"
            "无训练语义，仅供管道联调用。生产替换：信息科训练后改 rules/config.yaml 的 onnx_model_path"
        ),
    }
    return model, meta


def write_model(model: "object", out_path: Path, meta: dict) -> None:
    """写 ONNX 模型 + 配套 .meta.json。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_bytes = model.SerializeToString()
    out_path.write_bytes(model_bytes)

    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log.info("✓ wrote %s (%.2f KB)", out_path, len(model_bytes) / 1024)
    log.info("✓ wrote %s", meta_path)


def verify_with_onnxruntime(onnx_path: Path) -> Optional[dict]:
    """用 onnxruntime 加载并跑一次 fake 输入，输出 logits / argmax / top-1 概率。"""
    try:
        import onnxruntime as ort
    except Exception as e:  # pragma: no cover
        log.warning("onnxruntime 未安装或加载失败，跳过验证：%s", e)
        return None

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    log.info("input : %s %s", in_meta.name, in_meta.shape)
    log.info("output: %s %s", out_meta.name, out_meta.shape)

    rng = np.random.default_rng(0)
    fake = rng.random((1, 3, INPUT_H, INPUT_W), dtype=np.float32)
    t0 = time.perf_counter()
    out = sess.run([out_meta.name], {in_meta.name: fake})[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    top1 = int(np.argmax(out, axis=1)[0])
    top1_prob = float(np.max(out, axis=1)[0])

    result = {
        "fake_input_shape": list(fake.shape),
        "fake_output_shape": list(out.shape),
        "top1_class_idx": top1,
        "top1_class_label": CLASS_LABELS[top1],
        "top1_prob": round(top1_prob, 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "logits": out[0].round(4).tolist(),
    }
    return result


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="生成 mock MobileNetV3-Small 5 类 ONNX 分类器（< 10MB，固定权重）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"输出 ONNX 路径（默认 {DEFAULT_OUT}）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"随机种子（默认 {DEFAULT_SEED}，保证可复现）",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="生成后用 onnxruntime 跑一次 fake 输入验证可加载 + 推理通畅",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="详细日志",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    log.info("生成 mock MobileNetV3-Small 5 类 ONNX 分类器")
    log.info("  seed = %d", args.seed)
    log.info("  out  = %s", args.out)

    t0 = time.perf_counter()
    model, meta = build_mock_graph(seed=args.seed)
    log.info("构造图用时 %.2fms", (time.perf_counter() - t0) * 1000)
    log.info(
        "模型大小 %.2f KB = %.4f MB（远 < 10MB）",
        meta["size_kb"], meta["size_mb"],
    )

    write_model(model, args.out, meta)

    if args.verify:
        log.info("用 onnxruntime 验证模型加载 + 推理...")
        result = verify_with_onnxruntime(args.out)
        if result is None:
            log.warning("未跑端到端验证（onnxruntime 不可用）")
        else:
            log.info(
                "✓ fake 输入 → top1=%s (class %d), prob=%.4f, elapsed=%.2fms",
                result["top1_class_label"],
                result["top1_class_idx"],
                result["top1_prob"],
                result["elapsed_ms"],
            )

    log.info("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())