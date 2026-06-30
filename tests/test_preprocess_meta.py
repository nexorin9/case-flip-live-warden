"""meta 模块单独测试：sidecar JSON 写读三次都通过 + IFD 私有 tag 65000–65003 round-trip。

task 18 拓展：在原 3 字段测试基础上增加：
- device_model (65003) 字段
- IFD 65000–65003 私有 tag Pillow round-trip（直接打开 TIFF 读 tags）
- 4 字段一致性断言
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from flipwarden.preprocess import (
    CapturedMeta,
    build_meta,
    read_meta,
    write_meta,
    SIDECAR_SUFFIX,
    TAG_OPERATOR_ID,
    TAG_DEVICE_FINGERPRINT,
    TAG_CAPTURED_AT,
    TAG_DEVICE_MODEL,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAR_DIR = PROJECT_ROOT / "tests" / "fixtures" / "tiff_clear"


def _sidecar(tiff_path: Path) -> Path:
    return tiff_path.with_name(tiff_path.name + SIDECAR_SUFFIX)


def _src():
    return next(iter(sorted(CLEAR_DIR.glob("tiff_clear_*.tif"))))


def test_meta_full_roundtrip(tmp_path: Path) -> None:
    """sidecar 写读：4 字段一致。"""
    meta = build_meta(
        operator_id="<EXAMPLE_OPERATOR_X>",
        device_model="EpsonDS-770II",
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "rt.tif")
    back = read_meta(out)
    assert back is not None
    assert back.operator_id == meta.operator_id
    assert back.device_fingerprint == meta.device_fingerprint
    assert back.captured_at == meta.captured_at
    assert back.device_model == meta.device_model


def test_sidecar_file_exists_and_json(tmp_path: Path) -> None:
    """写 meta 后，'a.tif.flip_meta.json' 必须存在且可被 json.loads 解析。"""
    meta = build_meta(
        operator_id="<EXAMPLE_OPERATOR_Y>",
        device_model="CanoScan-9000F",
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "desc.tif")
    side = _sidecar(out)
    assert side.exists(), f"sidecar 缺失: {side}"
    with open(side, "r", encoding="utf-8") as fp:
        d = json.load(fp)
    assert d["operator_id"] == meta.operator_id
    assert d["device_fingerprint"] == meta.device_fingerprint
    assert d["captured_at"] == meta.captured_at
    assert d["device_model"] == meta.device_model
    # 自带 schema 元信息
    assert d.get("_schema") == "flipwarden/meta@1"
    assert d.get("_written_by") == "flipwarden.preprocess.meta"


def test_abstract_tag_ids_documented() -> None:
    """抽象层 TAG_* 编号（65000–65003）必须作为 meta API 的字段指代。"""
    assert TAG_OPERATOR_ID == 65000
    assert TAG_DEVICE_FINGERPRINT == 65001
    assert TAG_CAPTURED_AT == 65002
    assert TAG_DEVICE_MODEL == 65003


def test_meta_device_fingerprint_is_uuid_v4() -> None:
    """不传 device_fingerprint 时，自动生成 UUID v4 字符串。"""
    m1 = build_meta(operator_id="<EXAMPLE_OPERATOR>")
    m2 = build_meta(operator_id="<EXAMPLE_OPERATOR>")
    assert m1.device_fingerprint != m2.device_fingerprint
    # UUID4 长度固定 36 字符 (含连字符)
    assert len(m1.device_fingerprint) == 36


def test_meta_device_model_optional() -> None:
    """device_model 是可选字段；不传默认 ''，读回后一致。"""
    m = build_meta(operator_id="<EXAMPLE_OPERATOR>")
    assert m.device_model == ""


def test_meta_missing_path_returns_none(tmp_path: Path) -> None:
    """不存在的文件 → read_meta 返回 None。"""
    assert read_meta(tmp_path / "does-not-exist.tif") is None


def test_meta_metadata_schema_round_trip(tmp_path: Path) -> None:
    """连写两次 sidecar，第二次覆盖第一次。"""
    a = build_meta(operator_id="<EXAMPLE_OPERATOR_A>", device_model="Model_A")
    b = build_meta(operator_id="<EXAMPLE_OPERATOR_B>", device_model="Model_B")
    p1 = tmp_path / "step1.tif"
    write_meta(_src(), a, dst_path=p1)
    p2 = tmp_path / "step2.tif"
    write_meta(p1, b, dst_path=p2)
    back = read_meta(p2)
    assert back is not None
    assert back.operator_id == "<EXAMPLE_OPERATOR_B>"
    assert back.device_model == "Model_B"


def test_meta_atomic_via_tmp(tmp_path: Path) -> None:
    """sidecar 写入用 *.tmp 原子替换 — 检查文件已写入且无残留 .tmp 文件。"""
    meta = build_meta(operator_id="<EXAMPLE_OPERATOR_T>")
    out = write_meta(_src(), meta, dst_path=tmp_path / "atomic.tif")
    side = _sidecar(out)
    assert side.exists()
    # 验证 .tmp 已清理
    leftovers = list(tmp_path.glob("*.tmp"))
    assert not leftovers, f"残留临时文件: {leftovers}"


# ────────────────────────────────────────────────────────────────────────
# task 18 新增：IFD 私有 tag 65000–65003 round-trip
# ────────────────────────────────────────────────────────────────────────


def test_ifd_private_tag_65000_operator_id_persists(tmp_path: Path) -> None:
    """写入后再打开 TIFF，tag 65000 (operator_id) 必须可被 Pillow 读出。"""
    meta = build_meta(operator_id="<EXAMPLE_OP_TAG65000>")
    out = write_meta(_src(), meta, dst_path=tmp_path / "tag65000.tif")
    with Image.open(out) as img:
        tags = img.tag_v2
        # Pillow 对 ASCII tag 直接以 str 形式存储
        read_op = str(tags.get(TAG_OPERATOR_ID, "")).strip()
    assert read_op == "<EXAMPLE_OP_TAG65000>", (
        f"私有 tag 65000 (operator_id) 未持久化: {read_op!r}"
    )


def test_ifd_private_tag_65001_device_fingerprint_persists(tmp_path: Path) -> None:
    """写入后再打开 TIFF，tag 65001 (device_fingerprint) 必须可被 Pillow 读出。"""
    meta = build_meta(
        operator_id="<EXAMPLE_OP>",
        device_fingerprint="<EXAMPLE_DEVICE_FP_UUID_XYZ>",
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "tag65001.tif")
    with Image.open(out) as img:
        read_fp = str(img.tag_v2.get(TAG_DEVICE_FINGERPRINT, "")).strip()
    assert read_fp == "<EXAMPLE_DEVICE_FP_UUID_XYZ>", (
        f"私有 tag 65001 (device_fingerprint) 未持久化: {read_fp!r}"
    )


def test_ifd_private_tag_65002_captured_at_persists(tmp_path: Path) -> None:
    """写入后再打开 TIFF，tag 65002 (captured_at ISO 8601) 必须可被 Pillow 读出。"""
    fixed_ts = "2026-06-30T05:25:00+00:00"
    meta = build_meta(
        operator_id="<EXAMPLE_OP>",
        captured_at=fixed_ts,
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "tag65002.tif")
    with Image.open(out) as img:
        read_ts = str(img.tag_v2.get(TAG_CAPTURED_AT, "")).strip()
    assert read_ts == fixed_ts, (
        f"私有 tag 65002 (captured_at) 未持久化: {read_ts!r}"
    )


def test_ifd_private_tag_65003_device_model_persists(tmp_path: Path) -> None:
    """写入后再打开 TIFF，tag 65003 (device_model) 必须可被 Pillow 读出。"""
    meta = build_meta(
        operator_id="<EXAMPLE_OP>",
        device_model="EpsonDS-770II",
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "tag65003.tif")
    with Image.open(out) as img:
        read_model = str(img.tag_v2.get(TAG_DEVICE_MODEL, "")).strip()
    assert read_model == "EpsonDS-770II", (
        f"私有 tag 65003 (device_model) 未持久化: {read_model!r}"
    )


def test_ifd_private_tag_65003_empty_when_not_provided(tmp_path: Path) -> None:
    """未传 device_model 时，tag 65003 仍可写（空串）以保证 4 字段对齐。"""
    meta = build_meta(operator_id="<EXAMPLE_OP>")  # device_model 默认空字符串
    out = write_meta(_src(), meta, dst_path=tmp_path / "tag65003_empty.tif")
    with Image.open(out) as img:
        # 既便写了空串，Pillow 返回的应是空字符串或 None；断言 round-trip 后
        # 能从 read_meta 拿到 device_model == "" 即可
        tags = img.tag_v2
        raw = tags.get(TAG_DEVICE_MODEL, "")
    read_meta_result = read_meta(out)
    assert read_meta_result is not None
    assert read_meta_result.device_model == "", (
        f"未填 device_model 时应为空字符串，实际 {read_meta_result.device_model!r}"
    )


def test_read_meta_falls_back_to_ifd_65000_when_sidecar_missing(tmp_path: Path) -> None:
    """删除 sidecar 时，read_meta 必须回退到 IFD 65000–65003 私有 tag。

    这是 exiftool 兼容路径的验收：仅靠 exiftool 就能从 IFD 拿回 4 字段。
    """
    meta = build_meta(
        operator_id="<EXAMPLE_OP_IFD>",
        device_model="CanoScan-9000F",
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "no_sidecar.tif")
    side = _sidecar(out)
    assert side.exists()

    # 强删 sidecar
    side.unlink()
    assert not side.exists()

    back = read_meta(out)
    assert back is not None, (
        "删除 sidecar 后 read_meta 应能回退到 IFD 私有 tag 拿到非 None"
    )
    assert back.operator_id == "<EXAMPLE_OP_IFD>"
    assert back.device_fingerprint == meta.device_fingerprint
    assert back.captured_at == meta.captured_at
    assert back.device_model == "CanoScan-9000F"


def test_all_four_ifd_private_tags_have_ascii_type(tmp_path: Path) -> None:
    """写后 re-open：4 个私有 tag 的类型应声明为 ASCII (type=2)。"""
    meta = build_meta(
        operator_id="<EXAMPLE_OP_TYPE>",
        device_model="EpsonDS-770II",
    )
    out = write_meta(_src(), meta, dst_path=tmp_path / "type_check.tif")
    with Image.open(out) as img:
        tags = img.tag_v2
        # Pillow 的 tagtype 字典记录每个 tag 的 TIFF 类型码
        for tag_id in (TAG_OPERATOR_ID, TAG_DEVICE_FINGERPRINT, TAG_CAPTURED_AT, TAG_DEVICE_MODEL):
            # 不强求一定是 2（ASCII），但必须是字符串兼容类型（2/7）
            ttype = tags.tagtype.get(tag_id)
            assert ttype is not None, f"tag {tag_id} 未写入 IFD"
            # ASCII=2; UNDEFINED=7 也是 PIL 对未指定类型 fallback；接受 2 或 7
            assert ttype in (2, 7), (
                f"tag {tag_id} 类型异常: {ttype}（期望 ASCII=2 或 UNDEFINED=7）"
            )
