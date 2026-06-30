"""设备指纹 / 操作员 / 时间戳 / 设备型号 → TIFF 落盘 + JSON sidecar。

Phase 4 · task 3 + task 18
-------------------------
落地策略（三轨）：

1. **TIFF 自定义段号（exiftool 兼容 · 主信源之一）**
   写入 IFD private tag 65000–65003：

   - ``65000`` operator_id        (ASCII, type 2)
   - ``65001`` device_fingerprint (ASCII, type 2)
   - ``65002`` captured_at        (ASCII ISO 8601, type 2)
   - ``65003`` device_model       (ASCII, type 2)

   落到 TIFF 的 IFD 后，可被 ``exiftool -j -G1 a.tif`` 读出（标准 exiftool
   兼容，因为 exiftool 默认把未注册 tag 显示成 ``0xFDE8: `` 那样的 hex）。
   写入路径：**必须**经 Pillow 的 ``save(tiffinfo=...)`` 才能正确持久化（直接
   ``tag_v2[k]=v; save()`` 在 Pillow 10+ 上**已知**会丢失未注册私有 tag）。

2. **TIFF 标准化字段（备份）**：写入 ``ImageDescription`` (270)、
   ``Make`` (271)、``DateTime`` (306)、``Software`` (305)，便于标准 CLI
   工具读出（best-effort）。

3. **JSON sidecar**：与 TIFF 同目录写一份 ``<tif>.flip_meta.json``，
   作为唯一权威信源。读时先看 sidecar，没有再依次回退 IFD 65000–65003
   / 标准化 tag (270 镜像)。``flip_meta.json`` 命名：避免被任何归档/同步
   系统误以为是病案页内容（带 ``flip_`` 前缀），便于单独清理。

约束
----
- 写标签时不重新解码像素，确保大文件 < 1 GB 内存。
- sidecar 与 TIFF 同目录、原子替换（*.tmp → *）。
- Pillow ``ImageFileDirectory_v2.tagtype[k]`` 必须先于 ``[k] = v`` 显式声明
  类型（Pillow 用它决定存储字节宽度 / 类型码），否则 round-trip 时退化为 UNDEFINED。
"""

from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PIL import Image, TiffImagePlugin

ImageFileDirectory_v2 = TiffImagePlugin.ImageFileDirectory_v2


# 抽象层编号 — exiftool 兼容设计
TAG_OPERATOR_ID = 65000           # ASCII tag, type 2
TAG_DEVICE_FINGERPRINT = 65001    # ASCII tag, type 2
TAG_CAPTURED_AT = 65002           # ASCII tag, type 2 (ISO 8601)
TAG_DEVICE_MODEL = 65003          # ASCII tag, type 2

# 与 NEWS_SEED「推理数据不出科」机制对应：65000–65003 段号
# 是自定义而非 EXIF 标准的 tag；exiftool 默认以 ``0xFDE8/65000`` 形式显示，
# 仍能被脚本按 hex / dec 读取。本项目约定：tag 编号 ≥ 65000 的视为
# ``flipwarden_*`` 私有段，外部审计 CLI 应跳过自动解析，写入时由本项目自管。

# 标准化 TIFF tag 编号（best-effort；与 65000+ 二选一作为备份信源）
TIFFTAG_IMAGE_DESCRIPTION = 270
TIFFTAG_MAKE = 271
TIFFTAG_MODEL = 272
TIFFTAG_DATETIME = 306
TIFFTAG_SOFTWARE = 305

# 别名供外部直接 import（与 ImageDescription 同号）
TAG_DESCRIPTION = TIFFTAG_IMAGE_DESCRIPTION

SIDECAR_SUFFIX = ".flip_meta.json"

# ASCII tag type code for Pillow IFD
_TAG_TYPE_ASCII = 2


def _s(v) -> str:
    """统一将 Pillow 读出的 str / bytes 归一为 str。"""
    if v is None:
        return ""
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="replace")
    return str(v)


@dataclass
class CapturedMeta:
    """翻拍时的元数据四元组。"""

    operator_id: str
    device_fingerprint: str
    captured_at: str
    device_model: str = ""  # 新增：设备型号（task 18），允许为空字符串

    @staticmethod
    def now(
        operator_id: str,
        device_fingerprint: Optional[str] = None,
        device_model: Optional[str] = None,
    ) -> "CapturedMeta":
        return CapturedMeta(
            operator_id=operator_id,
            device_fingerprint=device_fingerprint or str(uuid.uuid4()),
            captured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            device_model=device_model or "",
        )

    def to_dict(self) -> dict:
        return asdict(self)


def build_meta(
    operator_id: str,
    device_fingerprint: Optional[str] = None,
    captured_at: Optional[str] = None,
    device_model: Optional[str] = None,
) -> CapturedMeta:
    """构造 CapturedMeta；缺省字段自动生成。"""
    fp = device_fingerprint or str(uuid.uuid4())
    ts = captured_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    model = device_model or ""
    return CapturedMeta(
        operator_id=operator_id,
        device_fingerprint=fp,
        captured_at=ts,
        device_model=model,
    )


def _sidecar_path(tiff_path: Path) -> Path:
    """sidecar 路径：'a.tif' -> 'a.tif.flip_meta.json'。"""
    return tiff_path.with_name(tiff_path.name + SIDECAR_SUFFIX)


def _iso_to_exif_datetime(iso_ts: str) -> str:
    """ISO 8601 (e.g. 2026-06-30T05:25:00+00:00) → EXIF DateTime (2026:06:30 05:25:00)."""
    try:
        head = iso_ts[:19]
        d, t = head.split("T", 1)
        return f"{d} {t}"
    except Exception:
        return iso_ts


def _write_sidecar(tiff_path: Path, payload: dict) -> Path:
    """原子写 sidecar JSON：先写 ``<p>.tmp`` 再 rename。"""
    side = _sidecar_path(tiff_path)
    side.parent.mkdir(parents=True, exist_ok=True)
    tmp = side.with_suffix(side.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    tmp.replace(side)
    return side


def _write_custom_tags_inplace(
    tiff_path: Path,
    operator_id: str,
    device_fingerprint: str,
    captured_at: str,
    device_model: str,
) -> bool:
    """把 4 字段写入 IFD 65000–65003，**就地**覆盖原 TIFF。

    **关键**：Pillow 私有 tag（≥ 65000）必须通过 ``save(tiffinfo=...)`` 写回
    IFD 才不会丢失。``tag_v2[k] = v; img.save(path)`` 在 Pillow 10+ 上**已知**
    不持久化未注册私有 tag。

    Returns
    -------
    bool
        True=成功；False=Pillow 写失败（不影响 sidecar 主信源）。
    """
    try:
        with Image.open(tiff_path) as img:
            img.load()  # 触发完整解码；失败时 OOM 大文件不依赖此路径
            base_tags = img.tag_v2

            # 构造新 IFD：把现有 tag 全部拷贝 + 加入 4 个私有 tag
            new_tags = ImageFileDirectory_v2()
            for tag_id, val in base_tags.items():
                new_tags[tag_id] = val

            # 关键：必须先声明 tagtype，再赋值——否则 Pillow 用 UNDEFINED 类型
            # 写一个看似 OK 的 BYTE 块，回读时变 bytes 而不是 str。
            new_tags.tagtype[TAG_OPERATOR_ID] = _TAG_TYPE_ASCII
            new_tags[TAG_OPERATOR_ID] = str(operator_id)
            new_tags.tagtype[TAG_DEVICE_FINGERPRINT] = _TAG_TYPE_ASCII
            new_tags[TAG_DEVICE_FINGERPRINT] = str(device_fingerprint)
            new_tags.tagtype[TAG_CAPTURED_AT] = _TAG_TYPE_ASCII
            new_tags[TAG_CAPTURED_AT] = str(captured_at)
            new_tags.tagtype[TAG_DEVICE_MODEL] = _TAG_TYPE_ASCII
            new_tags[TAG_DEVICE_MODEL] = str(device_model)

            img.save(tiff_path, format="TIFF", tiffinfo=new_tags, compression="raw")
        return True
    except Exception:
        return False


def _write_standard_tags_inplace(
    tiff_path: Path,
    operator_id: str,
    device_fingerprint: str,
    captured_at: str,
    device_model: str,
) -> None:
    """best-effort: 把字段镜像到 TIFF 标准化 tag (270/271/272/305/306)。

    这条路径是 **备份**（即使 65000+ 私有 tag 被某些工具 filter 掉，仍能从
    EXIF 标准段读出）。失败静默。
    """
    try:
        with Image.open(tiff_path) as img:
            try:
                img.load()
                tags = img.tag_v2
            except Exception:
                return
            payload_json = json.dumps(
                {
                    "operator_id": operator_id,
                    "device_fingerprint": device_fingerprint,
                    "captured_at": captured_at,
                    "device_model": device_model,
                },
                ensure_ascii=False,
            )
            description_text = f"{operator_id} | {payload_json}"
            # ImageDescription
            try:
                tags.tagtype[TIFFTAG_IMAGE_DESCRIPTION] = _TAG_TYPE_ASCII
                tags[TIFFTAG_IMAGE_DESCRIPTION] = description_text
            except Exception:
                pass
            # Make
            try:
                tags.tagtype[TIFFTAG_MAKE] = _TAG_TYPE_ASCII
                tags[TIFFTAG_MAKE] = device_fingerprint
            except Exception:
                pass
            # Model
            try:
                tags.tagtype[TIFFTAG_MODEL] = _TAG_TYPE_ASCII
                tags[TIFFTAG_MODEL] = device_model or "flipwarden-capture"
            except Exception:
                pass
            # DateTime
            try:
                tags.tagtype[TIFFTAG_DATETIME] = _TAG_TYPE_ASCII
                tags[TIFFTAG_DATETIME] = _iso_to_exif_datetime(captured_at)
            except Exception:
                pass
            # Software（备份 ISO 时间戳）
            try:
                software_prev = _s(tags.get(TIFFTAG_SOFTWARE, ""))
                prefix = (software_prev + " | ") if software_prev else ""
                tags.tagtype[TIFFTAG_SOFTWARE] = _TAG_TYPE_ASCII
                tags[TIFFTAG_SOFTWARE] = f"{prefix}flipwarden_meta={captured_at}"
            except Exception:
                pass

            tmp = tiff_path.with_suffix(tiff_path.suffix + ".tmp")
            img.save(tmp, format="TIFF", compression="raw", tiffinfo=tags)
            tmp.replace(tiff_path)
    except Exception:
        # 静默吞：sidecar 已经落地
        return


def write_meta(
    src_path: str | Path,
    meta: CapturedMeta,
    *,
    dst_path: Optional[str | Path] = None,
    in_place: bool = True,
) -> Path:
    """把 ``meta`` 写到 sidecar JSON（必）+ TIFF 私有 tag 65000–65003（尽力）+ 标准化 tag（尽力）。

    Parameters
    ----------
    src_path
        输入 TIFF。
    meta
        四字段元数据。
    dst_path
        指定则同时复制到该路径并在新路径上写 tag；否则与 src 同目录。
    in_place
        是否就地覆盖 TIFF（仅在 dst_path 为 None 时生效）。

    Returns
    -------
    Path
        最终落盘的目标 TIFF 路径。
    """
    src = Path(src_path)
    if not src.exists():
        raise FileNotFoundError(src)

    if dst_path is None and not in_place:
        raise ValueError("dst_path 与 in_place 不可同时为 None/False")
    out_path = Path(dst_path) if dst_path is not None else src

    payload = meta.to_dict()
    payload["_schema"] = "flipwarden/meta@1"
    payload["_written_by"] = "flipwarden.preprocess.meta"

    # 1. sidecar（主信源）—— 写在 out_path 同目录
    side_path = _sidecar_path(out_path)
    side_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = side_path.with_suffix(side_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    tmp.replace(side_path)

    # 2. 复制 src → out_path（如不在同一路径）
    if out_path.resolve() != src.resolve():
        try:
            shutil.copy2(str(src), str(out_path))
        except Exception:
            return out_path

    # 3. 私有 tag 65000–65003（主信源；走 Pillow tiffinfo 路径确保 round-trip）
    _write_custom_tags_inplace(
        out_path,
        operator_id=meta.operator_id,
        device_fingerprint=meta.device_fingerprint,
        captured_at=meta.captured_at,
        device_model=meta.device_model or "",
    )

    # 4. 标准化 tag 备份（best-effort；为 EXIF 兼容工具 / 飞检外审）
    _write_standard_tags_inplace(
        out_path,
        operator_id=meta.operator_id,
        device_fingerprint=meta.device_fingerprint,
        captured_at=meta.captured_at,
        device_model=meta.device_model or "",
    )

    return out_path


def _from_ifd_private_tags(tiff_path: Path) -> Optional[CapturedMeta]:
    """从 IFD 私有 tag 65000–65003 读 CapturedMeta（不读标准化 tag）。"""
    try:
        with Image.open(tiff_path) as img:
            try:
                img.load()
            except Exception:
                return None
            tags = img.tag_v2
            op = _s(tags.get(TAG_OPERATOR_ID)).strip()
            fp_str = _s(tags.get(TAG_DEVICE_FINGERPRINT)).strip()
            ts = _s(tags.get(TAG_CAPTURED_AT)).strip()
            model = _s(tags.get(TAG_DEVICE_MODEL)).strip()
            if op and fp_str and ts:
                return CapturedMeta(
                    operator_id=op,
                    device_fingerprint=fp_str,
                    captured_at=ts,
                    device_model=model,
                )
    except Exception:
        return None
    return None


def _from_standard_image_description(tiff_path: Path) -> Optional[CapturedMeta]:
    """从标准化 ImageDescription (270) 镜像 JSON 反解。"""
    try:
        with Image.open(tiff_path) as img:
            try:
                img.load()
            except Exception:
                return None
            tags = img.tag_v2
            desc = _s(tags.get(TIFFTAG_IMAGE_DESCRIPTION))
            if "|" in desc:
                head, _, json_part = desc.partition("|")
                json_part = json_part.strip()
                try:
                    d = json.loads(json_part)
                    op = str(d.get("operator_id", "")).strip()
                    fp_str = str(d.get("device_fingerprint", "")).strip()
                    ts = str(d.get("captured_at", "")).strip()
                    model = str(d.get("device_model", "")).strip()
                    if op and fp_str and ts:
                        return CapturedMeta(
                            operator_id=op,
                            device_fingerprint=fp_str,
                            captured_at=ts,
                            device_model=model,
                        )
                except Exception:
                    pass
    except Exception:
        return None
    return None


def read_meta(path: str | Path) -> Optional[CapturedMeta]:
    """从 sidecar（首选）→ IFD 私有 tag 65000–65003 → 标准化 tag ImageDescription 顺序回退。"""
    p = Path(path)

    # 1. sidecar（主信源）
    side = _sidecar_path(p)
    if side.exists():
        try:
            with open(side, "r", encoding="utf-8") as fp:
                d = json.load(fp)
            op = str(d.get("operator_id", "")).strip()
            fp_str = str(d.get("device_fingerprint", "")).strip()
            ts = str(d.get("captured_at", "")).strip()
            model = str(d.get("device_model", "")).strip()
            if op and fp_str and ts:
                return CapturedMeta(
                    operator_id=op,
                    device_fingerprint=fp_str,
                    captured_at=ts,
                    device_model=model,
                )
        except Exception:
            pass

    if not p.exists():
        return None

    # 2. IFD 私有 tag 65000–65003（与 exiftool 兼容）
    cm = _from_ifd_private_tags(p)
    if cm is not None:
        return cm

    # 3. 标准化 ImageDescription 镜像（备份）
    cm = _from_standard_image_description(p)
    if cm is not None:
        return cm

    return None


__all__ = [
    "CapturedMeta",
    "build_meta",
    "read_meta",
    "write_meta",
    "TAG_OPERATOR_ID",
    "TAG_DEVICE_FINGERPRINT",
    "TAG_CAPTURED_AT",
    "TAG_DEVICE_MODEL",
    "TIFFTAG_IMAGE_DESCRIPTION",
    "TIFFTAG_MAKE",
    "TIFFTAG_MODEL",
    "TIFFTAG_DATETIME",
    "TIFFTAG_SOFTWARE",
    "TAG_DESCRIPTION",
    "SIDECAR_SUFFIX",
]
