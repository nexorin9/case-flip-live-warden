"""Preprocess layer: TIFF decode + device fingerprint meta write (Phase 4 · task 3 + task 18)."""

from __future__ import annotations

from .decode import (
    DecodeResult,
    decode_tiff,
    has_cv2,
    has_pyvips,
)
from .meta import (
    CapturedMeta,
    build_meta,
    read_meta,
    write_meta,
    TAG_OPERATOR_ID,
    TAG_DEVICE_FINGERPRINT,
    TAG_CAPTURED_AT,
    TAG_DEVICE_MODEL,
    TAG_DESCRIPTION,
    TIFFTAG_IMAGE_DESCRIPTION,
    TIFFTAG_MAKE,
    TIFFTAG_MODEL,
    TIFFTAG_DATETIME,
    TIFFTAG_SOFTWARE,
    SIDECAR_SUFFIX,
)

__all__ = [
    "DecodeResult",
    "decode_tiff",
    "has_cv2",
    "has_pyvips",
    "CapturedMeta",
    "build_meta",
    "read_meta",
    "write_meta",
    "TAG_OPERATOR_ID",
    "TAG_DEVICE_FINGERPRINT",
    "TAG_CAPTURED_AT",
    "TAG_DEVICE_MODEL",
    "TAG_DESCRIPTION",
    "TIFFTAG_IMAGE_DESCRIPTION",
    "TIFFTAG_MAKE",
    "TIFFTAG_MODEL",
    "TIFFTAG_DATETIME",
    "TIFFTAG_SOFTWARE",
    "SIDECAR_SUFFIX",
]
