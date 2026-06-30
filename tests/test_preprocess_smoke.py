"""公共 smoke：import + 接口存在性（avoid silent missing import）。"""

from __future__ import annotations

import importlib

import pytest


def test_decode_module_importable() -> None:
    mod = importlib.import_module("flipwarden.preprocess.decode")
    assert hasattr(mod, "decode_tiff")
    assert hasattr(mod, "DecodeResult")


def test_meta_module_importable() -> None:
    mod = importlib.import_module("flipwarden.preprocess.meta")
    assert hasattr(mod, "write_meta")
    assert hasattr(mod, "read_meta")
    assert hasattr(mod, "build_meta")


def test_package_reexports() -> None:
    pkg = importlib.import_module("flipwarden.preprocess")
    expected = {"decode_tiff", "read_meta", "write_meta", "build_meta"}
    missing = expected - set(dir(pkg))
    assert not missing, f"preprocess __init__ 未重导出: {missing}"
