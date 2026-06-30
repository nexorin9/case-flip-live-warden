"""tests/test_anchor_cli.py · task 33 deepening of task 11.

覆盖矩阵（与 task.json 第 33 条 step 1-5 严格对齐）：

1. **AnchorBackend ABC 接口契约**（task 33 step 1）
   - ``anchor(merkle_root, timestamp, *, node_count) -> AnchorReceipt``
   - 子类必须实现 ``name`` + ``_do_anchor``
   - 统一入口含重试 + fallback

2. **注册表 4 种后端 + 工厂**（task 33 step 2）
   - ``register('worm', LocalWORM)`` / ``register('mock_tsa', MockTSA)``
     / ``register('rfc3161', RFC3161TSA)`` / ``register('judicial', JudicialChainMock)``
   - ``get(name)`` / ``list_backends()`` / ``build(name, **kwargs)``

3. **force='mock' 默认值**（task 33 step 3）
   - ``force_default_anchor(None) → 'mock'``
   - ``force_default_anchor('') → 'mock'``
   - ``force_default_anchor('worm') → 'worm'``
   - ``force_default_anchor('bad_name') → 'mock'``（强制兜底）
   - CLI 入口 ``flipwarden anchor resolve`` / ``flipwarden anchor build`` 走同一逻辑

4. **AnchorReceipt 格式**（task 33 step 4）
   - 含 ``merkle_root / timestamp / signature / backend / status / node_count / schema_version / details``
   - 长度 64 hex merkle_root 校验

5. **CLI 入口**（task 33 step 3 + 5）
   - ``flipwarden anchor list`` 列出全部后端 + 默认值
   - ``flipwarden anchor show <name>`` 显示元信息
   - ``flipwarden anchor test <name>`` 跑一次 happy-path 锚定
   - ``flipwarden anchor resolve [name]`` 校验兜底逻辑
   - ``flipwarden anchor build --name <n>`` 工厂构造
   - ``flipwarden eval --anchor <name>`` 覆盖 rules.yaml 默认
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.ledger import (
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK,
    ANCHOR_BACKEND_MOCK_TSA,
    ANCHOR_BACKEND_NAMES,
    ANCHOR_BACKEND_RFC3161,
    ANCHOR_RECEIPT_SCHEMA_VERSION,
    ANCHOR_STATUS_FAILED,
    ANCHOR_STATUS_OK,
    AnchorBackend,
    AnchorError,
    AnchorReceipt,
    build,
    get,
    list_backends,
    register,
)
from flipwarden.ledger.anchor_cli import (
    DEFAULT_TEST_NODE_COUNT,
    DEFAULT_TEST_ROOT,
    DEFAULT_TEST_TIMESTAMP,
    _cli_anchor_build,
    _cli_anchor_dispatch,
    _cli_anchor_list,
    _cli_anchor_resolve,
    _cli_anchor_show,
    _cli_anchor_test,
    _build_for_test,
    build_anchor_parser,
    force_default_anchor,
)


# ---------------------------------------------------------------------------
# 1. force_default_anchor() 单元测试
# ---------------------------------------------------------------------------


class TestForceDefaultAnchor:
    def test_none_returns_mock(self) -> None:
        assert force_default_anchor(None) == ANCHOR_BACKEND_MOCK

    def test_empty_string_returns_mock(self) -> None:
        assert force_default_anchor("") == ANCHOR_BACKEND_MOCK

    def test_whitespace_returns_mock(self) -> None:
        assert force_default_anchor("   ") == ANCHOR_BACKEND_MOCK

    def test_non_string_returns_mock(self) -> None:
        assert force_default_anchor(123) == ANCHOR_BACKEND_MOCK  # type: ignore[arg-type]
        assert force_default_anchor([]) == ANCHOR_BACKEND_MOCK  # type: ignore[arg-type]

    def test_valid_backend_passthrough(self) -> None:
        for n in (
            ANCHOR_BACKEND_LOCALWORM,
            ANCHOR_BACKEND_MOCK_TSA,
            ANCHOR_BACKEND_RFC3161,
            ANCHOR_BACKEND_JUDICIAL,
            ANCHOR_BACKEND_MOCK,
        ):
            assert force_default_anchor(n) == n

    def test_invalid_backend_falls_back_to_mock(self) -> None:
        for bad in ("not_a_backend", "WORM", "MOCK_TSA", "fake_anchor"):
            assert force_default_anchor(bad) == ANCHOR_BACKEND_MOCK

    def test_strip_whitespace_around_valid(self) -> None:
        assert force_default_anchor("  worm  ") == ANCHOR_BACKEND_LOCALWORM


# ---------------------------------------------------------------------------
# 2. 注册表 4 种后端（task 33 step 2）
# ---------------------------------------------------------------------------


class TestRegistryFourBackends:
    def test_all_four_backends_registered(self) -> None:
        names = set(list_backends())
        # 5 个：4 种实现 + "mock" 别名
        assert ANCHOR_BACKEND_LOCALWORM in names
        assert ANCHOR_BACKEND_MOCK_TSA in names
        assert ANCHOR_BACKEND_RFC3161 in names
        assert ANCHOR_BACKEND_JUDICIAL in names
        assert ANCHOR_BACKEND_MOCK in names  # mock 别名

    def test_register_worm(self) -> None:
        cls = get(ANCHOR_BACKEND_LOCALWORM)
        from flipwarden.ledger.anchor import LocalWORM

        assert cls is LocalWORM

    def test_register_mock_tsa(self) -> None:
        cls = get(ANCHOR_BACKEND_MOCK_TSA)
        from flipwarden.ledger.anchor import MockTSA

        assert cls is MockTSA

    def test_register_rfc3161(self) -> None:
        cls = get(ANCHOR_BACKEND_RFC3161)
        from flipwarden.ledger.anchor import RFC3161TSA

        assert cls is RFC3161TSA

    def test_register_judicial(self) -> None:
        cls = get(ANCHOR_BACKEND_JUDICIAL)
        from flipwarden.ledger.anchor import JudicialChainMock

        assert cls is JudicialChainMock

    def test_mock_alias_points_to_mock_tsa(self) -> None:
        mock_cls = get(ANCHOR_BACKEND_MOCK)
        mock_tsa_cls = get(ANCHOR_BACKEND_MOCK_TSA)
        assert mock_cls is mock_tsa_cls

    def test_build_factory_constructs(self, tmp_path: Path) -> None:
        # worm
        worm_dir = tmp_path / "worm"
        backend = build(ANCHOR_BACKEND_LOCALWORM, worm_dir=worm_dir)
        assert isinstance(backend, AnchorBackend)
        assert backend.name == ANCHOR_BACKEND_LOCALWORM
        # mock 是 MockTSA 的别名；instance.name = "mock_tsa"
        mock_backend = build(ANCHOR_BACKEND_MOCK)
        assert isinstance(mock_backend, AnchorBackend)
        assert mock_backend.name == ANCHOR_BACKEND_MOCK_TSA

    def test_build_factory_unknown_raises_keyerror(self) -> None:
        with pytest.raises(KeyError):
            build("not_a_backend")

    def test_register_validation(self) -> None:
        from flipwarden.ledger.anchor import LocalWORM

        # 空名 → ValueError
        with pytest.raises(ValueError):
            register("", LocalWORM)  # type: ignore[arg-type]
        # 非法类型（int 不是 class）→ TypeError
        with pytest.raises((TypeError, ValueError)):
            register("bad", 123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. AnchorBackend ABC + 统一入口（task 33 step 1）
# ---------------------------------------------------------------------------


class TestAnchorBackendABC:
    def test_abc_cannot_instantiate_directly(self) -> None:
        with pytest.raises(TypeError):
            AnchorBackend()  # type: ignore[abstract]

    def test_anchor_rejects_non_64hex_root(self, tmp_path: Path) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        with pytest.raises(ValueError):
            backend.anchor("tooshort", node_count=0)
        # 长度 != 64 → ValueError（anchor.py 仅校验长度；不在 anchor() 内做 hex 校验）

    def test_anchor_rejects_negative_node_count(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        with pytest.raises(ValueError):
            backend.anchor(DEFAULT_TEST_ROOT, node_count=-1)

    def test_anchor_returns_receipt(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        receipt = backend.anchor(DEFAULT_TEST_ROOT, node_count=1)
        assert isinstance(receipt, AnchorReceipt)
        assert receipt.merkle_root == DEFAULT_TEST_ROOT
        # "mock" 是 MockTSA 的别名（task 11 既有设计），instance.name = "mock_tsa"
        assert receipt.backend == ANCHOR_BACKEND_MOCK_TSA
        assert receipt.status == ANCHOR_STATUS_OK
        assert receipt.node_count == 1
        assert receipt.schema_version == ANCHOR_RECEIPT_SCHEMA_VERSION
        assert isinstance(receipt.signature, str) and receipt.signature

    def test_anchor_default_timestamp_filled(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        receipt = backend.anchor(DEFAULT_TEST_ROOT, node_count=0)
        assert receipt.timestamp  # 自动填当前 UTC ISO 8601
        assert "T" in receipt.timestamp  # ISO 8601 形态

    def test_anchor_explicit_timestamp_honored(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        receipt = backend.anchor(
            DEFAULT_TEST_ROOT, "2026-06-30T00:00:00Z", node_count=5
        )
        assert receipt.timestamp == "2026-06-30T00:00:00Z"
        assert receipt.node_count == 5


# ---------------------------------------------------------------------------
# 4. AnchorReceipt 格式（task 33 step 4）
# ---------------------------------------------------------------------------


class TestAnchorReceiptFormat:
    def test_receipt_has_all_required_fields(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        receipt = backend.anchor(DEFAULT_TEST_ROOT, node_count=1)
        d = receipt.to_dict()
        # 必须含：merkle_root + timestamp + signature + backend
        assert "merkle_root" in d
        assert "timestamp" in d
        assert "signature" in d
        assert "backend" in d
        assert "status" in d
        assert "node_count" in d
        assert "schema_version" in d
        assert "details" in d

    def test_receipt_json_roundtrip(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        receipt = backend.anchor(DEFAULT_TEST_ROOT, node_count=2)
        j = receipt.to_json()
        d = json.loads(j)
        assert d["merkle_root"] == DEFAULT_TEST_ROOT
        # "mock" → MockTSA instance；name = "mock_tsa"
        assert d["backend"] == ANCHOR_BACKEND_MOCK_TSA
        assert d["status"] == ANCHOR_STATUS_OK
        assert d["node_count"] == 2

    def test_worm_receipt_signature_is_sha256_hex(self, tmp_path: Path) -> None:
        backend = build(ANCHOR_BACKEND_LOCALWORM, worm_dir=tmp_path / "worm")
        receipt = backend.anchor(DEFAULT_TEST_ROOT, node_count=1)
        assert len(receipt.signature) == 64  # SHA-256 hex
        assert all(c in "0123456789abcdef" for c in receipt.signature)

    def test_worm_receipt_is_idempotent(self, tmp_path: Path) -> None:
        backend = build(ANCHOR_BACKEND_LOCALWORM, worm_dir=tmp_path / "worm")
        r1 = backend.anchor(DEFAULT_TEST_ROOT, node_count=1)
        r2 = backend.anchor(DEFAULT_TEST_ROOT, node_count=1)
        # 同根二次写入 → 幂等
        assert r1.signature == r2.signature
        assert r1.details.get("idempotent") is False  # 第一次
        assert r2.details.get("idempotent") is True  # 第二次


# ---------------------------------------------------------------------------
# 5. CLI 入口（task 33 step 3 + 5）
# ---------------------------------------------------------------------------


class TestCLIList:
    def test_list_returns_0(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_list([])
        assert rc == 0
        captured = capsys.readouterr()
        # 至少包含 4 种后端 + mock
        for n in ANCHOR_BACKEND_NAMES:
            assert n in captured.out

    def test_list_marks_default(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_list([])
        assert rc == 0
        captured = capsys.readouterr()
        # mock 是默认（带 * 标记）
        assert "默认 = mock" in captured.out or "*" in captured.out

    def test_list_json_shape(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_list(["--json"])
        assert rc == 0
        captured = capsys.readouterr()
        out = json.loads(captured.out)
        assert out["schema_version"] == "anchor_list/1"
        assert out["count"] >= 4
        for b in out["backends"]:
            assert "name" in b
            assert "description" in b
            assert "is_default" in b
        # 找到 mock 标记
        defaults = [b for b in out["backends"] if b["is_default"]]
        assert len(defaults) == 1
        assert defaults[0]["name"] == ANCHOR_BACKEND_MOCK


class TestCLIShow:
    def test_show_worm(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_show([ANCHOR_BACKEND_LOCALWORM])
        assert rc == 0
        captured = capsys.readouterr()
        assert "worm" in captured.out
        assert "worm_dir" in captured.out
        assert "zero-outbound" in captured.out

    def test_show_rfc3161(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_show([ANCHOR_BACKEND_RFC3161])
        assert rc == 0
        captured = capsys.readouterr()
        assert "rfc3161" in captured.out
        assert "127.0.0.1 only" in captured.out
        assert "endpoint" in captured.out

    def test_show_unknown_returns_1(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_show(["not_a_backend"])
        assert rc == 1
        captured = capsys.readouterr()
        assert "unknown" in captured.err.lower() or "error" in captured.err.lower()

    def test_show_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_show([ANCHOR_BACKEND_MOCK, "--json"])
        assert rc == 0
        captured = capsys.readouterr()
        d = json.loads(captured.out)
        assert d["name"] == ANCHOR_BACKEND_MOCK
        assert d["is_default"] is True
        assert "default_construction" in d


class TestCLITest:
    def test_test_mock_happy_path(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_test([ANCHOR_BACKEND_MOCK])
        assert rc == 0
        captured = capsys.readouterr()
        assert "OK" in captured.out
        assert DEFAULT_TEST_ROOT[:8] in captured.out

    def test_test_worm_happy_path(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test(
            [ANCHOR_BACKEND_LOCALWORM, "--worm-dir", str(tmp_path / "worm")]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert "OK" in captured.out
        # 文件落盘
        out_dir = tmp_path / "worm" / DEFAULT_TEST_TIMESTAMP[:10]
        assert out_dir.exists()
        assert (out_dir / f"{DEFAULT_TEST_ROOT}.json").exists()

    def test_test_unknown_returns_1(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test(["not_a_backend"])
        assert rc == 1
        captured = capsys.readouterr()
        assert "unknown" in captured.err.lower() or "error" in captured.err.lower()

    def test_test_invalid_root_returns_1(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test([ANCHOR_BACKEND_MOCK, "--root", "tooshort"])
        assert rc == 1
        captured = capsys.readouterr()
        assert "64 hex" in captured.err

    def test_test_json_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_test([ANCHOR_BACKEND_MOCK, "--json"])
        assert rc == 0
        captured = capsys.readouterr()
        out = json.loads(captured.out)
        assert out["schema_version"] == "anchor_test/1"
        assert out["ok"] is True
        assert "receipt" in out
        assert out["receipt"]["merkle_root"] == DEFAULT_TEST_ROOT
        # "mock" 是 MockTSA 别名，receipt.backend 来自 instance.name
        assert out["receipt"]["backend"] == ANCHOR_BACKEND_MOCK_TSA
        assert out["receipt"]["status"] == ANCHOR_STATUS_OK

    def test_test_rfc3161_no_server_returns_2(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # RFC3161TSA 没有可联通的 server → fallback 也不会自动触发
        # （fallback 需显式传入），返回 status=failed → exit 2
        rc = _cli_anchor_test(
            [
                ANCHOR_BACKEND_RFC3161,
                "--endpoint",
                "http://127.0.0.1:1/rfc3161/tsa",
            ]
        )
        # anchor() 内部 fallback=None → status=failed（不是抛错）
        # _cli_anchor_test 把 status != ok 视为 exit 2
        assert rc == 2
        captured = capsys.readouterr()
        out = json.loads(captured.out) if captured.out.strip().startswith("{") else None
        if out is not None:
            assert out["ok"] is False
            assert out["receipt"]["status"] == ANCHOR_STATUS_FAILED


class TestCLIResolve:
    def test_resolve_none(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_resolve([])
        assert rc == 0
        captured = capsys.readouterr()
        assert ANCHOR_BACKEND_MOCK in captured.out
        assert "兜底" in captured.out or "fell_back" in captured.out

    def test_resolve_valid(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_resolve([ANCHOR_BACKEND_LOCALWORM])
        assert rc == 0
        captured = capsys.readouterr()
        assert ANCHOR_BACKEND_LOCALWORM in captured.out
        # 合法后端不触发兜底
        assert "兜底" not in captured.out

    def test_resolve_invalid_falls_back(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_resolve(["not_a_backend"])
        assert rc == 0
        captured = capsys.readouterr()
        assert ANCHOR_BACKEND_MOCK in captured.out
        assert "兜底" in captured.out

    def test_resolve_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_resolve(["--json"])
        assert rc == 0
        captured = capsys.readouterr()
        out = json.loads(captured.out)
        assert out["resolved"] == ANCHOR_BACKEND_MOCK
        assert out["fell_back_to_mock"] is True
        assert out["is_default"] is True

    def test_resolve_valid_json(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_resolve([ANCHOR_BACKEND_JUDICIAL, "--json"])
        assert rc == 0
        captured = capsys.readouterr()
        out = json.loads(captured.out)
        assert out["resolved"] == ANCHOR_BACKEND_JUDICIAL
        assert out["fell_back_to_mock"] is False


class TestCLIBuild:
    def test_build_worm(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_build(
            ["--name", ANCHOR_BACKEND_LOCALWORM, "--worm-dir", str(tmp_path / "worm")]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert ANCHOR_BACKEND_LOCALWORM in captured.out
        assert "LocalWORM" in captured.out
        assert str(tmp_path / "worm") in captured.out

    def test_build_mock(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_build(["--name", ANCHOR_BACKEND_MOCK])
        assert rc == 0
        captured = capsys.readouterr()
        assert ANCHOR_BACKEND_MOCK in captured.out
        assert "MockTSA" in captured.out

    def test_build_invalid_name_falls_back_with_warn(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_build(["--name", "not_a_backend"])
        assert rc == 0
        captured = capsys.readouterr()
        # 强制回退到 mock + warn
        assert "warn" in captured.err.lower()
        assert ANCHOR_BACKEND_MOCK in captured.out


# ---------------------------------------------------------------------------
# 6. CLI dispatch + main 集成（task 33 step 3）
# ---------------------------------------------------------------------------


class TestCLIDispatch:
    def _make_args(self, **kwargs: object) -> object:
        """构造一个简单的 namespace 对象模拟 argparse 输出。"""
        import argparse

        defaults = {
            "anchor_cmd": "list",
            "json": False,
            "name": None,
            "root": None,
            "timestamp": None,
            "node_count": DEFAULT_TEST_NODE_COUNT,
            "worm_dir": None,
            "endpoint": None,
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_dispatch_list(self, capsys: pytest.CaptureFixture[str]) -> None:
        ns = self._make_args(anchor_cmd="list")
        rc = _cli_anchor_dispatch(ns)
        assert rc == 0
        out = capsys.readouterr().out
        assert "anchor list" in out

    def test_dispatch_resolve(self, capsys: pytest.CaptureFixture[str]) -> None:
        ns = self._make_args(anchor_cmd="resolve", name="worm")
        rc = _cli_anchor_dispatch(ns)
        assert rc == 0
        out = capsys.readouterr().out
        assert "anchor resolve" in out
        assert "worm" in out

    def test_dispatch_unknown_returns_1(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ns = self._make_args(anchor_cmd="never_heard_of_it")
        rc = _cli_anchor_dispatch(ns)
        assert rc == 1
        assert "error" in capsys.readouterr().err.lower()


# ---------------------------------------------------------------------------
# 7. CLI 顶层 main() 集成（--anchor 参数接入 eval）
# ---------------------------------------------------------------------------


class TestMainIntegration:
    def test_main_anchor_list(self, capsys: pytest.CaptureFixture[str]) -> None:
        from flipwarden.__main__ import main

        rc = main(["anchor", "list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "anchor list" in out

    def test_main_anchor_resolve(self, capsys: pytest.CaptureFixture[str]) -> None:
        from flipwarden.__main__ import main

        rc = main(["anchor", "resolve", "worm"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "worm" in out

    def test_main_eval_with_anchor_flag(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``flipwarden eval <tiff> --anchor <name>`` 跑通 + JSON 含 anchor 字段。"""
        from flipwarden.__main__ import main

        # 准备一张 fixture
        from PIL import Image
        import numpy as np

        tiff = tmp_path / "test_clear.tif"
        arr = np.full((64, 64), 220, dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(tiff, format="TIFF")

        # 复制 flipwarden/rules/config.yaml 到临时目录
        import shutil

        rules_dir = tmp_path / "rules"
        rules_dir.mkdir()
        shutil.copy(ROOT / "flipwarden" / "rules" / "config.yaml", rules_dir / "config.yaml")

        rc = main(
            [
                "eval",
                str(tiff),
                "--rules",
                str(rules_dir / "config.yaml"),
                "--anchor",
                "mock",
                "--json",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        # task 33 深化：anchor 字段被附加
        assert "anchor" in d
        assert d["anchor"]["cli_arg"] == "mock"
        assert d["anchor"]["resolved"] == ANCHOR_BACKEND_MOCK
        assert d["anchor"]["force_default"] == "mock"

    def test_main_eval_with_invalid_anchor_falls_back_to_mock(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``--anchor bad_name`` → force='mock' 兜底；不抛错。"""
        from flipwarden.__main__ import main

        from PIL import Image
        import numpy as np

        tiff = tmp_path / "test_clear.tif"
        arr = np.full((64, 64), 220, dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(tiff, format="TIFF")

        import shutil

        rules_dir = tmp_path / "rules"
        rules_dir.mkdir()
        shutil.copy(ROOT / "flipwarden" / "rules" / "config.yaml", rules_dir / "config.yaml")

        rc = main(
            [
                "eval",
                str(tiff),
                "--rules",
                str(rules_dir / "config.yaml"),
                "--anchor",
                "not_a_backend",
                "--json",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        # force_default_anchor 强制兜底
        assert d["anchor"]["cli_arg"] == "not_a_backend"
        assert d["anchor"]["resolved"] == ANCHOR_BACKEND_MOCK
        assert d["anchor"]["force_default"] == "mock"


# ---------------------------------------------------------------------------
# 8. 与 task 11 既有 anchor_backends 测试的契约稳定性
# ---------------------------------------------------------------------------


class TestContractStability:
    def test_anchor_backend_names_tuple_complete(self) -> None:
        # 5 个后端（含 mock 别名）全部列出
        assert len(ANCHOR_BACKEND_NAMES) == 5
        assert ANCHOR_BACKEND_LOCALWORM in ANCHOR_BACKEND_NAMES
        assert ANCHOR_BACKEND_MOCK_TSA in ANCHOR_BACKEND_NAMES
        assert ANCHOR_BACKEND_RFC3161 in ANCHOR_BACKEND_NAMES
        assert ANCHOR_BACKEND_JUDICIAL in ANCHOR_BACKEND_NAMES
        assert ANCHOR_BACKEND_MOCK in ANCHOR_BACKEND_NAMES

    def test_default_test_root_is_64_hex(self) -> None:
        assert len(DEFAULT_TEST_ROOT) == 64
        assert all(c in "0123456789abcdef" for c in DEFAULT_TEST_ROOT)

    def test_default_test_timestamp_is_iso(self) -> None:
        assert "T" in DEFAULT_TEST_TIMESTAMP
        assert DEFAULT_TEST_TIMESTAMP.endswith("Z")
