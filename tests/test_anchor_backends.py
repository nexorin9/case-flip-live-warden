"""tests/test_anchor_backends.py · task 11 / 33 / 34 的单元测试。

覆盖矩阵（与 task.json 第 11 条 step 3 + 33 step 5 + 34 step 1-3 严格对齐）：
- 4 种后端各跑 happy-path 锚定测试（worm / mock_tsa / rfc3161 / judicial）
- 失败重试：MockTSA 注入失败 → 重试 3 次后 fallback 到 WORM（不抛错，status='fallback'）
- 全失败兜底：fallback 也失败 → 返回 status='failed' 回执（不抛错）
- 注册表：register/get/list_backends/build；重复注册覆盖；未注册 KeyError
- 端点零外网硬约束：RFC3161TSA / JudicialChainMock 拒绝非 loopback endpoint
- 后端切换时旧 receipt 仍可读：WORM 写一次，切换到 mock_tsa 后再读 WORM 仍能找到
- AnchorReceipt JSON 序列化往返一致
- 字段校验：merkle_root 非 64 hex → ValueError
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# 让 pytest 直接 `python3 -m pytest` 时能找到 flipwarden
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.ledger import (
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK,
    ANCHOR_BACKEND_MOCK_TSA,
    ANCHOR_BACKEND_NAMES,
    ANCHOR_BACKEND_RFC3161,
    ANCHOR_STATUS_FAILED,
    ANCHOR_STATUS_FALLBACK,
    ANCHOR_STATUS_OK,
    AnchorBackend,
    AnchorError,
    AnchorReceipt,
    JudicialChainMock,
    LocalWORM,
    MockJudicialServer,
    MockRFC3161Server,
    MockTSA,
    RFC3161TSA,
    build,
    get,
    list_backends,
    register,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def worm_dir(tmp_path: Path) -> Path:
    d = tmp_path / "worm"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def sample_root() -> str:
    return "a" * 64


@pytest.fixture
def sample_ts() -> str:
    return "2026-06-30T12:34:56Z"


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_default_backends_registered(self) -> None:
        """默认 5 个后端（含 mock 别名）已注册。"""
        names = list_backends()
        for n in (
            ANCHOR_BACKEND_LOCALWORM,
            ANCHOR_BACKEND_MOCK_TSA,
            ANCHOR_BACKEND_RFC3161,
            ANCHOR_BACKEND_JUDICIAL,
            ANCHOR_BACKEND_MOCK,
        ):
            assert n in names, f"{n} 应在 list_backends() 中"

    def test_get_returns_class(self) -> None:
        cls = get(ANCHOR_BACKEND_LOCALWORM)
        assert cls is LocalWORM

    def test_get_unknown_raises_keyerror(self) -> None:
        with pytest.raises(KeyError):
            get("nonexistent_backend_xyz")

    def test_register_overwrites_same_name(self) -> None:
        class _Fake(AnchorBackend):
            name = "fake_test_anchor"

            def _do_anchor(self, merkle_root, timestamp, *, node_count):
                return AnchorReceipt(
                    backend=self.name,
                    merkle_root=merkle_root,
                    timestamp=timestamp,
                    signature="x" * 64,
                    status=ANCHOR_STATUS_OK,
                    node_count=node_count,
                )

        register("fake_test_anchor", _Fake)
        assert get("fake_test_anchor") is _Fake
        # 重复注册覆盖（不抛错）
        register("fake_test_anchor", _Fake)
        assert get("fake_test_anchor") is _Fake

    def test_register_rejects_invalid_class(self) -> None:
        class _NotBackend:
            pass

        with pytest.raises(TypeError):
            register("invalid_test", _NotBackend)  # type: ignore[arg-type]

    def test_register_rejects_empty_name(self) -> None:
        class _Fake(AnchorBackend):
            name = "fake2"

            def _do_anchor(self, merkle_root, timestamp, *, node_count):
                return AnchorReceipt(  # pragma: no cover
                    backend=self.name,
                    merkle_root=merkle_root,
                    timestamp=timestamp,
                    signature="x",
                    status=ANCHOR_STATUS_OK,
                    node_count=node_count,
                )

        with pytest.raises(ValueError):
            register("", _Fake)

    def test_build_factory(self) -> None:
        """build(name, **kwargs) 按名实例化。"""
        backend = build(ANCHOR_BACKEND_LOCALWORM, worm_dir=Path("/tmp/case_flip_test_worm"))
        assert isinstance(backend, LocalWORM)


# ---------------------------------------------------------------------------
# 实现 1：LocalWORM
# ---------------------------------------------------------------------------


class TestLocalWORM:
    def test_happy_path(self, worm_dir: Path, sample_root: str, sample_ts: str) -> None:
        backend = LocalWORM(worm_dir)
        receipt = backend.anchor(sample_root, sample_ts, node_count=10)
        assert receipt.backend == ANCHOR_BACKEND_LOCALWORM
        assert receipt.merkle_root == sample_root
        assert receipt.timestamp == sample_ts
        assert receipt.status == ANCHOR_STATUS_OK
        assert len(receipt.signature) == 64  # SHA-256 hex
        assert receipt.node_count == 10

        # WORM 文件已落地
        date_part = sample_ts[:10]
        file_path = worm_dir / date_part / f"{sample_root}.json"
        assert file_path.exists()

        # 内容包含所有字段
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        assert payload["merkle_root"] == sample_root
        assert payload["signature"] == receipt.signature
        assert payload["backend"] == ANCHOR_BACKEND_LOCALWORM

    def test_idempotent_anchor(
        self, worm_dir: Path, sample_root: str, sample_ts: str
    ) -> None:
        """同根二次写入：幂等 → 不增文件，details.idempotent=True。"""
        backend = LocalWORM(worm_dir)
        r1 = backend.anchor(sample_root, sample_ts, node_count=5)
        r2 = backend.anchor(sample_root, sample_ts, node_count=5)
        assert r1.status == ANCHOR_STATUS_OK
        assert r2.status == ANCHOR_STATUS_OK
        assert r2.details.get("idempotent") is True
        # signature 一致
        assert r1.signature == r2.signature
        # 目录里仍只有 1 个文件
        date_part = sample_ts[:10]
        files = list((worm_dir / date_part).glob("*.json"))
        assert len(files) == 1

    def test_invalid_root_rejected(self, worm_dir: Path) -> None:
        backend = LocalWORM(worm_dir)
        with pytest.raises(ValueError):
            backend.anchor("not-64-hex", node_count=1)


# ---------------------------------------------------------------------------
# 实现 2：MockTSA
# ---------------------------------------------------------------------------


class TestMockTSA:
    def test_happy_path(self, sample_root: str, sample_ts: str) -> None:
        backend = MockTSA(secret="unit-test-secret")
        receipt = backend.anchor(sample_root, sample_ts, node_count=3)
        assert receipt.backend == ANCHOR_BACKEND_MOCK_TSA
        assert receipt.status == ANCHOR_STATUS_OK
        assert len(receipt.signature) == 64
        # details 含 TSA 风格字段
        assert receipt.details["tsa_kind"] == "mock"
        assert receipt.details["policy_oid"].startswith("1.")
        assert len(receipt.details["serial_number"]) == 32  # uuid5 hex

    def test_different_secret_yields_different_signature(
        self, sample_root: str, sample_ts: str
    ) -> None:
        r1 = MockTSA(secret="A").anchor(sample_root, sample_ts, node_count=1)
        r2 = MockTSA(secret="B").anchor(sample_root, sample_ts, node_count=1)
        assert r1.signature != r2.signature

    def test_deterministic_with_same_secret(
        self, sample_root: str, sample_ts: str
    ) -> None:
        r1 = MockTSA(secret="X").anchor(sample_root, sample_ts, node_count=1)
        r2 = MockTSA(secret="X").anchor(sample_root, sample_ts, node_count=1)
        assert r1.signature == r2.signature


# ---------------------------------------------------------------------------
# 实现 3：RFC3161TSA（mock server + happy path）
# ---------------------------------------------------------------------------


class TestRFC3161TSA:
    def test_endpoint_loopback_only(self) -> None:
        """非 loopback endpoint 拒绝（零外网硬约束）。"""
        with pytest.raises(ValueError):
            RFC3161TSA(endpoint="http://0.0.0.0:7790/rfc3161/tsa")
        with pytest.raises(ValueError):
            RFC3161TSA(endpoint="http://10.0.0.5:7790/rfc3161/tsa")

    def test_happy_path(self, sample_root: str, sample_ts: str) -> None:
        with MockRFC3161Server() as srv:
            backend = RFC3161TSA(
                endpoint=f"http://127.0.0.1:{srv.port}/rfc3161/tsa",
                timeout=2.0,
            )
            receipt = backend.anchor(sample_root, sample_ts, node_count=2)
            assert receipt.status == ANCHOR_STATUS_OK
            assert receipt.backend == ANCHOR_BACKEND_RFC3161
            assert len(receipt.signature) == 64  # mock token hex
            assert srv.tokens == [receipt.signature]

    def test_retry_on_404(self, sample_root: str, sample_ts: str) -> None:
        """404 → AnchorError 触发重试；max_retries=2 仍 fallback。"""
        # mock server 不在 port 7790 启动；endpoint 故意指向不存在的端口
        backend = RFC3161TSA(
            endpoint="http://127.0.0.1:1/rfc3161/tsa",  # 端口 1 通常拒绝
            timeout=0.3,
        )
        fallback = MockTSA(secret="fb")
        receipt = backend.anchor(
            sample_root, sample_ts, node_count=1, max_retries=2, fallback=fallback
        )
        assert receipt.status == ANCHOR_STATUS_FALLBACK
        assert receipt.backend == ANCHOR_BACKEND_MOCK_TSA
        assert receipt.details.get("fallback_from") == ANCHOR_BACKEND_RFC3161
        assert "rfc3161" in receipt.details.get("fallback_reason", "").lower() or \
               "RFC3161" in receipt.details.get("fallback_reason", "")


# ---------------------------------------------------------------------------
# 实现 4：JudicialChainMock
# ---------------------------------------------------------------------------


class TestJudicialChainMock:
    def test_endpoint_loopback_only(self) -> None:
        with pytest.raises(ValueError):
            JudicialChainMock(endpoint="http://0.0.0.0:7791/judicial/store")

    def test_happy_path(self, sample_root: str, sample_ts: str) -> None:
        with MockJudicialServer() as srv:
            backend = JudicialChainMock(
                endpoint=f"http://127.0.0.1:{srv.port}/judicial/store",
                timeout=2.0,
            )
            receipt = backend.anchor(sample_root, sample_ts, node_count=4)
            assert receipt.status == ANCHOR_STATUS_OK
            assert receipt.backend == ANCHOR_BACKEND_JUDICIAL
            assert receipt.signature.startswith("JD-")
            # 存证编号长度合理：JD- + 12 + 8 + 5 = 26+
            assert len(receipt.signature) >= 20
            assert srv.deposits == [receipt.signature]

    def test_fallback_on_chain_down(self, sample_root: str, sample_ts: str) -> None:
        backend = JudicialChainMock(
            endpoint="http://127.0.0.1:1/judicial/store", timeout=0.3
        )
        fallback = LocalWORM(Path("/tmp/case_flip_test_judicial_fb_worm"))
        receipt = backend.anchor(
            sample_root, sample_ts, node_count=1, max_retries=2, fallback=fallback
        )
        assert receipt.status == ANCHOR_STATUS_FALLBACK
        assert receipt.backend == ANCHOR_BACKEND_LOCALWORM
        assert receipt.details.get("fallback_from") == ANCHOR_BACKEND_JUDICIAL


# ---------------------------------------------------------------------------
# 失败兜底：fallback 也失败 → status='failed'
# ---------------------------------------------------------------------------


class TestFailureFallback:
    def test_full_failure_returns_failed_receipt(
        self, sample_root: str, sample_ts: str
    ) -> None:
        """主路径失败 + fallback 失败 → 返回 status='failed'，不抛错。"""

        class _AlwaysFail(AnchorBackend):
            name = "always_fail_test"

            def _do_anchor(self, merkle_root, timestamp, *, node_count):
                raise AnchorError("intentional failure")

        primary = _AlwaysFail()
        fallback = _AlwaysFail()
        # 注册（不污染全局则用 build 不注册；直接构造）
        receipt = primary.anchor(
            sample_root,
            sample_ts,
            node_count=1,
            max_retries=2,
            fallback=fallback,
        )
        assert receipt.status == ANCHOR_STATUS_FAILED
        assert receipt.signature == ""
        assert "intentional failure" in receipt.details.get("error", "")


# ---------------------------------------------------------------------------
# AnchorReceipt JSON 往返
# ---------------------------------------------------------------------------


class TestReceiptSerialization:
    def test_to_json_roundtrip(self, sample_root: str, sample_ts: str) -> None:
        backend = MockTSA(secret="rt")
        r1 = backend.anchor(sample_root, sample_ts, node_count=7)
        s = r1.to_json()
        assert isinstance(s, str)
        d = json.loads(s)
        assert d["backend"] == r1.backend
        assert d["merkle_root"] == r1.merkle_root
        assert d["signature"] == r1.signature
        assert d["status"] == r1.status
        assert d["node_count"] == 7


# ---------------------------------------------------------------------------
# 后端切换时旧 receipt 仍可读
# ---------------------------------------------------------------------------


class TestBackendSwitchHistory:
    def test_worm_receipt_remains_readable_after_switch(
        self, worm_dir: Path, sample_root: str, sample_ts: str
    ) -> None:
        """先用 WORM 锚定 → 切换到 mock_tsa 后，WORM 文件仍在且签名一致。"""
        worm = LocalWORM(worm_dir)
        r1 = worm.anchor(sample_root, sample_ts, node_count=2)
        # 切换到 mock_tsa（不影响历史 WORM 文件）
        mock = MockTSA(secret="switched")
        r2 = mock.anchor(sample_root, sample_ts, node_count=2)
        assert r1.backend == ANCHOR_BACKEND_LOCALWORM
        assert r2.backend == ANCHOR_BACKEND_MOCK_TSA
        # WORM 文件仍在
        date_part = sample_ts[:10]
        files = list((worm_dir / date_part).glob(f"{sample_root}.json"))
        assert len(files) == 1
        # r1 签名仍可读
        assert len(r1.signature) == 64


# ---------------------------------------------------------------------------
# "mock" 别名
# ---------------------------------------------------------------------------


class TestMockAlias:
    def test_mock_alias_resolves_to_mock_tsa(self) -> None:
        backend = build(ANCHOR_BACKEND_MOCK)
        assert isinstance(backend, MockTSA)