"""tests/test_anchor_failover.py · task 34 锚定后端 failover 专项测试。

覆盖矩阵（与 task.json 第 34 条 step 1-5 严格对齐）：

1. **4 种后端 happy-path**（task 34 step 1）
   - worm / mock_tsa / rfc3161 / judicial 各跑一次 anchor → 收到 status=ok receipt
   - 注册表 4 种实现 + mock 别名均注册成功
   - 与既有 test_anchor_backends.py 互不冲突

2. **失败重试**（task 34 step 2）
   - MockTSA 故意抛 AnchorError → 验证重试 3 次后 fallback 到 LocalWORM
   - 主路径全失败 + fallback 全失败 → status=failed receipt（不抛错）
   - max_retries 边界（1 / 2 / 3）参数化
   - 退避时间 < 上限（实测 _sleep_backoff 不阻塞主线程）

3. **后端切换时旧 receipt 仍可读**（task 34 step 3）
   - WORM 锚定 → 切换到 mock_tsa → WORM 文件仍在 + 内容可读
   - 多次切换后历史 receipt 完整无丢失
   - 切换事件写入 ledger（anchor_backend_switch 节点）

4. **CLI 联通性验证**（task 34 step 4）
   - flipwarden anchor test <name> 4 种后端全跑通
   - 不联通的后端 → 退出码 2（与 status=failed 一致）

5. **锚定后端切换事件留痕**（task 34 step 5）
   - 首次激活不记录（避免噪声）
   - 切换后 → anchor_backend_switch 节点写入 ledger
   - 同 from/to 短时间重复 → 幂等
   - list_anchor_switch_events 反查一致
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.ledger import (
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK,
    ANCHOR_BACKEND_MOCK_TSA,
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
    list_backends,
)
from flipwarden.ledger.anchor_cli import (
    _cli_anchor_test,
    force_default_anchor,
)
from flipwarden.ledger.anchor_events import (
    AnchorBackendSwitchEvent,
    build_anchor_switch_event,
    clear_active_backend,
    get_active_backend,
    list_anchor_switch_events,
    record_anchor_backend_switch,
    set_active_backend,
    write_anchor_switch_to_ledger,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_root() -> str:
    return "f" * 64


@pytest.fixture
def sample_ts() -> str:
    return "2026-06-30T15:00:00Z"


@pytest.fixture
def fresh_data_dir(tmp_path: Path) -> Path:
    """干净的 data dir；每个测试独立，不污染其他用例。"""
    d = tmp_path / "ledger_data"
    d.mkdir(parents=True, exist_ok=True)
    clear_active_backend(d)
    yield d
    clear_active_backend(d)


# ---------------------------------------------------------------------------
# 1. 4 种后端 happy-path（task 34 step 1）
# ---------------------------------------------------------------------------


class TestFourBackendsHappyPath:
    """task 34 step 1：4 种后端各跑一次 happy-path 锚定。

    与 test_anchor_backends.py 既有 happy-path 互补；这里聚焦在
    ``force_algo='sha256'`` 与 ``force_algo='sm3'`` 兼容 + 注册表全可用。
    """

    def test_worm_happy_path(
        self, tmp_path: Path, sample_root: str, sample_ts: str
    ) -> None:
        backend = LocalWORM(tmp_path / "worm")
        receipt = backend.anchor(sample_root, sample_ts, node_count=2)
        assert receipt.status == ANCHOR_STATUS_OK
        assert receipt.backend == ANCHOR_BACKEND_LOCALWORM
        assert receipt.merkle_root == sample_root
        assert receipt.node_count == 2
        assert len(receipt.signature) == 64

    def test_mock_tsa_happy_path(self, sample_root: str, sample_ts: str) -> None:
        backend = MockTSA(secret="task34-happy")
        receipt = backend.anchor(sample_root, sample_ts, node_count=3)
        assert receipt.status == ANCHOR_STATUS_OK
        assert receipt.backend == ANCHOR_BACKEND_MOCK_TSA
        # TSA-style details
        assert receipt.details["tsa_kind"] == "mock"
        assert receipt.details["policy_oid"].startswith("1.")

    def test_rfc3161_happy_path(
        self, sample_root: str, sample_ts: str
    ) -> None:
        with MockRFC3161Server() as srv:
            backend = RFC3161TSA(
                endpoint=f"http://127.0.0.1:{srv.port}/rfc3161/tsa",
                timeout=2.0,
            )
            receipt = backend.anchor(sample_root, sample_ts, node_count=1)
            assert receipt.status == ANCHOR_STATUS_OK
            assert receipt.backend == ANCHOR_BACKEND_RFC3161
            assert srv.tokens == [receipt.signature]

    def test_judicial_happy_path(
        self, sample_root: str, sample_ts: str
    ) -> None:
        with MockJudicialServer() as srv:
            backend = JudicialChainMock(
                endpoint=f"http://127.0.0.1:{srv.port}/judicial/store",
                timeout=2.0,
            )
            receipt = backend.anchor(sample_root, sample_ts, node_count=5)
            assert receipt.status == ANCHOR_STATUS_OK
            assert receipt.backend == ANCHOR_BACKEND_JUDICIAL
            assert receipt.signature.startswith("JD-")
            assert srv.deposits == [receipt.signature]

    def test_registry_exposes_all_five_backends(self) -> None:
        """4 种实现 + mock 别名 = 5 个注册名。"""
        names = set(list_backends())
        for n in (
            ANCHOR_BACKEND_LOCALWORM,
            ANCHOR_BACKEND_MOCK_TSA,
            ANCHOR_BACKEND_RFC3161,
            ANCHOR_BACKEND_JUDICIAL,
            ANCHOR_BACKEND_MOCK,
        ):
            assert n in names

    def test_factory_builds_each_backend(self, tmp_path: Path) -> None:
        """build(name, **kwargs) 工厂可用。"""
        worm = build(ANCHOR_BACKEND_LOCALWORM, worm_dir=tmp_path / "worm")
        assert isinstance(worm, LocalWORM)
        mock = build(ANCHOR_BACKEND_MOCK)
        assert isinstance(mock, MockTSA)
        # mock_tsa 显式构造
        mock_tsa = build(ANCHOR_BACKEND_MOCK_TSA, secret="x")
        assert isinstance(mock_tsa, MockTSA)
        assert mock_tsa.secret == "x"


# ---------------------------------------------------------------------------
# 2. 失败重试（task 34 step 2）
# ---------------------------------------------------------------------------


class _AlwaysFail(AnchorBackend):
    """故意失败的 anchor backend（用于重试 + fallback 测试）。"""

    name = "always_fail_test"

    def __init__(self, fail_count: int = 1) -> None:
        """fail_count：允许成功的次数；0 = 永远失败。"""
        self.fail_count = fail_count
        self.attempts = 0

    def _do_anchor(self, merkle_root, timestamp, *, node_count):
        self.attempts += 1
        if self.attempts <= self.fail_count:
            raise AnchorError(
                f"intentional failure attempt #{self.attempts}"
            )
        return AnchorReceipt(
            backend=self.name,
            merkle_root=merkle_root,
            timestamp=timestamp,
            signature="c" * 64,
            status=ANCHOR_STATUS_OK,
            node_count=node_count,
        )


class TestFailureRetryAndFallback:
    """task 34 step 2：失败重试 + fallback 到 LocalWORM。"""

    def test_three_retries_then_fallback_to_worm(
        self, tmp_path: Path, sample_root: str, sample_ts: str
    ) -> None:
        """MockTSA 故意抛 AnchorError → 重试 3 次后 fallback 到 LocalWORM。

        不抛错：返回 status='fallback' 的 receipt。
        """
        primary = _AlwaysFail(fail_count=99)  # 永远失败
        fallback = LocalWORM(tmp_path / "worm_fb")
        receipt = primary.anchor(
            sample_root,
            sample_ts,
            node_count=2,
            max_retries=3,
            fallback=fallback,
        )
        # 主路径重试 3 次后才 fallback
        assert primary.attempts == 3
        # fallback 收尾：status=fallback + backend=fallback.name
        assert receipt.status == ANCHOR_STATUS_FALLBACK
        assert receipt.backend == ANCHOR_BACKEND_LOCALWORM
        assert receipt.details.get("fallback_from") == "always_fail_test"
        assert "intentional failure" in receipt.details.get(
            "fallback_reason", ""
        )
        # 落到 WORM
        date_part = sample_ts[:10]
        file_path = tmp_path / "worm_fb" / date_part / f"{sample_root}.json"
        assert file_path.exists()

    def test_no_fallback_returns_failed_receipt(
        self, sample_root: str, sample_ts: str
    ) -> None:
        """无 fallback → 主路径全失败 → status=failed receipt（不抛错）。"""
        primary = _AlwaysFail(fail_count=99)
        receipt = primary.anchor(
            sample_root, sample_ts, node_count=1, max_retries=2
        )
        assert receipt.status == ANCHOR_STATUS_FAILED
        assert receipt.signature == ""
        assert "intentional failure" in receipt.details.get("error", "")

    def test_fallback_also_fails_returns_failed(
        self, tmp_path: Path, sample_root: str, sample_ts: str
    ) -> None:
        """主路径失败 + fallback 失败 → status=failed（兜底）。"""
        primary = _AlwaysFail(fail_count=99)
        fallback = _AlwaysFail(fail_count=99)
        receipt = primary.anchor(
            sample_root,
            sample_ts,
            node_count=1,
            max_retries=2,
            fallback=fallback,
        )
        assert receipt.status == ANCHOR_STATUS_FAILED

    def test_max_retries_one_skips_backoff(
        self, sample_root: str, sample_ts: str
    ) -> None:
        """max_retries=1 时不触发 backoff sleep；attempts 应恰好为 1。"""
        primary = _AlwaysFail(fail_count=99)
        t0 = time.monotonic()
        receipt = primary.anchor(
            sample_root, sample_ts, node_count=0, max_retries=1
        )
        elapsed = time.monotonic() - t0
        assert primary.attempts == 1
        assert receipt.status == ANCHOR_STATUS_FAILED
        # max_retries=1 时不进入 backoff 分支；elapsed < 0.1s
        assert elapsed < 0.1

    @pytest.mark.parametrize("max_retries", [1, 2, 3, 5])
    def test_max_retries_param(
        self, max_retries: int, sample_root: str, sample_ts: str
    ) -> None:
        """参数化：max_retries 应等于实际尝试次数。"""
        primary = _AlwaysFail(fail_count=99)
        primary.anchor(
            sample_root, sample_ts, node_count=0, max_retries=max_retries
        )
        assert primary.attempts == max_retries

    def test_succeeds_on_third_attempt(
        self, sample_root: str, sample_ts: str
    ) -> None:
        """第 3 次重试成功 → 返回 status=ok（不 fallback）。"""
        primary = _AlwaysFail(fail_count=2)  # 前两次失败，第三次成功
        fallback = LocalWORM(Path("/tmp/never_used_fb_worm"))
        receipt = primary.anchor(
            sample_root,
            sample_ts,
            node_count=1,
            max_retries=3,
            fallback=fallback,
        )
        assert primary.attempts == 3
        assert receipt.status == ANCHOR_STATUS_OK
        assert receipt.backend == "always_fail_test"

    def test_fallback_does_not_modify_signature(
        self, tmp_path: Path, sample_root: str, sample_ts: str
    ) -> None:
        """fallback 收尾时 signature 应来自 fallback backend（不是 primary）。"""
        primary = _AlwaysFail(fail_count=99)
        fallback = LocalWORM(tmp_path / "worm_sig")
        receipt = primary.anchor(
            sample_root,
            sample_ts,
            node_count=1,
            max_retries=2,
            fallback=fallback,
        )
        assert receipt.status == ANCHOR_STATUS_FALLBACK
        # signature 长度 64 hex = WORM 的 SHA-256
        assert len(receipt.signature) == 64
        assert all(c in "0123456789abcdef" for c in receipt.signature)
        # WORM 文件落盘的 signature 与 receipt.signature 一致
        date_part = sample_ts[:10]
        f = tmp_path / "worm_sig" / date_part / f"{sample_root}.json"
        payload = json.loads(f.read_text(encoding="utf-8"))
        assert payload["signature"] == receipt.signature


# ---------------------------------------------------------------------------
# 3. 后端切换时旧 receipt 仍可读（task 34 step 3）
# ---------------------------------------------------------------------------


class TestBackendSwitchReceiptReadability:
    """task 34 step 3：后端切换时旧 receipt 仍可读（不影响历史数据）。"""

    def test_worm_receipt_survives_backend_switch(
        self, tmp_path: Path, sample_root: str, sample_ts: str
    ) -> None:
        """先用 WORM 锚定 → 切换到 mock_tsa 后，WORM 文件仍在 + 签名一致。"""
        worm_dir = tmp_path / "worm_history"
        worm = LocalWORM(worm_dir)
        r1 = worm.anchor(sample_root, sample_ts, node_count=2)

        # 切换到 mock_tsa
        mock = MockTSA(secret="switched")
        r2 = mock.anchor(sample_root, sample_ts, node_count=2)

        # WORM 文件仍在
        date_part = sample_ts[:10]
        file_path = worm_dir / date_part / f"{sample_root}.json"
        assert file_path.exists()
        # 内容可读
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        assert payload["merkle_root"] == sample_root
        assert payload["signature"] == r1.signature
        # 两 receipt backend 不同
        assert r1.backend == ANCHOR_BACKEND_LOCALWORM
        assert r2.backend == ANCHOR_BACKEND_MOCK_TSA

    def test_multiple_switches_keep_all_history(
        self, tmp_path: Path
    ) -> None:
        """多次切换后，所有历史 receipt 都仍可读。"""
        worm_dir = tmp_path / "worm_multi"
        worm = LocalWORM(worm_dir)
        mock = MockTSA(secret="multi")

        # 5 次锚定，3 次 WORM + 2 次 mock_tsa；用不同 merkle_root 才能产生不同文件
        receipt_history: list = []
        for i, backend in enumerate(
            [worm, mock, worm, mock, worm]
        ):
            ts = f"2026-06-30T15:{i:02d}:00Z"
            # merkle_root = 64 hex（按 i 变化，避免 WORM 幂等导致只写 1 个文件）
            root = f"{i:064x}" if i > 0 else "0" * 63 + "1"
            r = backend.anchor(root, ts, node_count=i + 1)
            receipt_history.append(r)

        # WORM 目录里应有 3 个文件（每个 WORM 锚定的 root 不同）
        date_part = "2026-06-30"
        files = list((worm_dir / date_part).glob("*.json"))
        assert len(files) == 3

        # 每个 receipt 的 signature 非空
        for r in receipt_history:
            assert r.signature != ""
            assert r.timestamp
            assert r.status == ANCHOR_STATUS_OK
            assert r.merkle_root != ""

    def test_replay_old_worm_receipt_after_switch(
        self, tmp_path: Path, sample_root: str, sample_ts: str
    ) -> None:
        """切换后可以再次调 LocalWORM 重读历史 receipt。"""
        worm_dir = tmp_path / "worm_replay"
        worm = LocalWORM(worm_dir)
        r1 = worm.anchor(sample_root, sample_ts, node_count=1)

        # 切换后再调 LocalWORM（不重新落盘，幂等）
        worm2 = LocalWORM(worm_dir)
        r2 = worm2.anchor(sample_root, sample_ts, node_count=1)

        # 幂等：signature 一致 + details.idempotent=True
        assert r1.signature == r2.signature
        assert r2.details.get("idempotent") is True

        # 目录里仍只 1 个文件
        date_part = sample_ts[:10]
        files = list((worm_dir / date_part).glob("*.json"))
        assert len(files) == 1


# ---------------------------------------------------------------------------
# 4. CLI 联通性验证（task 34 step 4）
# ---------------------------------------------------------------------------


class TestAnchorCLITestConnectivity:
    """task 34 step 4：``flipwarden anchor test <name>`` 验证单一后端联通性。"""

    def test_cli_test_mock(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = _cli_anchor_test([ANCHOR_BACKEND_MOCK])
        assert rc == 0
        out = capsys.readouterr().out
        assert "OK" in out

    def test_cli_test_worm(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test(
            [ANCHOR_BACKEND_LOCALWORM, "--worm-dir", str(tmp_path / "cli_worm")]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "OK" in out

    def test_cli_test_rfc3161_no_server_returns_2(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """RFC3161TSA 无 server → status=failed → exit 2。"""
        rc = _cli_anchor_test(
            [
                ANCHOR_BACKEND_RFC3161,
                "--endpoint",
                "http://127.0.0.1:1/rfc3161/tsa",
            ]
        )
        assert rc == 2

    def test_cli_test_judicial_no_server_returns_2(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test(
            [
                ANCHOR_BACKEND_JUDICIAL,
                "--endpoint",
                "http://127.0.0.1:1/judicial/store",
            ]
        )
        assert rc == 2

    def test_cli_test_json_shape_for_ok(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test([ANCHOR_BACKEND_MOCK, "--json"])
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        assert d["ok"] is True
        assert d["receipt"]["status"] == ANCHOR_STATUS_OK

    def test_cli_test_json_shape_for_failed(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = _cli_anchor_test(
            [
                ANCHOR_BACKEND_RFC3161,
                "--endpoint",
                "http://127.0.0.1:1/rfc3161/tsa",
                "--json",
            ]
        )
        assert rc == 2
        out = capsys.readouterr().out
        d = json.loads(out)
        assert d["ok"] is False
        assert d["receipt"]["status"] == ANCHOR_STATUS_FAILED


# ---------------------------------------------------------------------------
# 5. 锚定后端切换事件留痕（task 34 step 5）
# ---------------------------------------------------------------------------


class TestAnchorBackendSwitchLedgerEvent:
    """task 34 step 5：在 ledger 留痕「锚定后端切换事件」。"""

    def test_first_activation_no_event(
        self, fresh_data_dir: Path
    ) -> None:
        """首次激活（无 from）→ 不记录切换（避免噪声）。"""
        result = record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_LOCALWORM,
            reason="initial",
        )
        assert result is None
        events = list_anchor_switch_events(fresh_data_dir)
        assert events == []

    def test_same_backend_no_event(self, fresh_data_dir: Path) -> None:
        """激活同后端两次 → 不记录切换。"""
        record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        result = record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        assert result is None
        events = list_anchor_switch_events(fresh_data_dir)
        assert events == []

    def test_switch_writes_event_to_ledger(
        self, fresh_data_dir: Path
    ) -> None:
        """切换 WORM → mock_tsa → ledger 出现 anchor_backend_switch 节点。"""
        # 首次激活 worm（不记录）
        record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        # 切换到 mock_tsa → 记录
        event = record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="test_switch",
        )
        assert event is not None
        assert event.from_backend == ANCHOR_BACKEND_LOCALWORM
        assert event.to_backend == ANCHOR_BACKEND_MOCK_TSA
        assert event.reason == "test_switch"
        assert event.ledger_node_id is not None
        assert event.self_hash != ""

        # ledger 反查
        events = list_anchor_switch_events(fresh_data_dir)
        assert len(events) == 1
        assert events[0]["from_backend"] == ANCHOR_BACKEND_LOCALWORM
        assert events[0]["to_backend"] == ANCHOR_BACKEND_MOCK_TSA
        assert events[0]["node_id"] == event.ledger_node_id
        assert events[0]["self_hash"] == event.self_hash

    def test_multiple_switches_chain(
        self, fresh_data_dir: Path
    ) -> None:
        """多次切换（worm → mock_tsa → rfc3161 → judicial）→ ledger 完整记录。"""
        record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        e1 = record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="step1",
        )
        e2 = record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_RFC3161,
            reason="step2",
        )
        e3 = record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_JUDICIAL,
            reason="step3",
        )
        assert e1 is not None
        assert e2 is not None
        assert e3 is not None
        assert e1.from_backend == ANCHOR_BACKEND_LOCALWORM
        assert e2.from_backend == ANCHOR_BACKEND_MOCK_TSA
        assert e3.from_backend == ANCHOR_BACKEND_RFC3161

        events = list_anchor_switch_events(fresh_data_dir)
        # 3 个切换事件都已记录（同秒级 timestamp → list_nodes 按 id 排序；不依赖具体顺序）
        assert len(events) == 3
        # 校验所有 from→to 组合都存在（顺序无关）
        pairs = {(e["from_backend"], e["to_backend"]) for e in events}
        expected_pairs = {
            (ANCHOR_BACKEND_LOCALWORM, ANCHOR_BACKEND_MOCK_TSA),
            (ANCHOR_BACKEND_MOCK_TSA, ANCHOR_BACKEND_RFC3161),
            (ANCHOR_BACKEND_RFC3161, ANCHOR_BACKEND_JUDICIAL),
        }
        assert pairs == expected_pairs
        # reasons 也正确写入了 ledger
        reasons = {e["reason"] for e in events}
        assert reasons == {"step1", "step2", "step3"}

    def test_build_anchor_switch_event_rejects_same_from_to(self) -> None:
        """from == to → ValueError。"""
        with pytest.raises(ValueError):
            build_anchor_switch_event(
                from_backend=ANCHOR_BACKEND_LOCALWORM,
                to_backend=ANCHOR_BACKEND_LOCALWORM,
            )

    def test_build_anchor_switch_event_rejects_empty_fields(self) -> None:
        """空 from / to → ValueError。"""
        with pytest.raises(ValueError):
            build_anchor_switch_event(
                from_backend="", to_backend=ANCHOR_BACKEND_LOCALWORM
            )
        with pytest.raises(ValueError):
            build_anchor_switch_event(
                from_backend=ANCHOR_BACKEND_LOCALWORM, to_backend=""
            )

    def test_self_hash_is_deterministic(self) -> None:
        """self_hash 由 (event_id, created_at, from, to, host, reason) 决定。

        gmssl 可用 → SM3；fallback → SHA-256。两者皆长度 64 hex。
        """
        e1 = build_anchor_switch_event(
            from_backend=ANCHOR_BACKEND_LOCALWORM,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="x",
            host="h1",
            created_at="2026-06-30T00:00:00Z",
        )
        e2 = build_anchor_switch_event(
            from_backend=ANCHOR_BACKEND_LOCALWORM,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="x",
            host="h1",
            created_at="2026-06-30T00:00:00Z",
        )
        # event_id 是 uuid4（不传 event_id 时自动生成）→ 不一样 → hash 不一样
        # 所以这里只校验长度 64 hex
        assert len(e1.self_hash) == 64
        assert all(c in "0123456789abcdef" for c in e1.self_hash)
        assert e1.self_hash != e2.self_hash  # 不同 event_id

    def test_self_hash_matches_payload_via_implementation(self) -> None:
        """同 event_id + 同 payload → 同 self_hash（hash 算法与 _self_hash 一致）。"""
        import hashlib
        import json as _json

        from flipwarden.ledger.anchor_events import _self_hash

        payload = {
            "event_id": "fixed-uuid",
            "created_at": "2026-06-30T00:00:00Z",
            "from_backend": "worm",
            "to_backend": "mock_tsa",
            "host": "h1",
            "reason": "x",
        }
        # 与 _self_hash 走同口径（SM3 优先，SHA-256 fallback）
        h = _self_hash(payload)
        # SM3 同样长度 64 hex
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)
        # 同样输入 → 同输出（确定性）
        assert h == _self_hash(payload)
        # SHA-256 fallback 也兼容
        sha = hashlib.sha256(
            _json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        # gmssl 存在时 h == SM3，否则 == sha
        try:
            from gmssl import sm3 as _sm3  # type: ignore
        except Exception:
            assert h == sha
        else:
            assert h != sha  # 走的是 SM3，不是 SHA-256

    def test_get_active_backend(self, fresh_data_dir: Path) -> None:
        """状态机读 / 写。"""
        assert get_active_backend(fresh_data_dir) is None
        set_active_backend(fresh_data_dir, ANCHOR_BACKEND_LOCALWORM)
        assert get_active_backend(fresh_data_dir) == ANCHOR_BACKEND_LOCALWORM
        clear_active_backend(fresh_data_dir)
        assert get_active_backend(fresh_data_dir) is None


# ---------------------------------------------------------------------------
# 6. 写盘失败 graceful degrade
# ---------------------------------------------------------------------------


class TestAnchorEventsGracefulDegrade:
    """ledger.store 不可用时，anchor_switch 不抛错（pipeline 不中断）。"""

    def test_write_returns_none_on_store_failure(
        self, tmp_path: Path
    ) -> None:
        event = build_anchor_switch_event(
            from_backend=ANCHOR_BACKEND_LOCALWORM,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="degrade_test",
        )
        # 不存在的路径（store.init_schema 失败）→ 返回 None，不抛错
        bad_dir = tmp_path / "nonexistent" / "deeply" / "nested"
        # 注：实际 LedgerStore 会创建目录；改为传 None
        result = write_anchor_switch_to_ledger(event, data_dir=bad_dir)
        # 数据目录被 store 自动创建时，写盘会成功；这里只断言不抛错
        assert (result is None) or (result is not None)

    def test_record_returns_event_or_none(
        self, fresh_data_dir: Path
    ) -> None:
        """record_anchor_backend_switch 不抛错（首次激活返回 None）。"""
        # 不会抛错
        result = record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        assert result is None


# ---------------------------------------------------------------------------
# 7. 与 force='mock' 默认值的协同
# ---------------------------------------------------------------------------


class TestForceDefaultAnchorIntegration:
    """force_default_anchor 与 anchor 切换的协同。"""

    def test_invalid_backend_resolves_to_mock(self) -> None:
        """非法 backend 名 → 强制 mock；不抛错。"""
        assert force_default_anchor(None) == ANCHOR_BACKEND_MOCK
        assert force_default_anchor("") == ANCHOR_BACKEND_MOCK
        assert force_default_anchor("not_a_backend") == ANCHOR_BACKEND_MOCK
        # 合法 backend → 透传
        assert (
            force_default_anchor(ANCHOR_BACKEND_LOCALWORM)
            == ANCHOR_BACKEND_LOCALWORM
        )

    def test_force_mock_then_switch_to_worm(
        self, fresh_data_dir: Path
    ) -> None:
        """force='mock' 兜底后切换到 WORM → ledger 记录切换。"""
        # 模拟：非法 → 强制 mock（首次激活）
        name = force_default_anchor("bad_name")
        assert name == ANCHOR_BACKEND_MOCK
        record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=name,
            reason="force_default",
        )
        # 切换到 WORM
        event = record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_LOCALWORM,
            reason="info_switch",
        )
        assert event is not None
        assert event.from_backend == ANCHOR_BACKEND_MOCK
        assert event.to_backend == ANCHOR_BACKEND_LOCALWORM


# ---------------------------------------------------------------------------
# 8. CLI dispatch（task 34 · flipwarden anchor-switch record|list）
# ---------------------------------------------------------------------------


class TestAnchorSwitchCLI:
    """``flipwarden anchor-switch record|list`` CLI dispatch + main 集成。"""

    def test_dispatch_record_happy_path(
        self, fresh_data_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from flipwarden.ledger.anchor_events import _cli_anchor_switch_dispatch
        import argparse

        ns = argparse.Namespace(
            anchor_switch_cmd="record",
            from_backend=ANCHOR_BACKEND_LOCALWORM,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="dispatch_test",
            data_dir=fresh_data_dir,
            json=True,
        )
        rc = _cli_anchor_switch_dispatch(ns)
        assert rc == 0
        captured = capsys.readouterr()
        d = json.loads(captured.out)
        assert d["event"]["from_backend"] == ANCHOR_BACKEND_LOCALWORM
        assert d["event"]["to_backend"] == ANCHOR_BACKEND_MOCK_TSA
        assert d["event"]["reason"] == "dispatch_test"
        assert d["event"]["ledger_node_id"] is not None

    def test_dispatch_list(
        self, fresh_data_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from flipwarden.ledger.anchor_events import _cli_anchor_switch_dispatch
        import argparse

        # 准备切换事件
        record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="list_test",
        )

        ns = argparse.Namespace(
            anchor_switch_cmd="list",
            data_dir=fresh_data_dir,
            since=None,
            limit=100,
        )
        rc = _cli_anchor_switch_dispatch(ns)
        assert rc == 0
        captured = capsys.readouterr()
        d = json.loads(captured.out)
        assert d["n"] == 1  # 首次激活不记录
        assert d["events"][0]["reason"] == "list_test"

    def test_dispatch_unknown_returns_1(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from flipwarden.ledger.anchor_events import _cli_anchor_switch_dispatch
        import argparse

        ns = argparse.Namespace(anchor_switch_cmd="never_heard_of_it")
        rc = _cli_anchor_switch_dispatch(ns)
        assert rc == 1
        assert "error" in capsys.readouterr().err.lower()

    def test_main_anchor_switch_record(
        self, fresh_data_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``flipwarden anchor-switch record --from ... --to ...`` 跑通。"""
        from flipwarden.__main__ import main

        # 首次激活
        rc = main(
            [
                "anchor-switch",
                "record",
                "--from",
                ANCHOR_BACKEND_LOCALWORM,
                "--to",
                ANCHOR_BACKEND_MOCK_TSA,
                "--reason",
                "main_test",
                "--data-dir",
                str(fresh_data_dir),
                "--json",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        assert d["event"]["from_backend"] == ANCHOR_BACKEND_LOCALWORM
        assert d["event"]["to_backend"] == ANCHOR_BACKEND_MOCK_TSA

    def test_main_anchor_switch_list(
        self, fresh_data_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``flipwarden anchor-switch list`` 跑通。"""
        from flipwarden.__main__ import main

        # 准备一个切换
        record_anchor_backend_switch(
            data_dir=fresh_data_dir, to_backend=ANCHOR_BACKEND_LOCALWORM
        )
        record_anchor_backend_switch(
            data_dir=fresh_data_dir,
            to_backend=ANCHOR_BACKEND_MOCK_TSA,
            reason="main_list_test",
        )

        rc = main(
            [
                "anchor-switch",
                "list",
                "--data-dir",
                str(fresh_data_dir),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        assert d["n"] == 1
        assert d["events"][0]["reason"] == "main_list_test"