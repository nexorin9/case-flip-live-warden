"""4 种锚定后端（核心差异化 · 模块 ⑥）。

设计要点（与 task 11 步骤严格对齐）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **AnchorBackend ABC**：定义 ``anchor(merkle_root, timestamp, *, node_count) -> AnchorReceipt``
  的统一接口；子类只需实现 ``_do_anchor``，框架自动处理重试 + fallback。
- **注册表模式**：`register(name, cls)` / `get(name)` / `list_backends()`；
  CLI 通过 ``--anchor <name>`` 切换后端（task 14 audit export 会消费）。
- **4 种实现**：
    1. **LocalWORM**（"worm"）：本地只写一次目录；零外网依赖，默认主路径。
    2. **MockTSA**（"mock_tsa"）：带可信时间戳的 mock TSA；返回可信 receipt。
    3. **RFC3161TSA**（"rfc3161"）：RFC 3161 协议 mock；HTTP 调用 ``127.0.0.1``。
    4. **JudicialChainMock**（"judicial"）：司法链 HTTP mock；返回「存证编号」。
- **force='mock' 默认值**：`--anchor mock` 是 CLI 默认值，避免依赖外网；任何
  真实后端须由信息科显式切换并填写配置（task 35 规则配置化）。
- **失败重试 + fallback**：单次失败 → 重试 3 次（指数退避）→ fallback 到
  WORM + ``status='fallback'``（不抛错；与 NEWS_SEED「数据不出科」机制一致）。
- **receipt 格式统一**：含 ``merkle_root / timestamp / backend / status /
  signature / node_count / schema_version`` 七个字段；可 JSON 序列化后存入
  ledger/store.py 的 ``anchor_receipt_json``。
- **零外网硬约束**：所有 HTTP 调用默认绑定 ``127.0.0.1``；禁止 ``0.0.0.0``，
  与 task 4 eSCL mock 同款安全姿态。
"""
from __future__ import annotations

import abc
import hashlib
import json
import os
import socket
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

ANCHOR_BACKEND_LOCALWORM = "worm"
ANCHOR_BACKEND_MOCK_TSA = "mock_tsa"
ANCHOR_BACKEND_RFC3161 = "rfc3161"
ANCHOR_BACKEND_JUDICIAL = "judicial"
ANCHOR_BACKEND_MOCK = "mock"  # CLI 默认值；== mock_tsa 别名

ANCHOR_BACKEND_NAMES: Tuple[str, ...] = (
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK_TSA,
    ANCHOR_BACKEND_RFC3161,
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_MOCK,
)

ANCHOR_RECEIPT_SCHEMA_VERSION = "v1"

ANCHOR_STATUS_OK = "ok"
ANCHOR_STATUS_FALLBACK = "fallback"  # 主路径失败 → 自动 fallback 到 WORM
ANCHOR_STATUS_FAILED = "failed"       # 所有重试 + fallback 都失败


# ---------------------------------------------------------------------------
# 数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorReceipt:
    """锚定回执；存入 ledger/store.py 的 anchor_receipt_json 字段。

    字段语义（与 task 11 步骤严格对齐）：
    - ``backend``：产生回执的后端名（如 "worm" / "mock_tsa" / "judicial"）。
    - ``merkle_root``：被锚定的 Merkle 根（64 hex）。
    - ``timestamp``：锚定发生时刻（UTC ISO 8601）。
    - ``signature``：后端签名（WORM = SHA-256 over root+timestamp；TSA =
      模拟的 RFC 3161 token hex；Judicial = 「存证编号」）。
    - ``status``：回执状态（ok / fallback / failed）。
    - ``node_count``：本批次节点数（用于审计复核）。
    - ``schema_version``：回执 schema 版本。
    - ``details``：后端特有的附加字段（dict）；不参与 schema 版本判定。
    """

    backend: str
    merkle_root: str
    timestamp: str
    signature: str
    status: str
    node_count: int
    schema_version: str = ANCHOR_RECEIPT_SCHEMA_VERSION
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# ABC
# ---------------------------------------------------------------------------


class AnchorBackend(abc.ABC):
    """锚定后端 ABC。

    子类必须实现：
    - ``name``：注册表用的后端名（小写 + 下划线）。
    - ``_do_anchor(merkle_root, timestamp, *, node_count) -> AnchorReceipt``：
      真正的锚定实现；失败时抛 ``AnchorError``。
    """

    name: str = ""

    @abc.abstractmethod
    def _do_anchor(
        self,
        merkle_root: str,
        timestamp: str,
        *,
        node_count: int,
    ) -> AnchorReceipt:
        """执行锚定；失败抛 AnchorError。"""

    # ---- 公共 API（无需重写）----

    def anchor(
        self,
        merkle_root: str,
        timestamp: Optional[str] = None,
        *,
        node_count: int = 0,
        max_retries: int = 3,
        fallback: Optional["AnchorBackend"] = None,
    ) -> AnchorReceipt:
        """统一的入口（含重试 + fallback）。

        Args:
            merkle_root: 待锚定的 Merkle 根（64 hex）。
            timestamp: 锚定时间；None 时用当前 UTC ISO 8601。
            node_count: 批次节点数；写入回执 details.node_count。
            max_retries: 重试次数（默认 3）。
            fallback: 失败时的 fallback 后端；None = 不 fallback。
        """
        if not isinstance(merkle_root, str) or len(merkle_root) != 64:
            raise ValueError(f"merkle_root must be 64 hex, got {merkle_root!r}")
        if node_count < 0:
            raise ValueError(f"node_count must be >= 0, got {node_count}")

        ts = timestamp or _iso_now_utc()
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                receipt = self._do_anchor(
                    merkle_root, ts, node_count=node_count
                )
                return receipt
            except AnchorError as exc:
                last_exc = exc
                if attempt < max_retries:
                    _sleep_backoff(attempt)
                    continue
                break

        # 重试耗尽 → fallback
        if fallback is not None:
            try:
                fb_receipt = fallback._do_anchor(
                    merkle_root, ts, node_count=node_count
                )
                return AnchorReceipt(
                    backend=fb_receipt.backend,
                    merkle_root=merkle_root,
                    timestamp=ts,
                    signature=fb_receipt.signature,
                    status=ANCHOR_STATUS_FALLBACK,
                    node_count=node_count,
                    details={
                        "fallback_from": self.name,
                        "fallback_reason": str(last_exc),
                        **fb_receipt.details,
                    },
                )
            except AnchorError as fb_exc:
                last_exc = fb_exc

        # fallback 也失败 → 返回 failed 回执（不抛错；调用方记日志）
        return AnchorReceipt(
            backend=self.name,
            merkle_root=merkle_root,
            timestamp=ts,
            signature="",
            status=ANCHOR_STATUS_FAILED,
            node_count=node_count,
            details={"error": str(last_exc) if last_exc else "unknown"},
        )


class AnchorError(RuntimeError):
    """锚定后端执行失败（用于触发重试 + fallback）。"""


# ---------------------------------------------------------------------------
# 实现 1：LocalWORM（本地只写一次目录）
# ---------------------------------------------------------------------------


class LocalWORM(AnchorBackend):
    """本地只写一次（Write-Once-Read-Many）目录锚定。

    把 Merkle 根 + 时间戳 + 签名（=SHA-256(root+timestamp+self.name)）以
    JSON 形式追加写入 ``worm_dir/<YYYY-MM-DD>/<merkle_root>.json``。

    特性：
    - 零外网（默认主路径）
    - 文件名 = Merkle 根（天然幂等；同根二次写入 → 不增文件）
    - 「只写一次」由文件系统权限控制（仅生成；不提供 update/delete API）
    """

    name = ANCHOR_BACKEND_LOCALWORM

    def __init__(self, worm_dir: Path) -> None:
        self.worm_dir = Path(worm_dir)
        self.worm_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _do_anchor(
        self,
        merkle_root: str,
        timestamp: str,
        *,
        node_count: int,
    ) -> AnchorReceipt:
        with self._lock:
            date_part = timestamp[:10]
            out_dir = self.worm_dir / date_part
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{merkle_root}.json"
            if out_path.exists():
                # 幂等：根已存在 → 直接视为已锚定，不重写
                return AnchorReceipt(
                    backend=self.name,
                    merkle_root=merkle_root,
                    timestamp=timestamp,
                    signature=_worm_signature(merkle_root, timestamp, self.name),
                    status=ANCHOR_STATUS_OK,
                    node_count=node_count,
                    details={"path": str(out_path), "idempotent": True},
                )
            signature = _worm_signature(merkle_root, timestamp, self.name)
            payload = {
                "merkle_root": merkle_root,
                "timestamp": timestamp,
                "backend": self.name,
                "node_count": node_count,
                "signature": signature,
                "schema_version": ANCHOR_RECEIPT_SCHEMA_VERSION,
            }
            tmp_fd, tmp_path = tempfile.mkstemp(
                prefix=out_path.name + ".", suffix=".tmp", dir=str(out_dir)
            )
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as fp:
                    json.dump(payload, fp, ensure_ascii=False, indent=2)
                    fp.flush()
                    try:
                        os.fsync(fp.fileno())
                    except OSError:
                        pass
                os.replace(tmp_path, out_path)
            except Exception as exc:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise AnchorError(f"WORM 写入失败: {exc}") from exc
            return AnchorReceipt(
                backend=self.name,
                merkle_root=merkle_root,
                timestamp=timestamp,
                signature=signature,
                status=ANCHOR_STATUS_OK,
                node_count=node_count,
                details={"path": str(out_path), "idempotent": False},
            )


def _worm_signature(merkle_root: str, timestamp: str, backend: str) -> str:
    """WORM 后端签名（SHA-256 over root + timestamp + backend）。"""
    h = hashlib.sha256()
    h.update(merkle_root.encode("utf-8"))
    h.update(b"|")
    h.update(timestamp.encode("utf-8"))
    h.update(b"|")
    h.update(backend.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 实现 2：MockTSA（带可信时间戳 mock）
# ---------------------------------------------------------------------------


class MockTSA(AnchorBackend):
    """Mock 可信时间戳锚定。

    模拟 RFC 3161 TSA 行为：
    - 签名 = SHA-256(timestamp + merkle_root + self.secret)
    - 输出含 ``policy_oid`` + ``serial_number`` 模拟 TSA token
    - 默认 ``secret="case-flip-live-warden/mock-tsa"``（仓库级 demo）
    """

    name = ANCHOR_BACKEND_MOCK_TSA

    def __init__(self, secret: str = "case-flip-live-warden/mock-tsa") -> None:
        self.secret = secret

    def _do_anchor(
        self,
        merkle_root: str,
        timestamp: str,
        *,
        node_count: int,
    ) -> AnchorReceipt:
        h = hashlib.sha256()
        h.update(timestamp.encode("utf-8"))
        h.update(b"|")
        h.update(merkle_root.encode("utf-8"))
        h.update(b"|")
        h.update(self.secret.encode("utf-8"))
        signature = h.hexdigest()
        return AnchorReceipt(
            backend=self.name,
            merkle_root=merkle_root,
            timestamp=timestamp,
            signature=signature,
            status=ANCHOR_STATUS_OK,
            node_count=node_count,
            details={
                "tsa_kind": "mock",
                "policy_oid": "1.2.3.4.5.6.7.8.mock",
                "serial_number": uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{merkle_root}|{timestamp}|{self.secret}",
                ).hex,
                "hash_algo": "sha256",
            },
        )


# ---------------------------------------------------------------------------
# 实现 3：RFC3161TSA（RFC 3161 协议 mock）
# ---------------------------------------------------------------------------


class RFC3161TSA(AnchorBackend):
    """RFC 3161 TSA 协议 mock（HTTP POST 127.0.0.1）。

    协议：POST ``http://127.0.0.1:<port>/rfc3161/tsa`` with JSON body
    ``{"merkle_root": ..., "timestamp": ...}``；返回 ``{"token": "<hex>"}``。

    绑定地址**必须**是 ``127.0.0.1``（默认；禁止 ``0.0.0.0``）；若配置了
    ``endpoint`` 但 host 不是 loopback → ``ValueError``。
    """

    name = ANCHOR_BACKEND_RFC3161

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:7790/rfc3161/tsa",
        *,
        timeout: float = 2.0,
    ) -> None:
        # 零外网硬约束：loopback only
        host = _host_from_url(endpoint)
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(
                f"RFC3161TSA 仅允许 127.0.0.1 / localhost / ::1；拒绝 endpoint={endpoint!r}"
            )
        self.endpoint = endpoint
        self.timeout = timeout

    def _do_anchor(
        self,
        merkle_root: str,
        timestamp: str,
        *,
        node_count: int,
    ) -> AnchorReceipt:
        try:
            import urllib.request
            import urllib.error

            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(
                    {
                        "merkle_root": merkle_root,
                        "timestamp": timestamp,
                        "node_count": node_count,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
            payload = json.loads(body)
            token = payload.get("token")
            if not isinstance(token, str) or not token:
                raise AnchorError(f"RFC3161 TSA 返回格式非法: {body!r}")
            return AnchorReceipt(
                backend=self.name,
                merkle_root=merkle_root,
                timestamp=timestamp,
                signature=token,
                status=ANCHOR_STATUS_OK,
                node_count=node_count,
                details={"endpoint": self.endpoint, "hash_algo": "sha256"},
            )
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AnchorError(f"RFC3161 TSA 调用失败: {exc}") from exc


def _host_from_url(url: str) -> str:
    """从 http(s)://host:port/path 抽出 host（极简实现；不含完整 urlparse）。"""
    s = url.split("//", 1)[-1]
    return s.split(":", 1)[0].split("/", 1)[0]


# ---------------------------------------------------------------------------
# 实现 4：JudicialChainMock（司法链 HTTP mock）
# ---------------------------------------------------------------------------


class JudicialChainMock(AnchorBackend):
    """司法链存证 mock（HTTP POST 127.0.0.1）。

    协议：POST ``http://127.0.0.1:<port>/judicial/store`` with JSON body
    ``{"merkle_root": ..., "timestamp": ...}``；返回 ``{"deposit_id": ...}``。

    「存证编号」= ``JD-<merkle_root 前 12 位>-<timestamp 前 10 位>-<uuid4 前 4 位>``，
    与 NEWS_SEED「司法链对接」机制对应。
    """

    name = ANCHOR_BACKEND_JUDICIAL

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:7791/judicial/store",
        *,
        timeout: float = 2.0,
    ) -> None:
        host = _host_from_url(endpoint)
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(
                f"JudicialChainMock 仅允许 127.0.0.1 / localhost / ::1；拒绝 endpoint={endpoint!r}"
            )
        self.endpoint = endpoint
        self.timeout = timeout

    def _do_anchor(
        self,
        merkle_root: str,
        timestamp: str,
        *,
        node_count: int,
    ) -> AnchorReceipt:
        try:
            import urllib.request
            import urllib.error

            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(
                    {
                        "merkle_root": merkle_root,
                        "timestamp": timestamp,
                        "node_count": node_count,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
            payload = json.loads(body)
            deposit_id = payload.get("deposit_id")
            if not isinstance(deposit_id, str) or not deposit_id:
                raise AnchorError(f"judicial chain 返回格式非法: {body!r}")
            return AnchorReceipt(
                backend=self.name,
                merkle_root=merkle_root,
                timestamp=timestamp,
                signature=deposit_id,
                status=ANCHOR_STATUS_OK,
                node_count=node_count,
                details={"endpoint": self.endpoint, "kind": "judicial"},
            )
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AnchorError(f"judicial chain 调用失败: {exc}") from exc


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------


_REGISTRY: Dict[str, type] = {}
_REGISTRY_LOCK = threading.RLock()


def register(name: str, cls: type) -> None:
    """把后端类注册到全局表（重复注册同名 → 覆盖）。"""
    if not isinstance(name, str) or not name:
        raise ValueError("register: name must be a non-empty str")
    if not (isinstance(cls, type) and issubclass(cls, AnchorBackend)):
        raise TypeError(f"register: cls must subclass AnchorBackend, got {cls!r}")
    with _REGISTRY_LOCK:
        _REGISTRY[name] = cls


def get(name: str) -> type:
    """按名取后端类（未注册 → KeyError）。"""
    with _REGISTRY_LOCK:
        if name not in _REGISTRY:
            raise KeyError(f"anchor backend {name!r} 未注册")
        return _REGISTRY[name]


def list_backends() -> List[str]:
    """列出已注册后端名（按注册顺序）。"""
    with _REGISTRY_LOCK:
        return list(_REGISTRY.keys())


# ---- 默认注册（仓库启动即用）----

register(ANCHOR_BACKEND_LOCALWORM, LocalWORM)
register(ANCHOR_BACKEND_MOCK_TSA, MockTSA)
register(ANCHOR_BACKEND_RFC3161, RFC3161TSA)
register(ANCHOR_BACKEND_JUDICIAL, JudicialChainMock)
# "mock" 别名：默认 CLI 值
register(ANCHOR_BACKEND_MOCK, MockTSA)


def build(name: str, **kwargs: Any) -> AnchorBackend:
    """工厂函数：按名 + 构造参数实例化后端。"""
    cls = get(name)
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# 简易 mock HTTP server（供 RFC3161TSA / JudicialChainMock 单测）
# ---------------------------------------------------------------------------


class MockRFC3161Server:
    """loopback RFC 3161 TSA mock server（单测 + demo 用）。"""

    def __init__(self, port: int = 0) -> None:
        self.port = port
        self.tokens: List[str] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "MockRFC3161Server":
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: D401
                pass  # silence stderr

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/rfc3161/tsa":
                    self.send_error(404, "not found")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(body)
                root = payload["merkle_root"]
                ts = payload["timestamp"]
                # mock token = SHA-256(root + ts + "rfc3161")
                token = hashlib.sha256(
                    f"{root}|{ts}|rfc3161".encode("utf-8")
                ).hexdigest()
                outer.tokens.append(token)
                resp = json.dumps({"token": token}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class MockJudicialServer:
    """loopback 司法链存证 mock server（单测 + demo 用）。"""

    def __init__(self, port: int = 0) -> None:
        self.port = port
        self.deposits: List[str] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "MockJudicialServer":
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: D401
                pass

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/judicial/store":
                    self.send_error(404, "not found")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(body)
                root = payload["merkle_root"]
                ts = payload["timestamp"]
                deposit_id = (
                    f"JD-{root[:12]}-{ts[:10].replace('-', '')}-{uuid.uuid4().hex[:4].upper()}"
                )
                outer.deposits.append(deposit_id)
                resp = json.dumps({"deposit_id": deposit_id}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _iso_now_utc() -> str:
    import datetime as _dt

    return (
        _dt.datetime.now(_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sleep_backoff(attempt: int, base: float = 0.05, cap: float = 0.5) -> None:
    """指数退避（attempt=1 → base; 后续翻倍；封顶 cap）。"""
    delay = min(base * (2 ** (attempt - 1)), cap)
    time.sleep(delay)


__all__ = [
    # 常量
    "ANCHOR_BACKEND_LOCALWORM",
    "ANCHOR_BACKEND_MOCK_TSA",
    "ANCHOR_BACKEND_RFC3161",
    "ANCHOR_BACKEND_JUDICIAL",
    "ANCHOR_BACKEND_MOCK",
    "ANCHOR_BACKEND_NAMES",
    "ANCHOR_RECEIPT_SCHEMA_VERSION",
    "ANCHOR_STATUS_OK",
    "ANCHOR_STATUS_FALLBACK",
    "ANCHOR_STATUS_FAILED",
    # 数据契约
    "AnchorReceipt",
    "AnchorError",
    # ABC
    "AnchorBackend",
    # 实现
    "LocalWORM",
    "MockTSA",
    "RFC3161TSA",
    "JudicialChainMock",
    # 注册表
    "register",
    "get",
    "list_backends",
    "build",
    # mock HTTP servers
    "MockRFC3161Server",
    "MockJudicialServer",
]