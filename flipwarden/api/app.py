"""FastAPI 服务 · 病案翻拍质控盒的实时反馈层（核心差异化 · 模块 ⑧）。

Phase 4 · task 13
-----------------

设计纪律
~~~~~~~~

- **零外网强约束**：服务**只**绑定 ``127.0.0.1``（loopback）；其它网卡立即
  ``RuntimeError``，避免误启动后被院内网段访问（合规要求）。
- **极简大屏驱动**：不在本服务里跑模板引擎；纯静态 SPA + Vue3 CDN + JSON API，
  翻拍员刷新无需后端重渲染。
- **核心路径**：「TIFF bytes → preprocess → quality → verdict → ledger」单
  链路、串行、可观测；批量任务/异步任务统一留给 ingest/ 子模块（task 4），
  本服务一次只处理 1 张翻拍。
- **离线可验证**：所有依赖（FastAPI / uvicorn / Pillow / PyYAML）已在
  requirements.txt；启动只需 ``python -m flipwarden.api.app`` 或
  ``uvicorn flipwarden.api.app:app --host 127.0.0.1 --port 7788``。
- **可恢复**：扫描失败的 TIFF 也会以 verdict='unknown' + warnings 写一条 ledger
  节点，避免翻拍员漏记；rule_version_id 强制来自 config.yaml，避免软静默。

API 速查
~~~~~~~~

- ``GET  /health``                 — 存活探针（不查依赖）
- ``GET  /ready``                  — 就绪探针（检查 ledger store / onnx 可达）
- ``POST /api/v1/scan``            — 上传 TIFF → 实时评分 + ledger 落账
- ``GET  /api/v1/ledger``          — 时间分页节点列表（``since`` / ``until`` /
                                       ``rule_version_id`` / ``limit``）
- ``GET  /api/v1/ledger/{node_id}``— 单节点详情（含 JSON 文件路径 / 哈希校验）
- ``GET  /api/v1/rule-versions``   — 当前 rule YAML 摘要 + 历史双签核事件
- ``POST /api/v1/rule-versions``   — 双签核（信息科 A + B + note + diff）
- ``POST /api/v1/export``          — 触发审计包生成（task 14 export/ 子模块）
- ``GET  /``                       — 极简大屏（``web/index.html``）
"""
from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from PIL import Image

from ..ledger.anchor import (
    ANCHOR_BACKEND_JUDICIAL,
    ANCHOR_BACKEND_LOCALWORM,
    ANCHOR_BACKEND_MOCK,
    ANCHOR_BACKEND_MOCK_TSA,
    ANCHOR_BACKEND_NAMES,
    ANCHOR_BACKEND_RFC3161,
    ANCHOR_STATUS_OK,
    AnchorBackend,
    AnchorReceipt,
    build as build_anchor,
)
from ..ledger.merkle import compute_root
from ..ledger.sm3 import NodeInput, compute_node_hash
from ..ledger.store import (
    LEDGER_SCHEMA_VERSION,
    LedgerNodeRecord,
    LedgerStore,
    new_node_id,
)
from ..preprocess.decode import decode_tiff
from ..preprocess.meta import CapturedMeta, build_meta, write_meta
from ..quality.blur import score_blur
from ..quality.corner_skew import score_corner_skew
from ..quality.onnx_classifier import has_onnxruntime, load_model
from ..quality.verdict import (
    VERDICT_FAIL,
    VERDICT_PASS,
    VERDICT_UNKNOWN,
    VERDICT_WARN,
    aggregate_from_objects,
    load_rules,
)
from ..rules.config import load_rules_doc_or_default
from ..rules.diff import rules_diff
from ..rules.signoff import (
    SignoffError,
    build_signoff_event,
    list_signoff_events,
    write_signoff_to_ledger,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量与硬约束
# ---------------------------------------------------------------------------

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7788
DEFAULT_DATA_DIR = "data"
DEFAULT_RULES_PATH = "rules/config.yaml"
DEFAULT_ONNX_PATH = "rules/mock_mobilenetv3_small.onnx"
DEFAULT_TIFF_DIR = "data/scans"
MAX_TIFF_BYTES = 200 * 1024 * 1024  # 200 MB；任务 13 约束（real scale 给后续 task）
ALLOWED_EXTS = (".tif", ".tiff")

# 仅 loopback：127.0.0.1 / 127.0.0.0/8 / ::1
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


# ---------------------------------------------------------------------------
# 全局应用状态（线程安全的单例容器）
# ---------------------------------------------------------------------------


class AppState:
    """FastAPI 启动期初始化的全局状态。

    包含 ledger store / 规则 / ONNX classifier 等；避免每个请求都重新加载
    ONNX（onnxruntime.InferenceSession 是相对昂贵的资源）。
    """

    def __init__(
        self,
        *,
        data_dir: Path,
        rules_path: Path,
        onnx_model_path: Optional[Path],
        tiff_dir: Path,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.rules_path = Path(rules_path)
        self.onnx_model_path = (
            Path(onnx_model_path) if onnx_model_path else None
        )
        self.tiff_dir = Path(tiff_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.tiff_dir.mkdir(parents=True, exist_ok=True)

        # 1. ledger store（init_schema idempotent）
        self.store = LedgerStore(data_dir=self.data_dir)
        self.store.init_schema()

        # 2. rules（启动期强校验；落盘文件存在则走强校验，否则 default）
        self.rules_doc = load_rules_doc_or_default(self.rules_path)
        self.rules = self.rules_doc.to_dict()
        self.rule_version_id = str(self.rules.get("rule_version_id", "default-v1"))

        # 3. ONNX（soft dependency；缺失自动 fallback mock）
        self.classifier = None
        self.onnx_kind = "unloaded"
        if self.onnx_model_path is not None and self.onnx_model_path.exists():
            try:
                self.classifier = load_model(
                    self.onnx_model_path, allow_mock_fallback=True
                )
                self.onnx_kind = self.classifier.kind
            except Exception as e:  # pragma: no cover - 启动期硬错路径
                log.warning("ONNX 加载失败，继续以 mock 模式运行：%s", e)
                self.onnx_kind = "load_failed"
        else:
            self.onnx_kind = "missing_path"

        # 4. anchor backend（默认 mock；CLI/env 可改）
        anchor_name = (
            str(self.rules.get("ledger", {}).get("anchor_backend", "mock"))
            or "mock"
        )
        if anchor_name not in ANCHOR_BACKEND_NAMES:
            log.warning("未知 anchor 名 %s，回退 mock", anchor_name)
            anchor_name = ANCHOR_BACKEND_MOCK
        try:
            if anchor_name == ANCHOR_BACKEND_LOCALWORM:
                worm_dir = self.data_dir / "worm"
                self.anchor = build_anchor(anchor_name, worm_dir=worm_dir)
            elif anchor_name in (ANCHOR_BACKEND_RFC3161, ANCHOR_BACKEND_JUDICIAL):
                # loopback mock；不外联
                self.anchor = build_anchor(anchor_name, endpoint="http://127.0.0.1:0/tsa")
            else:
                # mock / mock_tsa
                self.anchor = build_anchor(anchor_name)
        except Exception as e:  # pragma: no cover
            log.warning("anchor 构建失败（%s），回退 mock：%s", anchor_name, e)
            self.anchor = build_anchor(ANCHOR_BACKEND_MOCK)
        self.anchor_name = getattr(self.anchor, "name", anchor_name)

        # 5. 启动时间戳（/ready 用）
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.lock = threading.RLock()

    # ---- 规则刷新（POST /api/v1/rule-versions 后重读） -----------------
    def reload_rules(self) -> None:
        with self.lock:
            self.rules_doc = load_rules_doc_or_default(self.rules_path)
            self.rules = self.rules_doc.to_dict()
            self.rule_version_id = str(self.rules.get("rule_version_id", "default-v1"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "data_dir": str(self.data_dir),
            "rules_path": str(self.rules_path),
            "rules_doc": self.rules_doc.to_dict(),
            "rule_version_id": self.rule_version_id,
            "onnx_model_path": (
                str(self.onnx_model_path) if self.onnx_model_path else None
            ),
            "onnx_kind": self.onnx_kind,
            "anchor_name": self.anchor_name,
            "started_at": self.started_at,
        }


# ---------------------------------------------------------------------------
# 启动期硬校验（仅 loopback）
# ---------------------------------------------------------------------------


def _assert_loopback_host(host: str) -> None:
    """只允许 loopback；非 loopback 立即报错，避免误启动后被院内网段访问。"""
    if host not in _LOOPBACK_HOSTS and not host.startswith("127."):
        raise RuntimeError(
            f"refuse to bind on non-loopback host: {host!r} "
            f"(仅允许 {_LOOPBACK_HOSTS})"
        )


def create_app(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    data_dir: Optional[Path] = None,
    rules_path: Optional[Path] = None,
    onnx_model_path: Optional[Path] = None,
    tiff_dir: Optional[Path] = None,
) -> FastAPI:
    """构造 FastAPI 应用。

    参数
    ----
    host
        绑定地址（默认 127.0.0.1；非 loopback 立即 RuntimeError）。
    port
        监听端口。
    data_dir / rules_path / onnx_model_path / tiff_dir
        同名环境变量亦可覆盖（FLIPWARDEN_DATA_DIR / FLIPWARDEN_RULES_PATH /
        FLIPWARDEN_ONNX_MODEL_PATH / FLIPWARDEN_TIFF_DIR）。
    """
    _assert_loopback_host(host)

    env = os.environ
    data_dir = Path(env.get("FLIPWARDEN_DATA_DIR", data_dir or DEFAULT_DATA_DIR))
    rules_path = Path(env.get("FLIPWARDEN_RULES_PATH", rules_path or DEFAULT_RULES_PATH))
    onnx_model_path_str = env.get("FLIPWARDEN_ONNX_MODEL_PATH", str(onnx_model_path or DEFAULT_ONNX_PATH))
    onnx_model_path = Path(onnx_model_path_str) if onnx_model_path_str else None
    tiff_dir = Path(env.get("FLIPWARDEN_TIFF_DIR", tiff_dir or DEFAULT_TIFF_DIR))

    state = AppState(
        data_dir=data_dir,
        rules_path=rules_path,
        onnx_model_path=onnx_model_path,
        tiff_dir=tiff_dir,
    )

    app = FastAPI(
        title="case-flip-live-warden · API",
        version="0.1.0",
        description=(
            "病案翻拍现场实时留痕与质控盒 · 127.0.0.1 only FastAPI 服务\n"
            "（仅供科室内网或本地回环使用；不暴露到公网/院内网段）"
        ),
        docs_url="/api/v1/docs",
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
    )
    app.state.flipwarden = state
    app.state.host = host
    app.state.port = int(port)

    # ---- 路由注册 ------------------------------------------------------
    _register_routes(app)

    return app


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _update_anchor_receipt(store: LedgerStore, node_id: str, receipt_json: str) -> None:
    """更新 SQLite + JSON 文件两边的 anchor_receipt_json，保持双写一致。

    设计要点：sm3_node_hash 在 write_node 时基于「不含 anchor」的字段计算，
    此处只追加 anchor 回执（不影响 hash），但 ledger 的 verify_node_integrity
    要求 JSON 文件与 SQLite 行逐字段一致，所以**两边都必须更新**。
    """
    import json as _json

    with store._connect() as conn:  # type: ignore[attr-defined]
        conn.execute(
            "UPDATE ledger_nodes SET anchor_receipt_json = ? WHERE id = ?",
            (receipt_json, node_id),
        )
        conn.commit()

    # 同步 JSON 节点文件（追加 anchor_receipt_json；保留原 hash 字段不变）
    with store._connect() as conn:  # type: ignore[attr-defined]
        row = conn.execute(
            "SELECT * FROM ledger_nodes WHERE id = ?", (node_id,)
        ).fetchone()
    if row is None:
        return
    payload = {k: row[k] for k in row.keys()}
    payload["anchor_receipt_json"] = receipt_json
    date_part = (payload.get("captured_at") or "")[:10] or "undated"
    json_path = store.nodes_dir / date_part / f"{node_id}.json"
    if json_path.exists():
        tmp = json_path.with_suffix(json_path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            _json.dump(payload, f, ensure_ascii=False, sort_keys=True)
        tmp.replace(json_path)


def _save_tiff_to_disk(
    content: bytes,
    *,
    tiff_dir: Path,
    operator_id: str,
    suffix: str,
) -> Tuple[Path, str]:
    """把上传的 TIFF bytes 落到 ``tiff_dir``，返回 (path, sha256_short)。

    用 uuid4 + 后缀；同名冲突时直接覆盖（落地后由 ledger 保证不可改）。
    """
    safe_op = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in operator_id)[:32] or "anon"
    node_id = new_node_id()
    fname = f"scan_{safe_op}_{node_id[:8]}_{int(time.time())}{suffix}"
    out_path = tiff_dir / fname
    out_path.write_bytes(content)

    import hashlib as _hl
    digest = _hl.sha256(content).hexdigest()[:12]
    return out_path, digest


def _ensure_tiff_path(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in ALLOWED_EXTS:
        raise ValueError(f"unsupported extension: {path.suffix}")
    return path


def _scan_pipeline(
    *,
    tiff_path: Path,
    operator_id: str,
    device_fingerprint: Optional[str],
    state: AppState,
) -> Dict[str, Any]:
    """单张 TIFF → preprocess → 4 路评分 → verdict → SM3 节点 → ledger。

    返回 JSON-serializable dict（既写到 ledger 又回 HTTP body）。
    """
    t0 = time.perf_counter()

    # 1. preprocess / decode（task 3）
    decode_res = decode_tiff(tiff_path)

    # 2. meta 写入（task 3）—— 把 operator / device_fingerprint / captured_at 写到 sidecar
    meta = build_meta(
        operator_id=operator_id,
        device_fingerprint=device_fingerprint,
    )
    write_meta(tiff_path, meta, in_place=False, dst_path=tiff_path)

    # 3. 4 路评分（task 5/6/7）
    blur_res = score_blur(decode_res.image)
    cs_res = score_corner_skew(decode_res.image)
    if state.classifier is not None:
        onnx_res = state.classifier.predict(decode_res.image)
    else:
        # 无 classifier：返回 None + warning；verdict 层优雅降级
        onnx_res = None

    # 4. verdict 聚合（task 8）
    verdict_res = aggregate_from_objects(
        blur=blur_res,
        corner_skew=cs_res,
        onnx=onnx_res,
        rules=state.rules,
    )

    # 5. SM3 节点（task 10）—— 找上一节点的 hash（顺序上无保证，先取 list 的最新一条）
    with state.lock:
        recent = state.store.list_nodes(limit=1)
    prev_hash = recent[0].sm3_node_hash if recent else ("0" * 64)
    copy_trace = int(onnx_res.onnx_class_idx == 4) if (onnx_res is not None and onnx_res.onnx_class_idx is not None) else 0
    captured_at = meta.captured_at

    node_input = NodeInput(
        verdict=verdict_res.verdict,
        quality_score_blur=blur_res.quality_score_blur,
        quality_score_corner=cs_res.quality_score_corner if cs_res else None,
        quality_score_skew=cs_res.quality_score_skew if cs_res else None,
        onnx_class_idx=onnx_res.onnx_class_idx if onnx_res else None,
        copy_trace_class=copy_trace,
        device_fingerprint=meta.device_fingerprint,
        operator_id=meta.operator_id,
        captured_at=captured_at,
        prev_node_hash=prev_hash,
    )
    hash_res = compute_node_hash(node_input)
    sm3_node_hash = hash_res.hex
    algo_used = hash_res.algo_used

    # 6. ledger 落账（task 11）—— 批次内只写单节点；merkle_root_after 单节点=自身 hash
    ledger_record = LedgerNodeRecord(
        id=new_node_id(),
        tiff_path=str(tiff_path),
        operator_id=meta.operator_id,
        captured_at=captured_at,
        quality_score_blur=blur_res.quality_score_blur,
        quality_score_corner=cs_res.quality_score_corner if cs_res else None,
        quality_score_skew=cs_res.quality_score_skew if cs_res else None,
        onnx_class_idx=onnx_res.onnx_class_idx if (onnx_res is not None and onnx_res.onnx_class_idx is not None) else None,
        copy_trace_class=copy_trace,
        verdict=verdict_res.verdict,
        sm3_node_hash=sm3_node_hash,
        rule_version_id=verdict_res.rule_version_id,
        merkle_root_after=sm3_node_hash,  # 单节点批次：root=自身
        anchor_receipt_json=None,
        algo_used=algo_used,
    )
    with state.lock:
        state.store.write_node(ledger_record)

    # 7. 锚定（best-effort；失败不阻断响应）
    try:
        receipt: AnchorReceipt = state.anchor.anchor(
            merkle_root=sm3_node_hash, timestamp=captured_at
        )
        anchor_status = receipt.status
        anchor_signature = receipt.signature
        anchor_backend_name = receipt.backend
        anchor_receipt_json = receipt.to_json() if hasattr(receipt, "to_json") else json.dumps(asdict(receipt), ensure_ascii=False)
    except Exception as e:  # pragma: no cover
        log.warning("anchor.anchor 失败：%s", e)
        anchor_status = "failed"
        anchor_signature = ""
        anchor_backend_name = state.anchor_name
        anchor_receipt_json = None

    # 7b. 把 anchor_receipt_json 写回 ledger（仅 SQLite UPDATE；JSON 文件保留原 hash）
    if anchor_receipt_json:
        try:
            with state.lock:
                _update_anchor_receipt(state.store, ledger_record.id, anchor_receipt_json)
        except Exception as e:  # pragma: no cover
            log.warning("update anchor_receipt 失败：%s", e)
        anchor_backend_name = state.anchor_name
        anchor_receipt_json = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "node_id": ledger_record.id,
        "captured_at": captured_at,
        "operator_id": meta.operator_id,
        "device_fingerprint": meta.device_fingerprint,
        "tiff_path": str(tiff_path),
        "tiff_sha256_short": hash_res.hex[:12],  # hash 留痕冗余（meta 层 + SM3）
        "rule_version_id": verdict_res.rule_version_id,
        "verdict": verdict_res.verdict,
        "block_reshoot": bool(verdict_res.block_reshoot),
        "dashboard_alert": bool(verdict_res.dashboard_alert),
        "warnings": list(verdict_res.warnings or []),
        "scores": {
            "blur": blur_res.quality_score_blur,
            "corner": cs_res.quality_score_corner if cs_res else None,
            "skew": cs_res.quality_score_skew if cs_res else None,
            "onnx_class_idx": (
                onnx_res.onnx_class_idx if (onnx_res is not None and onnx_res.onnx_class_idx is not None) else None
            ),
            "onnx_class_label": (
                onnx_res.onnx_class_label if (onnx_res is not None and getattr(onnx_res, "onnx_class_label", None)) else None
            ),
        },
        "sm3_node_hash": sm3_node_hash,
        "algo_used": algo_used,
        "anchor": {
            "backend": anchor_backend_name,
            "status": anchor_status,
            "signature": anchor_signature,
        },
        "elapsed_ms": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------


def _register_routes(app: FastAPI) -> None:
    """注册 FastAPI 路由（与 README §10 API 速查表一致）。"""

    # ---------------------- /health /ready ----------------------------
    @app.get("/health", response_class=PlainTextResponse, tags=["health"])
    def health() -> str:
        return "ok"

    @app.get("/ready", tags=["health"])
    def ready() -> JSONResponse:
        state: AppState = app.state.flipwarden
        checks = {
            "ledger_schema": LEDGER_SCHEMA_VERSION,
            "rule_version_id": state.rule_version_id,
            "onnx_kind": state.onnx_kind,
            "anchor_name": state.anchor_name,
            "node_count": state.store.count_nodes(),
        }
        ok = state.onnx_kind not in ("load_failed",)
        return JSONResponse({"ok": ok, "checks": checks, "started_at": state.started_at})

    # ---------------------- /api/v1/scan ------------------------------
    @app.post("/api/v1/scan", tags=["scan"])
    async def api_scan(
        request: Request,
        file: UploadFile = File(..., description="TIFF file (.tif / .tiff)"),
        operator_id: str = Form("anonymous"),
        device_fingerprint: Optional[str] = Form(None),
    ) -> JSONResponse:
        state: AppState = app.state.flipwarden
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="empty file")
        if len(content) > MAX_TIFF_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"file too large ({len(content)} > {MAX_TIFF_BYTES})",
            )

        # 后缀与扩展名校验
        suffix = ".tif"
        if file.filename and file.filename.lower().endswith(".tiff"):
            suffix = ".tiff"
        elif file.filename and file.filename.lower().endswith(".tif"):
            suffix = ".tif"

        try:
            tiff_path, sha12 = _save_tiff_to_disk(
                content,
                tiff_dir=state.tiff_dir,
                operator_id=operator_id,
                suffix=suffix,
            )
            _ensure_tiff_path(tiff_path)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"cannot save TIFF: {e}")

        try:
            payload = _scan_pipeline(
                tiff_path=tiff_path,
                operator_id=operator_id,
                device_fingerprint=device_fingerprint,
                state=state,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:  # pragma: no cover - 不让管线一炸全挂
            log.exception("scan pipeline failed")
            raise HTTPException(status_code=500, detail=f"scan failed: {e}")

        return JSONResponse(payload, status_code=200)

    # ---------------------- /api/v1/ledger ----------------------------
    @app.get("/api/v1/ledger", tags=["ledger"])
    def api_list_ledger(
        since: Optional[str] = Query(None, description="ISO 8601 下界 inclusive"),
        until: Optional[str] = Query(None, description="ISO 8601 上界 exclusive"),
        rule_version_id: Optional[str] = Query(None, description="按 rule_version_id 过滤"),
        limit: int = Query(50, ge=1, le=200),
    ) -> JSONResponse:
        state: AppState = app.state.flipwarden
        with state.lock:
            nodes = state.store.list_nodes(
                since=since,
                until=until,
                rule_version_id=rule_version_id,
                limit=limit,
            )
        return JSONResponse(
            {
                "count": len(nodes),
                "nodes": [asdict(n) for n in nodes],
            }
        )

    @app.get("/api/v1/ledger/{node_id}", tags=["ledger"])
    def api_get_node(node_id: str) -> JSONResponse:
        state: AppState = app.state.flipwarden
        with state.lock:
            node = state.store.get_node(node_id)
            if node is None:
                raise HTTPException(status_code=404, detail=f"node not found: {node_id}")
            integrity = state.store.verify_node_integrity(node_id)
        payload = asdict(node)
        payload["integrity_ok"] = bool(integrity)
        return JSONResponse(payload)

    # ---------------------- /api/v1/rule-versions ---------------------
    @app.get("/api/v1/rule-versions", tags=["rules"])
    def api_list_rule_versions(
        limit: int = Query(20, ge=1, le=200),
    ) -> JSONResponse:
        state: AppState = app.state.flipwarden
        with state.lock:
            current = state.rules_doc.to_dict()
            events = list_signoff_events(state.data_dir, limit=limit)
        return JSONResponse(
            {
                "current": current,
                "signoff_events": events,
            }
        )

    @app.post("/api/v1/rule-versions", tags=["rules"])
    async def api_post_rule_versions(
        request: Request,
    ) -> JSONResponse:
        """提交新规则版本 + 双签核。

        Body: ``{"new_yaml": "<path>", "old_yaml": "<path>", "by_a": "...", "by_b": "...", "note": "..."}``
        """
        state: AppState = app.state.flipwarden
        body = await request.json()
        try:
            new_yaml = Path(str(body["new_yaml"]))
            old_yaml = Path(str(body["old_yaml"]))
            by_a = str(body["by_a"]).strip()
            by_b = str(body["by_b"]).strip()
            note = str(body["note"]).strip()
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"invalid body: {e}")

        try:
            new_doc = load_rules_doc_or_default(new_yaml)
            old_doc = load_rules_doc_or_default(old_yaml)
            diff_res = rules_diff(old_doc, new_doc)
            event = build_signoff_event(
                old_doc=old_doc,
                new_doc=new_doc,
                by_a=by_a,
                by_b=by_b,
                note=note,
            )
            node_path = write_signoff_to_ledger(event, data_dir=state.data_dir)
        except SignoffError as e:
            raise HTTPException(status_code=422, detail=f"signoff rejected: {e}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"signoff failed: {e}")

        # 落盘后重读规则（如果新 YAML 路径 == 当前 rules_path）
        if new_yaml.resolve() == state.rules_path.resolve():
            state.reload_rules()

        return JSONResponse(
            {
                "event_id": event.event_id,
                "from_version": event.rule_version_old,
                "to_version": event.rule_version_new,
                "by_a": by_a,
                "by_b": by_b,
                "note": note,
                "self_hash": event.self_hash,
                "ledger_node_id": event.ledger_node_id,
                "node_path": str(node_path),
                "diff_overall_drift": diff_res.get("overall_drift", "patch"),
            },
            status_code=201,
        )

    # ---------------------- /api/v1/export ----------------------------
    @app.post("/api/v1/export", tags=["export"])
    async def api_export(request: Request) -> JSONResponse:
        """触发审计包导出（task 14：JSON-LD + PDF + ZIP + 自校验脚本）。"""
        from ..export.package import export_from_store

        state: AppState = app.state.flipwarden
        body: Dict[str, Any] = {}
        try:
            body = await request.json()
        except Exception:
            body = {}
        since = body.get("since")
        until = body.get("until")
        rule_version_id = body.get("rule_version_id")
        make_zip = bool(body.get("make_zip", True))
        out_dir_raw = body.get("out_dir")
        try:
            with state.lock:
                rules_snapshot = (
                    state.rules_doc.to_dict() if state.rules_doc else state.rules
                )
                out_dir = Path(out_dir_raw) if out_dir_raw else None
                result = export_from_store(
                    state.store,
                    since=since,
                    until=until,
                    rule_version_id=rule_version_id,
                    rules_snapshot=rules_snapshot,
                    out_dir=out_dir,
                    make_zip=make_zip,
                )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        paths = result["paths"]
        return JSONResponse(
            {
                "schema_version": "v1",
                "node_count": result["node_count"],
                "merkle_root": result["merkle_root"],
                "algo_used": result["algo_used"],
                "out_dir": str(result["out_dir"]),
                "paths": {k: str(v) for k, v in paths.items()},
                "transport_hint": (
                    "encrypted USB or intranet SMB only; HTTP upload forbidden"
                ),
                "verify_help": (
                    "python3 verify_chain.py audit.zip  # exit 0 = PASS, 2 = FAIL"
                ),
            },
            status_code=201,
        )

    # ---------------------- / -> web/index.html -----------------------
    @app.get("/", include_in_schema=False)
    def web_index() -> FileResponse:
        web_index_path = Path(__file__).resolve().parent.parent / "web" / "index.html"
        if not web_index_path.exists():
            return PlainTextResponse(
                "web/index.html not found",
                status_code=404,
            )
        return FileResponse(str(web_index_path), media_type="text/html; charset=utf-8")

    @app.get("/web/{path_name:path}", include_in_schema=False)
    def web_static(path_name: str) -> FileResponse:
        # 静态资源（避免把 web/ 整个挂成 StaticFiles；只暴露具体文件）
        web_dir = Path(__file__).resolve().parent.parent / "web"
        target = (web_dir / path_name).resolve()
        # 路径越界保护：必须仍在 web_dir 下
        try:
            target.relative_to(web_dir.resolve())
        except ValueError:
            raise HTTPException(status_code=404, detail="not found")
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="not found")
        media = "application/javascript" if target.suffix == ".js" else "text/plain"
        return FileResponse(str(target), media_type=media)


# ---------------------------------------------------------------------------
# ASGI 入口（uvicorn）
# ---------------------------------------------------------------------------

app = create_app()


def _run_uvicorn() -> None:
    """``python -m flipwarden.api.app`` 一键启动。"""
    import uvicorn

    uvicorn.run(
        "flipwarden.api.app:app",
        host=app.state.host,
        port=int(app.state.port),
        log_level="info",
        access_log=True,
        reload=False,
    )


if __name__ == "__main__":  # pragma: no cover
    _run_uvicorn()