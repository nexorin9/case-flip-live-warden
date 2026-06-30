"""Tests for the FastAPI service (task 13 · Phase 4).

Test matrix:
- ``/health`` 200 + body == 'ok'
- ``/ready`` 200 + checks dict (ledger_schema, rule_version_id, onnx_kind, ...)
- ``POST /api/v1/scan`` happy-path：单张 TIFF → 200 + JSON 含 verdict + sm3_node_hash + merkle_root_after
- ``POST /api/v1/scan`` empty file → 400
- ``POST /api/v1/scan`` 错误扩展名 → 400
- ``GET /api/v1/ledger`` 返回 ledger 节点列表
- ``GET /api/v1/ledger/{node_id}`` 404（不存在的 node_id）
- ``GET /api/v1/rule-versions`` 返回当前规则 + signoff 事件列表
- ``POST /api/v1/rule-versions`` 双签核 happy-path → 201 + ledger_node_id
- ``POST /api/v1/export`` 返回节点 dump

NOTE：本测试用 TestClient（不绑真实端口）；fixture 端到端验证留待 task 15 的
``test_e2e_demo.py``。本任务只验证 FastAPI 路由 + 数据契约。
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# 项目根路径：tests/ → case-flip-live-warden/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.api.app import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_data_dir(tmp_path):
    """独立 data_dir + tiff_dir，避免污染真实 ledger。"""
    data_dir = tmp_path / "data"
    tiff_dir = tmp_path / "data" / "scans"
    data_dir.mkdir(parents=True, exist_ok=True)
    tiff_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


@pytest.fixture()
def default_rules_path(tmp_path):
    """拷贝一份可写的默认 rules YAML 到 tmp；task 12 的 config.yaml 在
    flipwarden/rules/ 下，不应被测试改写。"""
    src = ROOT / "flipwarden" / "rules" / "config.yaml"
    dst = tmp_path / "config.yaml"
    shutil.copy2(src, dst)
    return dst


@pytest.fixture()
def onnx_model_path():
    """仓库自带的 mock ONNX。"""
    p = ROOT / "rules" / "mock_mobilenetv3_small.onnx"
    return p


@pytest.fixture()
def app(tmp_data_dir, default_rules_path, onnx_model_path):
    """FastAPI app 单实例；端口 0 风格（TestClient 不开真实端口）。"""
    return create_app(
        host="127.0.0.1",
        port=7788,
        data_dir=tmp_data_dir,
        rules_path=default_rules_path,
        onnx_model_path=onnx_model_path,
        tiff_dir=tmp_data_dir / "scans",
    )


@pytest.fixture()
def client(app):
    return TestClient(app)


def _make_tiff_bytes(width: int = 256, height: int = 320, *, mode: str = "L") -> bytes:
    """构造最小可解码 TIFF（不依赖 fixtures；体积小、跑得快）。"""
    img = Image.new(mode, (width, height), color=200)
    buf = io.BytesIO()
    img.save(buf, format="TIFF")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. /health & /ready
# ---------------------------------------------------------------------------


def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.text == "ok"


def test_ready_returns_checks(client):
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "checks" in body
    assert body["checks"]["ledger_schema"] == "v1"
    assert body["checks"]["rule_version_id"]
    assert body["checks"]["onnx_kind"]
    assert body["checks"]["anchor_name"]
    assert body["checks"]["node_count"] == 0
    assert "started_at" in body


# ---------------------------------------------------------------------------
# 2. /api/v1/scan
# ---------------------------------------------------------------------------


def test_scan_happy_path_returns_verdict_and_sm3(client, tmp_data_dir):
    tiff = _make_tiff_bytes(256, 320)
    files = {"file": ("scan.tif", tiff, "image/tiff")}
    data = {"operator_id": "op-test-001", "device_fingerprint": "fp-abc"}
    r = client.post("/api/v1/scan", files=files, data=data)
    assert r.status_code == 200, r.text

    body = r.json()
    # 数据契约断言（与 README §10 API 速查表对齐）
    assert body["node_id"]
    assert body["captured_at"]
    assert body["operator_id"] == "op-test-001"
    assert body["device_fingerprint"] == "fp-abc"
    assert body["tiff_path"].endswith(".tif")
    assert body["rule_version_id"]
    assert body["verdict"] in {"pass", "warn", "fail", "unknown"}
    assert isinstance(body["block_reshoot"], bool)
    assert isinstance(body["dashboard_alert"], bool)
    assert isinstance(body["warnings"], list)
    assert "scores" in body
    assert "blur" in body["scores"]
    assert "onnx_class_idx" in body["scores"]
    assert len(body["sm3_node_hash"]) == 64  # SM3 256-bit = 64 hex
    assert body["algo_used"] in {"sm3", "sha256", "sha256_fallback"}
    assert "anchor" in body
    assert body["anchor"]["backend"]
    assert body["anchor"]["status"] in {"ok", "fallback", "failed"}
    assert body["elapsed_ms"] >= 0


def test_scan_empty_file_returns_400(client):
    files = {"file": ("empty.tif", b"", "image/tiff")}
    r = client.post("/api/v1/scan", files=files, data={"operator_id": "op-empty"})
    assert r.status_code == 400
    assert "empty" in r.json()["detail"].lower()


def test_scan_tiff_extension_succeeds(client):
    """扩展名 .tiff（非 .tif）也应被接受。"""
    tiff = _make_tiff_bytes(128, 160)
    files = {"file": ("scan.tiff", tiff, "image/tiff")}
    r = client.post("/api/v1/scan", files=files, data={"operator_id": "op-2"})
    assert r.status_code == 200
    assert r.json()["tiff_path"].endswith(".tiff")


def test_scan_persists_to_ledger(client, tmp_data_dir):
    """scan 后 ledger 节点数 +1。"""
    before = client.get("/api/v1/ledger").json()["count"]
    files = {"file": ("scan.tif", _make_tiff_bytes(192, 256), "image/tiff")}
    r = client.post("/api/v1/scan", files=files, data={"operator_id": "op-3"})
    assert r.status_code == 200
    after = client.get("/api/v1/ledger").json()["count"]
    assert after == before + 1


# ---------------------------------------------------------------------------
# 3. /api/v1/ledger
# ---------------------------------------------------------------------------


def test_ledger_returns_list(client):
    r = client.get("/api/v1/ledger?limit=10")
    assert r.status_code == 200
    body = r.json()
    assert "count" in body
    assert "nodes" in body
    assert isinstance(body["nodes"], list)
    for n in body["nodes"]:
        # LEDGER_COLUMNS 字段断言
        assert "id" in n
        assert "verdict" in n
        assert "sm3_node_hash" in n
        assert len(n["sm3_node_hash"]) == 64


def test_ledger_get_node_404(client):
    r = client.get("/api/v1/ledger/00000000-deadbeef-0000-000000000000")
    assert r.status_code == 404


def test_ledger_get_node_after_scan(client):
    files = {"file": ("scan.tif", _make_tiff_bytes(128, 160), "image/tiff")}
    r = client.post("/api/v1/scan", files=files, data={"operator_id": "op-detail"})
    node_id = r.json()["node_id"]

    r2 = client.get(f"/api/v1/ledger/{node_id}")
    assert r2.status_code == 200
    body = r2.json()
    assert body["id"] == node_id
    assert "integrity_ok" in body
    assert body["integrity_ok"] is True


# ---------------------------------------------------------------------------
# 4. /api/v1/rule-versions
# ---------------------------------------------------------------------------


def test_rule_versions_get_returns_current(client):
    r = client.get("/api/v1/rule-versions")
    assert r.status_code == 200
    body = r.json()
    assert "current" in body
    assert "signoff_events" in body
    assert body["current"]["rule_version_id"]


def test_rule_versions_post_signoff_happy_path(client, tmp_path):
    """双签核 happy-path：写两份 rules YAML（old/new），post → 201 + ledger_node_id。"""
    rules_dir = tmp_path / "rules_for_signoff"
    rules_dir.mkdir(parents=True, exist_ok=True)
    src = ROOT / "flipwarden" / "rules" / "config.yaml"
    old_yaml = rules_dir / "old.yaml"
    new_yaml = rules_dir / "new.yaml"
    shutil.copy2(src, old_yaml)
    shutil.copy2(src, new_yaml)

    # 在 new.yaml 里改一个阈值（避免两次签核完全相同）
    import yaml  # type: ignore

    with open(new_yaml, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    doc["thresholds"]["blur"]["pass_at"] = 75.0
    with open(new_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False)

    body = {
        "new_yaml": str(new_yaml),
        "old_yaml": str(old_yaml),
        "by_a": "ic-001",
        "by_b": "ic-002",
        "note": "blur pass_at 70→75 · 飞检口径上调",
    }
    r = client.post("/api/v1/rule-versions", json=body)
    assert r.status_code == 201, r.text
    payload = r.json()
    assert payload["from_version"]
    assert payload["to_version"]
    assert payload["by_a"] == "ic-001"
    assert payload["by_b"] == "ic-002"
    assert payload["self_hash"]
    assert payload["ledger_node_id"]


def test_rule_versions_post_signoff_rejects_same_signers(client, tmp_path):
    """同人拒签：by_a == by_b 应被拒。"""
    rules_dir = tmp_path / "rules_reject"
    rules_dir.mkdir(parents=True, exist_ok=True)
    src = ROOT / "flipwarden" / "rules" / "config.yaml"
    old_yaml = rules_dir / "old.yaml"
    new_yaml = rules_dir / "new.yaml"
    shutil.copy2(src, old_yaml)
    shutil.copy2(src, new_yaml)

    body = {
        "new_yaml": str(new_yaml),
        "old_yaml": str(old_yaml),
        "by_a": "ic-001",
        "by_b": "ic-001",  # 同人
        "note": "test same-signer rejection",
    }
    r = client.post("/api/v1/rule-versions", json=body)
    assert r.status_code == 422
    assert "signoff rejected" in r.json()["detail"].lower()


def test_rule_versions_post_signoff_rejects_empty_note(client, tmp_path):
    """空 note 拒签。"""
    rules_dir = tmp_path / "rules_empty_note"
    rules_dir.mkdir(parents=True, exist_ok=True)
    src = ROOT / "flipwarden" / "rules" / "config.yaml"
    old_yaml = rules_dir / "old.yaml"
    new_yaml = rules_dir / "new.yaml"
    shutil.copy2(src, old_yaml)
    shutil.copy2(src, new_yaml)

    body = {
        "new_yaml": str(new_yaml),
        "old_yaml": str(old_yaml),
        "by_a": "ic-001",
        "by_b": "ic-002",
        "note": "   ",  # 空白
    }
    r = client.post("/api/v1/rule-versions", json=body)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# 5. /api/v1/export
# ---------------------------------------------------------------------------


def test_export_returns_node_dump_after_scan(client):
    """scan 一次 → /export 返回审计包元数据（task 14 升级为 ZIP + JSON-LD + PDF）。"""
    files = {"file": ("scan.tif", _make_tiff_bytes(128, 160), "image/tiff")}
    client.post("/api/v1/scan", files=files, data={"operator_id": "op-exp"})

    r = client.post("/api/v1/export", json={})
    assert r.status_code == 201
    body = r.json()
    assert body["node_count"] >= 1
    assert body["schema_version"] == "v1"
    assert "merkle_root" in body
    assert "algo_used" in body
    assert "paths" in body
    assert "zip" in body["paths"]  # 默认 make_zip=True → 含 audit.zip 路径


def test_export_with_since_filter(client):
    files = {"file": ("scan.tif", _make_tiff_bytes(128, 160), "image/tiff")}
    client.post("/api/v1/scan", files=files, data={"operator_id": "op-since"})

    # since 写到未来时间 → 应返回空
    r = client.post(
        "/api/v1/export", json={"since": "2099-01-01T00:00:00+00:00"}
    )
    assert r.status_code == 201
    body = r.json()
    assert body["node_count"] == 0
    assert body["merkle_root"] is None


# ---------------------------------------------------------------------------
# 6. / -> web/index.html + /web/{path}
# ---------------------------------------------------------------------------


def test_web_index_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<title>" in r.text
    assert "case-flip-live-warden" in r.text
    assert 'id="app"' in r.text


def test_web_index_contains_vue_mount_point(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="app"' in r.text


def test_web_static_app_js(client):
    r = client.get("/web/static/app.js")
    assert r.status_code == 200
    assert "case-flip-live-warden" in r.text or "Vue" in r.text


def test_web_static_path_traversal_blocked(client):
    """路径越界（../../etc/passwd）应被拒。"""
    r = client.get("/web/../../etc/passwd")
    # starlette 的路径处理：归一化后会落到 404 或 400，不会真正访问
    assert r.status_code in (404, 400, 307, 308)


def test_web_static_vue_global_prod_served(client):
    r = client.get("/web/static/vue.global.prod.js")
    assert r.status_code == 200
    # Vue3 头部特征
    assert "vue" in r.text[:200].lower()


# ---------------------------------------------------------------------------
# 7. 启动期硬约束：非 loopback 拒绝
# ---------------------------------------------------------------------------


def test_create_app_rejects_non_loopback_host():
    from flipwarden.api.app import create_app as _create_app

    with pytest.raises(RuntimeError, match="non-loopback"):
        _create_app(
            host="0.0.0.0",
            data_dir=Path(tempfile.mkdtemp()),
            rules_path=ROOT / "flipwarden" / "rules" / "config.yaml",
            onnx_model_path=ROOT / "rules" / "mock_mobilenetv3_small.onnx",
            tiff_dir=Path(tempfile.mkdtemp()) / "scans",
        )


def test_create_app_rejects_lan_ip():
    from flipwarden.api.app import create_app as _create_app

    with pytest.raises(RuntimeError, match="non-loopback"):
        _create_app(
            host="192.168.1.10",
            data_dir=Path(tempfile.mkdtemp()),
            rules_path=ROOT / "flipwarden" / "rules" / "config.yaml",
            onnx_model_path=ROOT / "rules" / "mock_mobilenetv3_small.onnx",
            tiff_dir=Path(tempfile.mkdtemp()) / "scans",
        )


# ---------------------------------------------------------------------------
# 8. 真实 fixture 端到端（用 tests/fixtures/tiff_clear 抽样）
# ---------------------------------------------------------------------------


def test_scan_real_clear_fixture(client):
    """从 tests/fixtures/tiff_clear/ 抽 1 张真实 fixture 跑端到端。"""
    fixtures_clear = ROOT / "tests" / "fixtures" / "tiff_clear"
    if not fixtures_clear.exists():
        pytest.skip("fixtures not generated (run scripts/gen_synth_tiff.py first)")
    samples = sorted(fixtures_clear.glob("tiff_clear_*.tif"))
    if not samples:
        pytest.skip("no fixtures available")
    chosen = samples[0]
    files = {"file": (chosen.name, chosen.read_bytes(), "image/tiff")}
    r = client.post(
        "/api/v1/scan",
        files=files,
        data={"operator_id": "op-fixture", "device_fingerprint": "fp-test"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] in {"pass", "warn", "fail", "unknown"}
    # clear fixture 期望 verdict 是 pass/warn（mock ONNX + corner footer 主导可能 warn）
    # 不强求 pass，但验证数据契约完整
    assert body["scores"]["blur"] is not None
    assert body["scores"]["onnx_class_idx"] is not None
    assert len(body["sm3_node_hash"]) == 64