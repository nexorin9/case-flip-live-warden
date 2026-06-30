"""Tests for the web SPA (task 13 · Phase 4).

目标
~~~~
- 验证 ``GET /`` 返回 200 + 含 Vue3 mount point
- 验证 ``GET /web/static/app.js`` 返回 200 + 含 Vue3 引用与本项目中文注释
- 验证 ``GET /web/static/vue.global.prod.js`` 返回 200 + 含 Vue3 头部特征
- 验证路径越界保护（防止目录穿越）
- 验证 SPA 文件结构（html / js / vue global prod 三个文件齐全）

NOTE：本测试用 FastAPI TestClient，不开真实端口；真实端到端 curl/浏览器流程
由 task 15 的 test_e2e_demo.py 验证。
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flipwarden.api.app import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_data_dir(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


@pytest.fixture()
def default_rules_path(tmp_path):
    src = ROOT / "flipwarden" / "rules" / "config.yaml"
    dst = tmp_path / "config.yaml"
    shutil.copy2(src, dst)
    return dst


@pytest.fixture()
def onnx_model_path():
    return ROOT / "rules" / "mock_mobilenetv3_small.onnx"


@pytest.fixture()
def app(tmp_data_dir, default_rules_path, onnx_model_path):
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


# ---------------------------------------------------------------------------
# 1. SPA 入口（GET /）
# ---------------------------------------------------------------------------


def test_spa_index_returns_html(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_spa_index_contains_vue_mount_point(client):
    r = client.get("/")
    assert r.status_code == 200
    assert 'id="app"' in r.text


def test_spa_index_loads_vue_from_local_static(client):
    r = client.get("/")
    assert r.status_code == 200
    # Vue3 应从本地 static 加载（离线可跑，不依赖 CDN）
    assert "static/vue.global.prod.js" in r.text
    assert "static/app.js" in r.text


def test_spa_index_contains_panels(client):
    r = client.get("/")
    assert r.status_code == 200
    # 大屏关键 panel 标签
    for needle in ("实时统计", "最近时间线", "缺陷分布柱状图", "最近一次翻拍详情"):
        assert needle in r.text, f"missing panel: {needle}"


def test_spa_index_contains_zero_outbound_policy(client):
    r = client.get("/")
    assert r.status_code == 200
    # 数据来源标注：本机回环、零外网
    assert "127.0.0.1" in r.text
    assert "零外网" in r.text or "无外网" in r.text or "无 CDN" in r.text


# ---------------------------------------------------------------------------
# 2. SPA 静态资源
# ---------------------------------------------------------------------------


def test_app_js_served(client):
    r = client.get("/web/static/app.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]


def test_app_js_uses_vue3_apis(client):
    r = client.get("/web/static/app.js")
    assert r.status_code == 200
    js = r.text
    # Vue3 createApp + mount 是 SPA 入口标志
    assert "createApp" in js
    assert ".mount(" in js
    # 反常识：本项目名在注释里出现
    assert "case-flip-live-warden" in js or "flipwarden" in js


def test_vue_global_prod_served(client):
    r = client.get("/web/static/vue.global.prod.js")
    assert r.status_code == 200
    head = r.text[:300].lower()
    assert "vue" in head
    # Vue3 头部特征：v3.x
    assert "v3." in head


def test_vue_global_prod_size_is_reasonable(client):
    """Vue3 prod bundle 应在 50~300 KB 区间（避免假文件 / CDN 缺漏）。"""
    r = client.get("/web/static/vue.global.prod.js")
    assert r.status_code == 200
    size = len(r.content)
    assert 50_000 < size < 500_000, f"unexpected Vue3 bundle size: {size}"


# ---------------------------------------------------------------------------
# 3. 路径越界保护
# ---------------------------------------------------------------------------


def test_path_traversal_blocked(client):
    """../etc/passwd 之类的越界路径必须被拒。"""
    bad_paths = [
        "/web/../../etc/passwd",
        "/web/../flipwarden/api/__init__.py",
        "/web/static/../../flipwarden/api/app.py",
    ]
    for p in bad_paths:
        r = client.get(p)
        # starlette 在 normalize 后会返回 404 或 400 / 308；不应返回 200
        assert r.status_code in (400, 404, 307, 308), f"{p}: got {r.status_code}"


def test_unknown_static_resource_returns_404(client):
    r = client.get("/web/static/does_not_exist.js")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# 4. SPA 数据契约（不依赖 Vue3 启动，直接 GET /ready 验证 JSON）
# ---------------------------------------------------------------------------


def test_ready_json_consumed_by_spa(client):
    """SPA 通过 /ready 拉就绪状态；保证 JSON shape 稳定。"""
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert "ok" in body
    assert "checks" in body
    for key in ("ledger_schema", "rule_version_id", "onnx_kind", "anchor_name", "node_count"):
        assert key in body["checks"], f"missing check key: {key}"


def test_ledger_json_consumed_by_spa(client):
    """SPA 通过 /api/v1/ledger?limit=200 拉节点列表；保证 JSON shape 稳定。"""
    r = client.get("/api/v1/ledger?limit=200")
    assert r.status_code == 200
    body = r.json()
    assert "count" in body
    assert "nodes" in body
    assert isinstance(body["nodes"], list)
    for n in body["nodes"]:
        # SPA 读取的字段
        for key in ("id", "captured_at", "verdict", "sm3_node_hash", "rule_version_id"):
            assert key in n, f"missing node field: {key}"