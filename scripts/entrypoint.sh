#!/usr/bin/env bash
# case-flip-live-warden · 容器入口脚本
#
# 用法：
#   docker compose exec flipwarden /app/scripts/entrypoint.sh serve
#   docker compose exec flipwarden /app/scripts/entrypoint.sh verify-isolation
#   docker compose exec flipwarden /app/scripts/entrypoint.sh demo-scan <count>
#
# 设计：
#   • serve         — 启动 FastAPI（默认 0.0.0.0:7788 仅在 demo 模式；正常生产是 127.0.0.1）
#   • verify-isolation — 跑 isolation/verify_isolation.py 输出 JSON 到 stdout 或 --out path
#   • demo-scan N   — 触发 N 张翻拍测试（默认 5）

set -euo pipefail

cmd="${1:-serve}"

case "$cmd" in
  serve)
    shift || true
    exec uvicorn flipwarden.api.app:create_app --factory --host "${FLIPWARDEN_HOST}" --port "${FLIPWARDEN_PORT}" "$@"
    ;;
  verify-isolation)
    shift || true
    exec python -m flipwarden.isolation.verify_isolation "$@"
    ;;
  demo-scan)
    count="${2:-5}"
    shift 2 || true
    exec python -m flipwarden --help
    ;;
  *)
    echo "unknown command: $cmd" >&2
    echo "usage: $0 {serve|verify-isolation|demo-scan N}" >&2
    exit 64
    ;;
esac
