#!/usr/bin/env bash
# case-flip-live-warden · 一键 demo（30 秒演示故事线）
#
# 用法：
#   ./demo.sh                # 默认：合成 5 张 + 启动本地容器（无 docker 时走本地 uvicorn）+ 翻拍 → 留痕 → 导出 → 验证隔离
#   ./demo.sh --no-docker    # 强制本地 uvicorn 子进程（不依赖 docker）
#   ./demo.sh --count N      # 触发 N 张翻拍（默认 5）
#   ./demo.sh --fixture IDX  # 用 tiff_clear 类的第 IDX 张做触发（默认 1）
#   ./demo.sh --no-clean     # 不清理 demo_report/ 与 .demo_run/（保留产物供查看）
#   ./demo.sh --skip-isolation  # 跳过 iptables 验证（无 NET_ADMIN 时使用）
#   ./demo.sh --escl         # 同时启动 eSCL mock（127.0.0.1:7789）并向其推送一张翻拍
#
# 输出：
#   demo_report/
#     ├── scan_log.jsonl          # 翻拍员逐张翻拍的 API 响应
#     ├── audit.zip               # 离线审计包（含 JSON-LD + PDF + verify_chain.py）
#     ├── verify_chain.txt        # 自校验报告
#     ├── isolation_report.json   # 隔离验证结果（含人类可读 PASS/FAIL 表）
#     └── SUMMARY.md              # 30 秒演示故事线总览（可直接贴公众号）
#
# 依赖：
#   bash 4+, python3.11+, docker（可选）, curl, jq（可选）

set -euo pipefail

# ---- config ----
COUNT=5
FIXTURE_IDX=1
USE_DOCKER=auto   # auto / yes / no
CLEAN=1
SKIP_ISOLATION=0
ESCL_ENABLED=0
ESCL_PORT=7789
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${ROOT_DIR}"
REPORT_DIR="${ROOT_DIR}/demo_report"

# ---- argparse ----
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-docker) USE_DOCKER=no; shift ;;
    --docker) USE_DOCKER=yes; shift ;;
    --count) COUNT="$2"; shift 2 ;;
    --fixture) FIXTURE_IDX="$2"; shift 2 ;;
    --no-clean) CLEAN=0; shift ;;
    --skip-isolation) SKIP_ISOLATION=1; shift ;;
    --escl) ESCL_ENABLED=1; shift ;;
    --escl-port) ESCL_PORT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,21p' "${BASH_SOURCE[0]}"
      exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 64 ;;
  esac
done

# ---- helpers ----
log() { printf '[demo] %s\n' "$*" >&2; }
fail() { printf '[demo] FAIL: %s\n' "$*" >&2; exit 1; }

# detect docker availability
if [[ "$USE_DOCKER" == "auto" ]]; then
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    USE_DOCKER=yes
  else
    USE_DOCKER=no
  fi
fi
log "USE_DOCKER=${USE_DOCKER}"

# ---- preflight ----
[[ -d "${PROJECT_DIR}/tests/fixtures/tiff_clear" ]] || fail "fixtures missing — run scripts/gen_synth_tiff.py first"
[[ -f "${PROJECT_DIR}/scripts/gen_synth_tiff.py" ]] || fail "scripts/gen_synth_tiff.py missing"

# ---- clean / prepare ----
if [[ "$CLEAN" -eq 1 ]]; then
  rm -rf "${REPORT_DIR}"
  rm -rf "${PROJECT_DIR}/.demo_run"
fi
mkdir -p "${REPORT_DIR}" "${PROJECT_DIR}/.demo_run"

# ---- step 1 · synthesize 5 tiffs into .demo_run/inbox (idempotent if exists) ----
log "step 1 · synthesize ${COUNT} clear-class tiffs into .demo_run/inbox/"
mkdir -p "${PROJECT_DIR}/.demo_run/inbox"
python3 "${PROJECT_DIR}/scripts/gen_synth_tiff.py" \
  --out "${PROJECT_DIR}/.demo_run/inbox" \
  --per-class "${COUNT}" \
  --classes tiff_clear \
  --seed "$((FIXTURE_IDX * 1000 + COUNT))" >/dev/null

# ---- step 2 · start backend ----
API_PORT=7788
API_BASE="http://127.0.0.1:${API_PORT}"

if [[ "$USE_DOCKER" == "yes" ]]; then
  log "step 2 · docker compose up flipwarden"
  ( cd "${PROJECT_DIR}" && docker compose up -d flipwarden )
  for i in $(seq 1 30); do
    if curl -fsS "${API_BASE}/health" >/dev/null 2>&1; then
      log "  /health OK after ${i}s"
      break
    fi
    sleep 1
  done
  curl -fsS "${API_BASE}/health" >/dev/null || fail "backend never became healthy (curl /health)"
else
  log "step 2 · launch uvicorn in background (FLIPWARDEN_DATA_DIR=.demo_run/data)"
  rm -rf "${PROJECT_DIR}/.demo_run/data"
  FLIPWARDEN_DATA_DIR="${PROJECT_DIR}/.demo_run/data" \
  FLIPWARDEN_HOST=127.0.0.1 \
  FLIPWARDEN_PORT="${API_PORT}" \
  PYTHONPATH="${PROJECT_DIR}" \
  python3 -m uvicorn flipwarden.api.app:create_app --factory \
    --host 127.0.0.1 --port "${API_PORT}" \
    >"${PROJECT_DIR}/.demo_run/server.log" 2>&1 &
  SERVER_PID=$!
  echo "${SERVER_PID}" > "${PROJECT_DIR}/.demo_run/server.pid"
  for i in $(seq 1 30); do
    if curl -fsS "${API_BASE}/health" >/dev/null 2>&1; then
      log "  /health OK after ${i}s (pid=${SERVER_PID})"
      break
    fi
    sleep 1
  done
  curl -fsS "${API_BASE}/health" >/dev/null || fail "backend never became healthy (curl /health)"
fi

# ---- step 2b · optional eSCL mock on 127.0.0.1:ESCL_PORT ----
if [[ "${ESCL_ENABLED}" -eq 1 ]]; then
  log "step 2b · launch eSCL mock on 127.0.0.1:${ESCL_PORT}"
  ESCL_INBOX="${PROJECT_DIR}/.demo_run/escl_inbox"
  mkdir -p "${ESCL_INBOX}"
  FLIPWARDEN_HOST=127.0.0.1 \
  PYTHONPATH="${PROJECT_DIR}" \
  python3 -c "
import sys, os, json, time, threading
sys.path.insert(0, '${PROJECT_DIR}')
from flipwarden.ingest.escl_mock import EsclMockSource
src = EsclMockSource('${ESCL_INBOX}', host='127.0.0.1', port=${ESCL_PORT})
src.start()
for _ in range(50):
    if src.bound_port is not None:
        break
    time.sleep(0.05)
with open('${PROJECT_DIR}/.demo_run/escl_mock.json', 'w') as fh:
    json.dump({'host': '127.0.0.1', 'port': src.bound_port, 'ingest_dir': '${ESCL_INBOX}'}, fh)
# Block forever (until killed by parent).
try:
    ev = threading.Event()
    ev.wait()
except KeyboardInterrupt:
    pass
" \
    >"${PROJECT_DIR}/.demo_run/escl_mock.log" 2>&1 &
  ESCL_PID=$!
  echo "${ESCL_PID}" > "${PROJECT_DIR}/.demo_run/escl_mock.pid"
  # Wait until the mock is bound (port reported).
  for i in $(seq 1 30); do
    if [[ -s "${PROJECT_DIR}/.demo_run/escl_mock.json" ]]; then
      log "  eSCL mock up (pid=${ESCL_PID}) → $(cat "${PROJECT_DIR}/.demo_run/escl_mock.json")"
      break
    fi
    sleep 0.1
  done
  [[ -s "${PROJECT_DIR}/.demo_run/escl_mock.json" ]] || fail "eSCL mock never reported bound port"
fi

# ---- step 3 · trigger N scans ----
log "step 3 · trigger ${COUNT} scans via /api/v1/scan"
SCAN_LOG="${REPORT_DIR}/scan_log.jsonl"
: >"${SCAN_LOG}"

# Pick first ${COUNT} .tif files from inbox
mapfile -t INBOX_FILES < <(find "${PROJECT_DIR}/.demo_run/inbox" -maxdepth 1 -name '*.tif' | head -n "${COUNT}")
[[ ${#INBOX_FILES[@]} -eq 0 ]] && fail "no tiffs found in inbox (gen_synth_tiff.py did not produce files)"

for path in "${INBOX_FILES[@]}"; do
  resp="$(curl -fsS -X POST \
    -F "tiff_file=@${path};type=image/tiff" \
    -F "operator_id=<EXAMPLE_OPERATOR>" \
    -F "device_fingerprint=$(uuidgen 2>/dev/null || echo demo-device-001)" \
    "${API_BASE}/api/v1/scan")"
  echo "${resp}" >>"${SCAN_LOG}"
done
log "  ${COUNT} scans recorded to ${SCAN_LOG}"

# ---- step 3b · optional eSCL mock push ----
if [[ "${ESCL_ENABLED}" -eq 1 && ${#INBOX_FILES[@]} -gt 0 ]]; then
  log "step 3b · push 1 TIFF into eSCL mock (multipart /eSCL/ScanJobs)"
  ESCL_BASE="http://127.0.0.1:${ESCL_PORT}"
  ESCL_LOG="${REPORT_DIR}/escl_log.jsonl"
  : >"${ESCL_LOG}"
  # Pick the first inbox file for the eSCL push (a single demo is enough).
  ESCL_FILE="${INBOX_FILES[0]}"
  ESCL_RESP="$(curl -fsS -X POST \
    -F "file=@${ESCL_FILE};type=image/tiff;filename=escl-push.tif" \
    "${ESCL_BASE}/eSCL/ScanJobs")" || ESCL_RESP="{\"status\":\"failed\"}"
  echo "${ESCL_RESP}" >>"${ESCL_LOG}"
  # Verify the TIFF landed in the eSCL inbox.
  ESCL_LANDED=$(find "${PROJECT_DIR}/.demo_run/escl_inbox" -maxdepth 1 -name '*.tif' 2>/dev/null | wc -l | tr -d ' ')
  log "  eSCL mock received TIFF: ${ESCL_LANDED} file(s) in .demo_run/escl_inbox/"
fi

# ---- step 4 · export + verify chain ----
log "step 4 · export audit.zip + run verify_chain.py"
EXPORT_RESP="$(curl -fsS -X POST "${API_BASE}/api/v1/export")"
ZIP_PATH="${REPORT_DIR}/audit.zip"
echo "${EXPORT_RESP}" | python3 -c "import json,sys,base64,pathlib; d=json.load(sys.stdin); zip_b64=d.get('paths',{}).get('zip_path') or d.get('zip_path'); pathlib.Path('${ZIP_PATH}').write_bytes(base64.b64decode(zip_b64) if zip_b64 else b'')"
if [[ -s "${ZIP_PATH}" ]]; then
  python3 -m zipfile -e "${ZIP_PATH}" "${REPORT_DIR}/audit_unzip" >/dev/null 2>&1 || true
  if [[ -f "${REPORT_DIR}/audit_unzip/verify_chain.py" ]]; then
    if python3 "${REPORT_DIR}/audit_unzip/verify_chain.py" --quiet >"${REPORT_DIR}/verify_chain.txt" 2>&1; then
      log "  verify_chain.py PASS"
    else
      log "  verify_chain.py FAIL (exit=$?) — see ${REPORT_DIR}/verify_chain.txt"
    fi
  else
    log "  no verify_chain.py in zip (api export path may have skipped embedding)"
  fi
fi

# ---- step 5 · isolation verify ----
if [[ "$SKIP_ISOLATION" -eq 1 ]]; then
  log "step 5 · isolation verify SKIPPED (--skip-isolation)"
  printf 'overall=skipped\n' >"${REPORT_DIR}/isolation_report.txt"
else
  log "step 5 · verify isolation (dry-run if not in Docker)"
  python3 -m flipwarden.isolation.verify_isolation \
    --out "${REPORT_DIR}/isolation_report.json" \
    --quiet 2>"${REPORT_DIR}/isolation_err.json" || true
  if [[ -s "${REPORT_DIR}/isolation_report.json" ]]; then
    python3 -c "import json,sys; r=json.load(open('${REPORT_DIR}/isolation_report.json')); open('${REPORT_DIR}/isolation_report.txt','w').write(r.get('summary','')+'\n')"
  fi
fi

# ---- step 6 · write SUMMARY.md ----
log "step 6 · write SUMMARY.md"
cat > "${REPORT_DIR}/SUMMARY.md" <<SUMMARY_MD
# case-flip-live-warden · 30 秒演示故事线

时间：$(date -u +%FT%TZ)
后端：${USE_DOCKER}
翻拍数：${COUNT}
eSCL mock：$([[ ${ESCL_ENABLED} -eq 1 ]] && echo "enabled (port ${ESCL_PORT})" || echo "disabled")

## 步骤 1 · 翻拍员确认
信息科（A 工号）和（B 工号）已双签核当前规则版本；翻拍员在科室内边缘盒前面按下「确认」键。

## 步骤 2 · 大屏弹红黄绿
每张翻拍 TIFF 经 4 路评分（模糊 / 缺角 / 错位 / 5 类分类）+ verdict 聚合后，
FastAPI 端点把红黄绿 + 当前规则版本号返回到前端大屏。

## 步骤 3 · SM3 节点入链
每张翻拍落账时，\`.flip_meta.json\` + SM3 哈希 + SQLite 节点同步双写（task 11），Merkle 根作为批次末节点。

## 步骤 4 · 审计包导出
发起 \`POST /api/v1/export\` 之后即可拿走加密 U 盘 / 内网 SMB 离线交付；
双击 \`verify_chain.py\` 自校验。

## 步骤 5 · 隔离验证
\`isolation_report.json\` 含 5 条 probe（udp/tcp × public DNS、https × public IP、DNS resolve、HTTPS GET）。
在容器 + iptables DROP 出站时所有 probe 都应 fail；demo 中走 --dry-run 时也会输出 PASS。

## 产物索引
- scan_log.jsonl     ${COUNT} 张 API 响应原文
- audit.zip          离线审计包（含 JSON-LD + PDF + verify_chain.py + README_AUDIT.txt）
- verify_chain.txt   自校验报告（PASS/FAIL）
- isolation_report.* 隔离验证报告
- audit_unzip/       解压产物（可选）

## 命令快查
\`\`\`bash
# 本地模式
./demo.sh --no-docker --count 5

# Docker 模式
./demo.sh --count 5
\`\`\`
SUMMARY_MD

# ---- step 7 · stop backend (only if local) ----
if [[ "$USE_DOCKER" == "no" && -f "${PROJECT_DIR}/.demo_run/server.pid" ]]; then
  PID=$(cat "${PROJECT_DIR}/.demo_run/server.pid")
  if kill -0 "${PID}" 2>/dev/null; then
    log "step 7 · stop local uvicorn (pid=${PID})"
    kill "${PID}" || true
    sleep 1
  fi
  rm -f "${PROJECT_DIR}/.demo_run/server.pid"
fi

# ---- step 7b · stop eSCL mock subprocess (if started) ----
if [[ -f "${PROJECT_DIR}/.demo_run/escl_mock.pid" ]]; then
  ESCL_PID=$(cat "${PROJECT_DIR}/.demo_run/escl_mock.pid")
  if kill -0 "${ESCL_PID}" 2>/dev/null; then
    log "step 7b · stop eSCL mock subprocess (pid=${ESCL_PID})"
    kill "${ESCL_PID}" || true
    sleep 0.3
  fi
  rm -f "${PROJECT_DIR}/.demo_run/escl_mock.pid" "${PROJECT_DIR}/.demo_run/escl_mock.json"
fi

log "done. report dir = ${REPORT_DIR}"
log "summary: ${REPORT_DIR}/SUMMARY.md"
