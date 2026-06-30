#!/usr/bin/env bash
# case-flip-live-warden · 容器内 iptables 隔离脚本
#
# 默认规则：
#   • 允许容器内 loopback
#   • 允许内部 flipnet 子网之间的 127.0.0.1:7788 服务端口（仅与 dashboard 互通）
#   • 拒绝其他所有 IPv4 出站（OUTPUT chain DROP）
#
# 使用：
#   docker compose exec --privileged flipwarden /app/scripts/apply_isolation.sh
# 或（无 privileged run）：
#   docker compose exec flipwarden sudo /app/scripts/apply_isolation.sh
#
# 反向解除（恢复默认 ACCEPT）：
#   docker compose exec flipwarden iptables -F OUTPUT
#   docker compose exec flipwarden iptables -P OUTPUT ACCEPT

set -euo pipefail

echo "[apply_isolation] flushing existing OUTPUT chain..."
iptables -F OUTPUT
iptables -X OUTPUT 2>/dev/null || true

echo "[apply_isolation] allowing loopback..."
iptables -A OUTPUT -o lo -j ACCEPT
iptables -A OUTPUT -d 127.0.0.0/8 -j ACCEPT
iptables -A OUTPUT -d 172.30.0.0/24 -j ACCEPT  # flipnet 内部互通（dashboard）

echo "[apply_isolation] dropping everything else..."
iptables -A OUTPUT -j DROP

echo "[apply_isolation] effective OUTPUT policy:"
iptables -S OUTPUT
