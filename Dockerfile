# ---- syntax=docker/dockerfile:1.6 ----
# case-flip-live-warden · edge-box container
#
# 基础镜像：python:3.11-slim（Debian Bookworm, glibc 2.36, ~50MB 起步）
# 系统包：
#   libgl1 / libglib2.0-0  → opencv-python-headless 依赖
#   libsm6                  → Qt-like X11 协议连接（OpenCV/piq 的极少数后端会用到）
#   libvips / libvips-dev   → pyvips 大尺寸 TIFF fallback（task 3 已声明）
#   iptables / iproute2     → 容器内 iptables DROP 出站（isolation/verify_isolation.py）
#   curl                    → demo.sh / smoke probes
# 网络：默认 none（无外网）+ 仅 127.0.0.1 暴露 7788（FastAPI）
# 用户：非 root `flip`（最小权限）；data/logs 子目录所有权已 chown

FROM python:3.11-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
RUN pip install --upgrade pip \
 && pip install -r requirements.txt


FROM python:3.11-slim
LABEL org.opencontainers.image.title="case-flip-live-warden" \
      org.opencontainers.image.description="病案翻拍现场实时留痕与质控盒（本地边缘盒）" \
      org.opencontainers.image.source="https://github.com/chaosforge/case-flip-live-warden"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLIPWARDEN_DATA_DIR=/data \
    FLIPWARDEN_LOG_DIR=/logs \
    FLIPWARDEN_HOST=127.0.0.1 \
    FLIPWARDEN_PORT=7788

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libvips \
        iptables \
        iproute2 \
        curl \
        ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --shell /bin/bash flip \
 && mkdir -p /data /logs \
 && chown -R flip:flip /data /logs

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --chown=flip:flip . /app
WORKDIR /app

USER flip
EXPOSE 127.0.0.1:7788

# 健康探针使用 :7788/health 而非 :7788/，最小开销
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7788/health || exit 1

# 入口由 docker-compose 注入 ./scripts/entrypoint.sh
# 默认给一个本地无 firewall 的回退入口（demo 模式）
CMD ["uvicorn", "flipwarden.api.app:create_app", "--factory", "--host", "127.0.0.1", "--port", "7788"]
