#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/hypermas}"
APP_USER="${APP_USER:-$(whoami)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SERVICE_PORT="${SERVICE_PORT:-8080}"

mkdir -p "$APP_DIR"
cp -r . "$APP_DIR"
cd "$APP_DIR"

if [[ ! -d ".venv" ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"

if [[ ! -f ".env" ]]; then
  cp .env.example .env
  chmod 600 .env
  echo "Created $APP_DIR/.env from .env.example. Set DEEPSEEK_API_KEY before starting."
fi

if command -v systemctl >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]]; then
  sed -e "s|__APP_DIR__|$APP_DIR|g" \
      -e "s|__APP_USER__|$APP_USER|g" \
      -e "s|__SERVICE_PORT__|$SERVICE_PORT|g" \
      deploy/hypermas.service > /etc/systemd/system/hypermas.service
  systemctl daemon-reload
  systemctl enable --now hypermas.service
  systemctl status --no-pager hypermas.service || true
fi

if command -v nginx >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]]; then
  sed -e "s|__SERVICE_PORT__|$SERVICE_PORT|g" \
      deploy/nginx-hypermas.conf > /etc/nginx/sites-available/hypermas
  ln -sf /etc/nginx/sites-available/hypermas /etc/nginx/sites-enabled/hypermas
  nginx -t && systemctl reload nginx
fi

echo "HyperMAS Linux deployment complete at $APP_DIR"
