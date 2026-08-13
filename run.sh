#!/usr/bin/env bash
# Lecore dogfood API Gateway — listen 8765. In-weight Flash behind HRR attach (no Vast / OpenRouter / no stub).
# Default HRR is local fail-closed remote, never in-memory.
set -euo pipefail
cd "$(dirname "$0")"

export HRR_BASE_URL="${HRR_BASE_URL:-http://127.0.0.1:7090}"
export HRR_SERVICE_TOKEN="${HRR_SERVICE_TOKEN:-${HRR_SERVICE_SECRET:-hrr-lab-token}}"
export HRR_SERVICE_SECRET="${HRR_SERVICE_SECRET:-$HRR_SERVICE_TOKEN}"
export HRR_SERVICE_HEADER="${HRR_SERVICE_HEADER:-X-HRR-Service-Token}"
# Empty UPSTREAM → 503 flash_unavailable (app.py). Do not default to a
# dead Vast IP. Set UPSTREAM_OPENAI_BASE_URL to a live Flash serve.
export UPSTREAM_OPENAI_BASE_URL="${UPSTREAM_OPENAI_BASE_URL:-}"
export UPSTREAM_MODEL_ID="${UPSTREAM_MODEL_ID:-/workspace/models/DeepSeek-V4-Flash-0731-serve}"
export GATEWAY_AUTO_STICKY="${GATEWAY_AUTO_STICKY:-1}"

PORT="${GATEWAY_PORT:-8765}"
HOST="${GATEWAY_HOST:-0.0.0.0}"

port_busy() {
  local p="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn 2>/dev/null | grep -qE ":${p}[[:space:]]"
  else
    python3 - "$p" << 'EOF'
import socket, sys
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("0.0.0.0", int(sys.argv[1])))
except OSError:
    raise SystemExit(0)
else:
    raise SystemExit(1)
finally:
    s.close()
EOF
  fi
}

if port_busy "$PORT"; then
  echo "WARN: port ${PORT} busy; searching fallback..." >&2
  found=""
  for p in 8766 8767 8770 8875 9876; do
    if ! port_busy "$p"; then
      found="$p"
      break
    fi
  done
  if [[ -z "$found" ]]; then
    echo "ERROR: no free port among 8765/8766/8767/8770/8875/9876" >&2
    exit 1
  fi
  echo "WARN: using PORT=${found}" >&2
  PORT="$found"
fi

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -c "import fastapi, uvicorn, httpx" 2>/dev/null || \
  .venv/bin/pip install -r requirements.txt

echo "Starting lecore gateway on ${HOST}:${PORT}"
echo "HRR_BASE_URL=${HRR_BASE_URL}"
echo "HRR_SERVICE_HEADER=${HRR_SERVICE_HEADER}"
if [[ -n "${UPSTREAM_OPENAI_BASE_URL:-}" ]]; then
  echo "UPSTREAM_OPENAI_BASE_URL=${UPSTREAM_OPENAI_BASE_URL}"
else
  echo "UPSTREAM_OPENAI_BASE_URL=(unset) — 503 flash_unavailable, no stub"
fi
echo "UPSTREAM_MODEL_ID=${UPSTREAM_MODEL_ID}"
echo "GATEWAY_AUTO_STICKY=${GATEWAY_AUTO_STICKY}"
export MAX_JSON_BODY="${MAX_JSON_BODY:-536870912}"
echo "MAX_JSON_BODY=${MAX_JSON_BODY}"
exec .venv/bin/uvicorn app:app --host "$HOST" --port "$PORT" --log-level info --timeout-keep-alive 300 --h11-max-incomplete-event-size 1073741824
