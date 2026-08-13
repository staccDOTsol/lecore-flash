#!/usr/bin/env bash
# CPU façade: always-on responder OR gateway+HRR (no vLLM in this image).
# ROLE=responder|gateway. RunPod LB injects PORT; default 8000.
set -euo pipefail

PORT="${GATEWAY_PORT:-${PORT:-8000}}"
export PORT
export PORT_HEALTH="${PORT_HEALTH:-$PORT}"

if [[ "${ROLE:-gateway}" == "responder" ]]; then
  echo "=== responder on 0.0.0.0:$PORT ==="
  exec python3 /app/responder.py
fi

echo "=== HRR sidecar (7090) ==="
export HRR_DATA_DIR="${HRR_DATA_DIR:-/tmp/hrr-data}"
export HRR_MAX_BODY="${HRR_MAX_BODY:-64000000}"
cd /app/hrr-context/service
python3 server.py > /var/log/hrr.log 2>&1 &

echo "=== gateway on 0.0.0.0:$PORT ==="
cd /app
export HRR_BASE_URL="${HRR_BASE_URL:-http://127.0.0.1:7090}"
export HRR_SERVICE_TOKEN="${HRR_SERVICE_TOKEN:-hrr-lab-token}"
export HRR_SERVICE_SECRET="${HRR_SERVICE_SECRET:-hrr-lab-token}"
export MAX_JSON_BODY="${MAX_JSON_BODY:-536870912}"
export CLIENT_CONTEXT_LENGTH="${CLIENT_CONTEXT_LENGTH:-8000000}"
# UPSTREAM_OPENAI_BASE_URL must be set on the endpoint. Empty → 503 flash_unavailable.
exec uvicorn app:app --host 0.0.0.0 --port "$PORT" --log-level info
