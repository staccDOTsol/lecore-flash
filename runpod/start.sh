#!/usr/bin/env bash
# lecore deepseek-v4-flash — full stack boot: vLLM (model) + HRR sidecar + gateway.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/runpod-volume/DeepSeek-V4-Flash-0731}"
TP="${TENSOR_PARALLEL:-2}"
# RunPod LB injects PORT for the container's HTTP listener; GATEWAY_PORT wins.
PORT="${GATEWAY_PORT:-${PORT:-8000}}"

echo "=== vLLM serving $MODEL_PATH (TP=$TP) ==="
vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --enable-expert-parallel \
  --port 8001 \
  > /var/log/vllm.log 2>&1 &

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
export UPSTREAM_OPENAI_BASE_URL="${UPSTREAM_OPENAI_BASE_URL:-http://127.0.0.1:8001/v1}"
export UPSTREAM_MODEL_ID="$MODEL_PATH"
export MAX_JSON_BODY="${MAX_JSON_BODY:-536870912}"
export CLIENT_CONTEXT_LENGTH="${CLIENT_CONTEXT_LENGTH:-8000000}"
exec uvicorn app:app --host 0.0.0.0 --port "$PORT" --log-level info
