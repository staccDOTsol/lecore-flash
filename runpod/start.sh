#!/usr/bin/env bash
# lecore deepseek-v4-flash — full stack boot: vLLM (model) + HRR sidecar + gateway.
set -euo pipefail

VOLUME="${RUNPOD_VOLUME:-/runpod-volume}"
MODEL_PATH="${MODEL_PATH:-$VOLUME/DeepSeek-V4-Flash-0731}"

# Resolve the model dir instead of trusting a hand-typed MODEL_PATH. An env var
# that is off by one character (-serve suffix, casing) otherwise crash-loops the
# worker with a vLLM stack trace that reads like a GPU problem. If MODEL_PATH is
# not a real dir, scan the volume for a HF tree (config.json + a .safetensors),
# preferring a *-serve dir since that is where the patched shard is copied in.
resolve_model_path() {
  local cand
  if [ -d "$MODEL_PATH" ] && [ -f "$MODEL_PATH/config.json" ]; then
    printf '%s' "$MODEL_PATH"; return 0
  fi
  shopt -s nullglob
  for cand in "$VOLUME"/*serve* "$VOLUME"/*; do
    [ -d "$cand" ] || continue
    [ -f "$cand/config.json" ] || continue
    set -- "$cand"/*.safetensors
    [ -e "$1" ] || continue
    printf '%s' "$cand"; return 0
  done
  return 1
}

if RESOLVED="$(resolve_model_path)"; then
  if [ "$RESOLVED" != "$MODEL_PATH" ]; then
    echo "=== MODEL_PATH '$MODEL_PATH' not usable; resolved to '$RESOLVED' ==="
  fi
  MODEL_PATH="$RESOLVED"
else
  echo "!!! No model tree found. MODEL_PATH='$MODEL_PATH'. Contents of $VOLUME:"
  ls -la "$VOLUME" 2>&1 || echo "  (volume not mounted — attach the network volume)"
  echo "!!! Set MODEL_PATH to one of the directories above (needs config.json + *.safetensors)."
  exit 1
fi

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
