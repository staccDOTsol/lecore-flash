#!/usr/bin/env bash
# lecore deepseek-v4-flash — full stack boot: vLLM (model) + HRR sidecar + gateway.

# Unconditional first line, to both streams: RunPod showed a container that
# started and exited 1 four times with NO output at all, which left "did the
# script even run?" unanswerable. If this line is absent from the logs, the
# failure is exec/permissions, not anything below it.
echo "=== start.sh alive (pid $$) ===" | tee /dev/stderr

set -uo pipefail
# Deliberately NOT -e: a failure here must surface as a served diagnostic, not
# a silent exit-1 crash loop that says nothing.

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
    # Guard $1: with nullglob a shard-less dir leaves no positional params, and
    # under `set -u` referencing $1 kills the subshell instead of skipping.
    set -- "$cand"/*.safetensors
    [ "$#" -gt 0 ] && [ -e "$1" ] || continue
    # COMPLETENESS, not existence. A half-finished download leaves config.json
    # and a few shards, which "at least one safetensors" happily accepts —
    # vLLM then dies instantly on the missing shards and the only symptom is
    # 0 bytes VRAM. Shard names encode the total: model-00001-of-00048 -> 48.
    local first total have
    first="$(basename "$1")"
    total="$(printf '%s' "$first" | sed -n 's/.*-of-0*\([0-9][0-9]*\)\.safetensors/\1/p')"
    if [ -n "$total" ]; then
      have="$#"
      if [ "$have" -lt "$total" ]; then
        echo "!!! $cand is INCOMPLETE: $have/$total shards present" >&2
        continue
      fi
    fi
    printf '%s' "$cand"; return 0
  done
  return 1
}

# Populate an empty volume from HuggingFace. The 200GB volume was created
# empty, which is why every boot before this reported "no model tree" — the
# weights were never staged. Set BOOTSTRAP_MODEL=1 to have the worker stage
# them itself: there is no pod capacity in this datacenter to do it any other
# way, and the volume is DC-locked to where the endpoint runs.
#
# BASE_REPO   stock 48-shard tree (~156GB)
# OVERLAY_REPO  optional: patched shard-00001 + lecore.json copied on top
# Answer health probes while the model downloads. Nothing listens on $PORT
# until uvicorn starts, which is AFTER bootstrap — so a 15-50 minute download
# looks dead to RunPod, the worker gets recycled, and the download restarts
# from scratch forever. This holds the port with 204 (initializing) until the
# real gateway takes over.
HOLDER_PID=""
start_health_holder() {
  local port="${PORT:-${GATEWAY_PORT:-8000}}"
  echo "=== health holder on :$port (204 while staging) ==="
  python3 - "$port" <<'PY' &
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Holder(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        # 204 == initializing. Must be bodyless or uvicorn-style clients see a
        # Content-Length violation.
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

HTTPServer(("0.0.0.0", int(sys.argv[1])), Holder).serve_forever()
PY
  HOLDER_PID=$!
}

stop_health_holder() {
  if [ -n "$HOLDER_PID" ]; then
    echo "=== stopping health holder (pid $HOLDER_PID) ==="
    kill "$HOLDER_PID" 2>/dev/null || true
    wait "$HOLDER_PID" 2>/dev/null || true
    HOLDER_PID=""
    sleep 1  # let the port free before uvicorn binds it
  fi
}

bootstrap_model() {
  local dest="$VOLUME/${BOOTSTRAP_DIR:-DeepSeek-V4-Flash-0731-serve}"
  local base="${BASE_REPO:-deepseek-ai/DeepSeek-V4-Flash-0731}"
  local overlay="${OVERLAY_REPO:-}"

  echo "=== BOOTSTRAP: staging $base -> $dest (this takes a while) ==="
  # Python API, not the CLI: `huggingface_hub.commands.huggingface_cli` is an
  # internal module path that does not exist in current versions, which is
  # exactly how the first bootstrap attempt died.
  python3 -m pip install --no-cache-dir -q huggingface_hub hf_transfer 2>&1 | tail -2
  export HF_HUB_ENABLE_HF_TRANSFER=1
  mkdir -p "$dest"

  BOOT_DEST="$dest" BOOT_BASE="$base" BOOT_OVERLAY="$overlay" python3 <<'PY'
import os, shutil, sys, traceback
from huggingface_hub import snapshot_download

dest = os.environ["BOOT_DEST"]
base = os.environ["BOOT_BASE"]
overlay = os.environ.get("BOOT_OVERLAY") or ""

try:
    print(f"--- downloading {base}", flush=True)
    snapshot_download(
        repo_id=base,
        local_dir=dest,
        max_workers=8,
        ignore_patterns=["*.pth", "original/*", "*.msgpack", "*.h5"],
    )
    print("--- base done", flush=True)
except Exception:
    traceback.print_exc()
    sys.exit(1)

if overlay:
    try:
        print(f"--- downloading overlay {overlay}", flush=True)
        tmp = os.path.join(os.path.dirname(dest), ".overlay-tmp")
        snapshot_download(repo_id=overlay, local_dir=tmp, max_workers=4)
        # Copy ONLY the patched shard + metadata over the stock tree; the
        # readme is explicit that the other 47 shards must not be duplicated.
        for name in ("model-00001-of-00048.safetensors", "lecore.json"):
            src = os.path.join(tmp, name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dest, name))
                print(f"--- applied {name}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        traceback.print_exc()
        print("!!! overlay failed; stock weights remain in place", flush=True)
PY
  if [ $? -ne 0 ]; then
    echo "!!! BOOTSTRAP FAILED downloading $base"
    return 1
  fi

  echo "=== BOOTSTRAP: done. $dest now holds: ==="
  ls -la "$dest" | head -8
  df -h "$VOLUME"
}

if ! RESOLVED="$(resolve_model_path)"; then
  echo "!!! No model tree found. MODEL_PATH='$MODEL_PATH'. Contents of $VOLUME:"
  ls -la "$VOLUME" 2>&1 || echo "  (volume not mounted — attach the network volume)"
  if [ "${BOOTSTRAP_MODEL:-0}" = "1" ]; then
    start_health_holder
    bootstrap_model
    stop_health_holder
    RESOLVED="$(resolve_model_path)" || {
      echo "!!! still no usable model tree after bootstrap"; exit 1; }
  else
    echo "!!! Set BOOTSTRAP_MODEL=1 to stage the weights onto the volume, or"
    echo "!!! set MODEL_PATH to a directory above (needs config.json + *.safetensors)."
    exit 1
  fi
fi

if [ "$RESOLVED" != "$MODEL_PATH" ]; then
  echo "=== MODEL_PATH '$MODEL_PATH' not usable; resolved to '$RESOLVED' ==="
fi
MODEL_PATH="$RESOLVED"

TP="${TENSOR_PARALLEL:-2}"
# RunPod injects PORT and its load balancer forwards traffic THERE, so PORT
# must win. Letting GATEWAY_PORT override it bound uvicorn to 8000 while the
# LB kept posting to 80, which surfaces as a 400 from RunPod's edge and looks
# like a malformed request rather than a port mismatch. GATEWAY_PORT is now
# only a fallback for running outside RunPod.
PORT="${PORT:-${GATEWAY_PORT:-8000}}"

# Log to STDOUT, not a file. Redirecting to /var/log/vllm.log hid a vLLM that
# died on startup: the container log showed a healthy-looking boot while
# telemetry read 0 bytes VRAM / 0% GPU. Prefixed so the three processes are
# distinguishable in one stream.
echo "=== vLLM serving $MODEL_PATH (TP=$TP) ==="
# --kv-cache-dtype fp8 is REQUIRED, not a tuning knob: DeepSeek-V4's
# fp8_ds_mla attention layout asserts on anything else and both workers die
# with "fp8_ds_mla layout only supports fp8 kv-cache, got auto".
# --max-model-len: the checkpoint declares 1048576, and vLLM sizes its KV
# cache against that at startup. With ~115GB left after 156-167GB of weights
# that is a needless squeeze, and this architecture never uses it — the GPU
# sees a ~2k live window and everything beyond spills to HRR. 131072 also
# matches the readme's stock-vLLM comparison baseline, keeping ours-vs-OG
# numbers apples-to-apples.
vllm serve "$MODEL_PATH" \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --enable-expert-parallel \
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-131072}" \
  ${VLLM_ENFORCE_EAGER:+--enforce-eager} \
  --port 8001 \
  2>&1 | sed -u 's/^/[vllm] /' &

# If vLLM exits, say so loudly instead of leaving a silent 204 forever.
VLLM_PID=$!
(
  while kill -0 "$VLLM_PID" 2>/dev/null; do sleep 10; done
  echo "!!! vLLM PROCESS EXITED — the gateway will never become ready"
) &

echo "=== HRR sidecar (7090) ==="
export LECORE_PATH="${LECORE_PATH:-/app/lecore}"
export PYTHONPATH="${LECORE_PATH}${PYTHONPATH:+:$PYTHONPATH}"
export HRR_DATA_DIR="${HRR_DATA_DIR:-/tmp/hrr-data}"
# Must not be smaller than MAX_JSON_BODY: the gateway would accept a spill the
# sidecar then rejects, capping real context ~8x below the advertised number.
export HRR_MAX_BODY="${HRR_MAX_BODY:-34359738368}"
cd /app/hrr-context/service
python3 server.py 2>&1 | sed -u 's/^/[hrr] /' &

echo "=== gateway on 0.0.0.0:$PORT ==="
cd /app
export HRR_BASE_URL="${HRR_BASE_URL:-http://127.0.0.1:7090}"
export HRR_SERVICE_TOKEN="${HRR_SERVICE_TOKEN:-hrr-lab-token}"
export HRR_SERVICE_SECRET="${HRR_SERVICE_SECRET:-hrr-lab-token}"
export UPSTREAM_OPENAI_BASE_URL="${UPSTREAM_OPENAI_BASE_URL:-http://127.0.0.1:8001/v1}"
export UPSTREAM_MODEL_ID="$MODEL_PATH"
export MAX_JSON_BODY="${MAX_JSON_BODY:-34359738368}"
# 128M tokens: the proven ceiling is ~134M (85M words), bounded by MAX_JSON_BODY
# rather than by recall. 8000000 undersold it 16x.
export CLIENT_CONTEXT_LENGTH="${CLIENT_CONTEXT_LENGTH:-128000000}"

# RunPod probes health on $PORT_HEALTH, which it may set to something other
# than $PORT (80 was observed). Nothing listens there, so the worker would
# never go healthy and never receive traffic — indistinguishable from a failed
# model load. Mirror the gateway's readiness-gated /ping onto that port.
if [ -n "${PORT_HEALTH:-}" ] && [ "$PORT_HEALTH" != "$PORT" ]; then
  echo "=== health mirror :$PORT_HEALTH -> 127.0.0.1:$PORT/ping ==="
  python3 - "$PORT_HEALTH" "$PORT" > /var/log/health.log 2>&1 <<'PY' &
import sys, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

HEALTH_PORT, GATEWAY_PORT = int(sys.argv[1]), int(sys.argv[2])


class Mirror(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{GATEWAY_PORT}/ping", timeout=3
            ) as r:
                code, body = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, body = e.code, e.read()
        except Exception:
            # Gateway not up yet: report loading, never a false healthy.
            code, body = 503, b'{"status":"loading","ready":false}'
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


HTTPServer(("0.0.0.0", HEALTH_PORT), Mirror).serve_forever()
PY
fi

echo "=== gateway on 0.0.0.0:$PORT ==="
exec uvicorn app:app --host 0.0.0.0 --port "$PORT" --log-level info
