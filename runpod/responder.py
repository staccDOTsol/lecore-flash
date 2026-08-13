"""Always-on responder + front door for the scale-to-0 gateway.

Tiny stateless HTTP service that answers the model listing and health/root
INSTANTLY (no Flash, no HRR) so OpenRouter can discover and health-check the
model without waking the scale-to-0 inference worker. CPU-only, runs forever
(idleTimeout=0 / minWorkers=1).

Everything it does NOT answer locally is proxied to UPSTREAM_BASE_URL (the
GPU endpoint running vLLM + gateway + HRR), so clients get ONE base URL:
cheap metadata is served here, chat wakes the GPU. Bodies and responses are
streamed, never buffered — a 512MB spill prompt must not land in this
worker's RAM.

Keep context_length in sync with the gateway's CLIENT_CONTEXT_LENGTH.
"""
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

app = FastAPI(title="lecore responder")

DEFAULT_MODEL = os.environ.get("MODEL_ID", "deepseek-v4-flash")
CTX = int(os.environ.get("CLIENT_CONTEXT_LENGTH") or "8000000")

# The GPU endpoint, e.g. https://<id>.api.runpod.ai — unset means metadata-only.
UPSTREAM_BASE_URL = (os.environ.get("UPSTREAM_BASE_URL") or "").rstrip("/")
# A cold GPU worker loads 156GB off the network volume; hold the request open
# rather than failing the client while it boots.
WAKE_TIMEOUT = float(os.environ.get("WAKE_TIMEOUT") or "900")
CONNECT_TIMEOUT = float(os.environ.get("CONNECT_TIMEOUT") or "30")
# RunPod's load balancer gates the GPU endpoint with a RunPod API key in
# Authorization, so that header is not ours to pass through. When set, it goes
# in Authorization and the gateway's own key travels in X-Client-Authorization
# (GATEWAY_API_KEY, else whatever the caller sent). Unset = pass through.
UPSTREAM_API_KEY = os.environ.get("UPSTREAM_API_KEY") or ""
GATEWAY_API_KEY = os.environ.get("GATEWAY_API_KEY") or ""

# Hop-by-hop headers must not be forwarded (RFC 7230 6.1).
_DROP_HEADERS = {
    "host",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
}

CLIENT: httpx.AsyncClient | None = None


@app.get("/")
@app.get("/v1")
async def root():
    return {"ok": True, "service": "lecore", "model": DEFAULT_MODEL}


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": DEFAULT_MODEL,
                "object": "model",
                "created": 1710000000,
                "owned_by": "lecore",
                "context_length": CTX,
                "max_model_len": CTX,
                "architecture": {
                    "modality": "text->text",
                    "instruct_type": "deepseek",
                },
                "top_provider": {
                    "context_length": CTX,
                    "max_completion_tokens": 8192,
                    "is_moderated": False,
                },
            }
        ],
    }


@app.get("/healthz")
async def healthz():
    return JSONResponse({"ok": True})


@app.get("/ping")
async def ping():
    # RunPod load-balancer health probe. Stateless service — ready at boot.
    # Deliberately local: this endpoint is healthy even when the GPU endpoint
    # is scaled to zero, which is the normal resting state.
    return JSONResponse({"status": "ok", "ready": True})


@app.on_event("startup")
async def _open_client() -> None:
    global CLIENT
    CLIENT = httpx.AsyncClient(
        timeout=httpx.Timeout(WAKE_TIMEOUT, connect=CONNECT_TIMEOUT, write=WAKE_TIMEOUT),
        follow_redirects=False,
    )


@app.on_event("shutdown")
async def _close_client() -> None:
    global CLIENT
    if CLIENT is not None:
        await CLIENT.aclose()
        CLIENT = None


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
async def proxy(path: str, request: Request):
    """Forward anything not answered locally to the GPU endpoint.

    Registered last so the explicit routes above win. Request and response
    bodies are streamed, so a 512MB spill prompt passes through without being
    held in memory.
    """
    if not UPSTREAM_BASE_URL:
        return JSONResponse(
            {
                "error": {
                    "message": "Inference upstream not configured (UPSTREAM_BASE_URL).",
                    "type": "server_error",
                    "code": "upstream_unconfigured",
                }
            },
            status_code=503,
        )
    if CLIENT is None:  # pragma: no cover - startup hook always runs first
        return JSONResponse({"error": {"message": "proxy not ready"}}, status_code=503)

    url = f"{UPSTREAM_BASE_URL}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP_HEADERS}
    if UPSTREAM_API_KEY:
        client_auth = GATEWAY_API_KEY and f"Bearer {GATEWAY_API_KEY}"
        client_auth = client_auth or request.headers.get("authorization", "")
        if client_auth:
            headers["X-Client-Authorization"] = client_auth
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"

    upstream_req = CLIENT.build_request(
        request.method, url, headers=headers, content=request.stream()
    )
    try:
        upstream = await CLIENT.send(upstream_req, stream=True)
    except httpx.TimeoutException:
        return JSONResponse(
            {
                "error": {
                    "message": "Inference worker did not become ready in time.",
                    "type": "server_error",
                    "code": "upstream_timeout",
                }
            },
            status_code=504,
        )
    except httpx.HTTPError:
        return JSONResponse(
            {
                "error": {
                    "message": "Inference upstream unreachable.",
                    "type": "server_error",
                    "code": "upstream_unreachable",
                }
            },
            status_code=502,
        )

    out_headers = {
        k: v for k, v in upstream.headers.items() if k.lower() not in _DROP_HEADERS
    }
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers=out_headers,
        background=BackgroundTask(upstream.aclose),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
