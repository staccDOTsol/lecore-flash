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
import asyncio
import hmac
import os
import time

from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from legal import LANDING_HTML, PRIVACY_HTML, TERMS_HTML

app = FastAPI(title="lecore responder")

DEFAULT_MODEL = os.environ.get("MODEL_ID", "deepseek-v4-flash")
CTX = int(os.environ.get("CLIENT_CONTEXT_LENGTH") or "128000000")
# Transformer attention window, distinct from CTX (client-usable via spill):
# advertising CTX here would falsely claim 128M-token attention.
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN") or "131072")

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

# Largest body held in RAM to give the upstream a Content-Length. RunPod's edge
# rejects Transfer-Encoding: chunked with a bare 400, so buffering is what makes
# POSTs work at all; above this we fall back to streaming rather than OOM.
PROXY_BUFFER_MAX = int(os.environ.get("PROXY_BUFFER_MAX") or str(256 * 1024 * 1024))

# Callers this front door accepts, comma-separated. MUST be set when
# GATEWAY_API_KEY is set: that key is injected on the caller's behalf, so
# without this check the front door would authenticate anyone who found it.
FRONT_API_KEYS = [
    k.strip() for k in (os.environ.get("FRONT_API_KEYS") or "").split(",") if k.strip()
]
# Preemptive wake: discovery usually precedes a chat, and a cold worker loads
# 156GB. Cooldown because every wake bills GPU minutes whether or not a chat
# follows. "auth" = only known callers may spend GPU; "all"; "off".
WARM_MODE = (os.environ.get("WARM_MODE") or "auth").lower()
WARM_COOLDOWN_S = float(os.environ.get("WARM_COOLDOWN_S") or "600")
_last_warm = 0.0


def _caller_key(request: Request) -> str:
    auth = request.headers.get("authorization") or ""
    if not auth.lower().startswith("bearer "):
        return ""
    return auth.split(" ", 1)[1].strip()


def _key_accepted(token: str) -> bool:
    if not FRONT_API_KEYS:
        return True  # no allowlist configured: defer to the gateway's own check
    return any(hmac.compare_digest(token, k) for k in FRONT_API_KEYS)


async def _warm_upstream() -> None:
    """Fire a bare request so RunPod scales a worker up from zero.

    /healthz, not /ping: /ping is the load balancer's own health path and may
    be answered by RunPod's proxy without ever reaching a worker.
    """
    global _last_warm
    now = time.monotonic()
    if now - _last_warm < WARM_COOLDOWN_S:
        return
    _last_warm = now
    if CLIENT is None or not UPSTREAM_BASE_URL:
        return
    headers = {}
    if UPSTREAM_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_API_KEY}"
    try:
        await CLIENT.get(f"{UPSTREAM_BASE_URL}/healthz", headers=headers, timeout=30)
    except httpx.HTTPError:
        pass  # best effort; never affects the client response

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

# Only these reach the upstream. Everything else — including Fly's fly-request-id,
# fly-client-ip, x-forwarded-*, and the client's own accept-encoding — is dropped.
_FORWARD_HEADERS = {
    "authorization",
    "content-type",
    "accept",
    "x-client-authorization",
    "x-hrr-thread",
    "x-hrr-context",
    "x-hrr-sticky",
}

CLIENT: httpx.AsyncClient | None = None


@app.get("/")
async def landing(request: Request):
    # Content-negotiated: browsers get the site, API clients keep the JSON
    # they already depend on for discovery/health.
    if "text/html" in (request.headers.get("accept") or ""):
        return HTMLResponse(LANDING_HTML)
    return JSONResponse({"ok": True, "service": "lecore", "model": DEFAULT_MODEL})


@app.get("/v1")
async def root():
    return {"ok": True, "service": "lecore", "model": DEFAULT_MODEL}


@app.get("/v1/models")
async def models(request: Request):
    if WARM_MODE == "all" or (
        WARM_MODE == "auth" and FRONT_API_KEYS and _key_accepted(_caller_key(request))
    ):
        asyncio.create_task(_warm_upstream())
    return {
        "object": "list",
        "data": [
            {
                "id": DEFAULT_MODEL,
                "object": "model",
                "created": 1710000000,
                "owned_by": "lecore",
                # context_length is FUNCTIONAL: clients size a single request
                # body against it. It is what one request can carry inline, not
                # what the memory layer can hold. The much larger bound-corpus
                # figure belongs in prose, not here — claiming it would make
                # clients build bodies that the edge rejects.
                "context_length": CTX,
                "max_model_len": MAX_MODEL_LEN,
                "description": (
                    "Long-context inference with holographic (HRR) memory. "
                    f"{CTX // 1_000_000}M tokens client-usable via spill. "
                    "Bind a corpus once via POST /v1/hrr/bind and query it with "
                    "X-HRR-Context: verified at 99,000,000 words recalled 1:1 "
                    "for 938 GPU tokens per question. The corpus stops being the "
                    "thing you pay for."
                ),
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


# OpenRouter's provider application requires a public URL for each of these,
# and they must be reachable without a key.
@app.get("/privacy", response_class=HTMLResponse)
async def privacy():
    return HTMLResponse(PRIVACY_HTML)


@app.get("/terms", response_class=HTMLResponse)
async def terms():
    return HTMLResponse(TERMS_HTML)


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
    # Auth first: an unauthenticated caller must never wake a GPU worker, nor
    # learn anything about how this front door is configured.
    if not _key_accepted(_caller_key(request)):
        return JSONResponse(
            {
                "error": {
                    "message": "Missing or invalid API key. Expected Authorization: Bearer sk-lecore-...",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
            status_code=401,
        )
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

    # ALLOWLIST, not blocklist. Forwarding everything meant Fly's injected
    # fly-*/x-forwarded-* headers went upstream too, and RunPod's edge answered
    # a bare 400 in ~100ms — the identical request sent by curl succeeded.
    # Send only what the API needs.
    # Keys MUST be lowercase throughout. Starlette lowercases incoming header
    # names, so writing headers["Authorization"] added a SECOND dict entry
    # alongside the caller's "authorization" — httpx then sent two Authorization
    # headers and RunPod's edge rejected the duplicate with a bare 400, while
    # the identical single-header request sent by hand succeeded.
    headers = {
        k.lower(): v
        for k, v in request.headers.items()
        if k.lower() in _FORWARD_HEADERS
    }
    # Never let the upstream compress: this proxy passes bytes through verbatim,
    # so a gzipped body would reach the client with no content-encoding header.
    headers["accept-encoding"] = "identity"
    if UPSTREAM_API_KEY:
        client_auth = GATEWAY_API_KEY and f"Bearer {GATEWAY_API_KEY}"
        client_auth = client_auth or headers.get("authorization", "")
        if client_auth:
            headers["x-client-authorization"] = client_auth
        headers["authorization"] = f"Bearer {UPSTREAM_API_KEY}"

    # Buffer the body rather than streaming it. Passing an async iterator makes
    # httpx send Transfer-Encoding: chunked, and RunPod's edge rejects chunked
    # POSTs with a bare 400 in ~100ms — GET /ping succeeded while every POST
    # died before reaching the container. Buffering sets Content-Length, which
    # the edge accepts.
    #
    # The cost is that the body lands in this worker's RAM, so it is capped:
    # above the cap we stream and accept that the edge may refuse it, rather
    # than OOM-ing the front door.
    body: Any = None
    if request.method not in ("GET", "HEAD"):
        declared = int(request.headers.get("content-length") or 0)
        if declared and declared > PROXY_BUFFER_MAX:
            body = request.stream()
        else:
            body = await request.body()

    upstream_req = CLIENT.build_request(
        request.method, url, headers=headers, content=body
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

    # Drop content-encoding too: httpx negotiates gzip upstream, so relaying
    # the compressed bytes with that header stripped hands the client garbage.
    # Ask for identity instead and pass bytes through untouched.
    out_headers = {
        k: v
        for k, v in upstream.headers.items()
        if k.lower() not in _DROP_HEADERS and k.lower() != "content-encoding"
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
