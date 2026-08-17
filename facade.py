"""Always-on public door for OpenRouter: local /v1/models + proxy chat to Flash.

RunPod load-balancer workers must answer GET /ping. Completions are proxied
to UPSTREAM_OPENAI_BASE_URL (the existing Vast gateway) with
UPSTREAM_OPENAI_API_KEY so this process does not double-run HRR.
"""
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

UPSTREAM = (os.environ.get("UPSTREAM_OPENAI_BASE_URL") or "").rstrip("/")
UPSTREAM_KEY = os.environ.get("UPSTREAM_OPENAI_API_KEY") or "sk-lecore-dogfood"
DEFAULT_MODEL = os.environ.get("MODEL_ID", "deepseek-v4-flash")
CTX = int(os.environ.get("CLIENT_CONTEXT_LENGTH") or "8000000")
# What ATTENTION actually sees in one forward pass — NOT the same number as CTX.
# CTX is the client-usable ceiling reached via spill / POST /v1/hrr/bind; this is
# the transformer's real window. Reporting CTX for both told every SDK it could
# size a single forward pass at 128M tokens, which fails, and it contradicted our
# own model card — the card carefully separates the two and the API did not.
# Kept in sync with responder.py, which already had this right.
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN") or "131072")

app = FastAPI(title="lecore facade")
HTTP = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))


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
                "max_model_len": MAX_MODEL_LEN,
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
    return JSONResponse({"status": "ok", "ready": True})


async def _proxy(request: Request, path: str) -> Response:
    if not UPSTREAM:
        return JSONResponse(
            {
                "error": {
                    "message": "UPSTREAM_OPENAI_BASE_URL unset",
                    "type": "server_error",
                    "code": "flash_unavailable",
                }
            },
            status_code=503,
        )
    url = f"{UPSTREAM}{path}"
    headers = {
        "authorization": f"Bearer {UPSTREAM_KEY}",
        "content-type": request.headers.get("content-type") or "application/json",
    }
    body = await request.body()
    stream = False
    if body:
        try:
            import json

            stream = bool(json.loads(body).get("stream"))
        except Exception:
            stream = False
    if stream:
        upstream = HTTP.stream("POST", url, headers=headers, content=body)
        uresp = await upstream.__aenter__()

        async def gen():
            try:
                async for chunk in uresp.aiter_bytes():
                    yield chunk
            finally:
                await upstream.__aexit__(None, None, None)

        return StreamingResponse(
            gen(),
            status_code=uresp.status_code,
            media_type=uresp.headers.get("content-type") or "text/event-stream",
        )
    r = await HTTP.post(url, headers=headers, content=body)
    return Response(
        content=r.content,
        status_code=r.status_code,
        media_type=r.headers.get("content-type") or "application/json",
    )


@app.post("/v1/chat/completions")
async def chat(request: Request):
    return await _proxy(request, "/chat/completions")


@app.post("/v1/completions")
async def completions(request: Request):
    return await _proxy(request, "/completions")


@app.post("/v1/responses")
async def responses(request: Request):
    return await _proxy(request, "/responses")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
