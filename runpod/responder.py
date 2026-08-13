"""Always-on responder for /v1 and /v1/models.

Tiny stateless HTTP service that answers the model listing and health/root
INSTANTLY (no Flash, no HRR) so OpenRouter can discover and health-check the
model without waking the scale-to-0 inference worker. CPU-only, runs forever
(idleTimeout=0 / minWorkers=1).

Keep context_length in sync with the gateway's CLIENT_CONTEXT_LENGTH.
"""
import os

from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI(title="lecore responder")

DEFAULT_MODEL = os.environ.get("MODEL_ID", "deepseek-v4-flash")
CTX = int(os.environ.get("CLIENT_CONTEXT_LENGTH") or "8000000")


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
    return JSONResponse({"status": "ok", "ready": True})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
