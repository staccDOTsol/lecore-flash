"""Lecore dogfood API Gateway — OpenAI drop-in + HRR attach façade.

Frozen product:
- Differentiator = external HRR attach. NO Vast sell. Do not default to Vast :8000.
- Chat requires Flash upstream (UPSTREAM_OPENAI_BASE_URL). Unset/empty → 503
  flash_unavailable. Never stub completions as the user-facing answer.
- Gateway NEVER invents context_id (mint-only-on-bind-omit, HRR mints).
- Default chat path = auto-sticky: mint/lookup ctx from (tenant, key, thread), attach
  then proxy. Explicit X-HRR-Context / body context_id still wins.
- Fail-closed attach: if HRR_BASE_URL unset or HRR 404/403/503, OpenAI error; never
  forward context_id to a dumb LLM. No in-process HRR fallback store.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Depends, FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

DIR = Path(__file__).resolve().parent
KEYS_PATH = Path(os.environ.get("GATEWAY_KEYS_PATH", str(DIR / "dogfood-keys.json")))
USAGE_JSONL = Path(os.environ.get("GATEWAY_USAGE_JSONL", str(DIR / "usage_events.jsonl")))
STICKY_PATH = Path(os.environ.get("GATEWAY_STICKY_PATH", str(DIR / "sticky.json")))

HRR_BASE_URL = (os.environ.get("HRR_BASE_URL") or "").rstrip("/")
HRR_SERVICE_SECRET = os.environ.get("HRR_SERVICE_TOKEN") or os.environ.get("HRR_SERVICE_SECRET") or ""
HRR_SERVICE_HEADER = os.environ.get("HRR_SERVICE_HEADER") or "X-HRR-Service-Token"
UPSTREAM_OPENAI_BASE_URL = (os.environ.get("UPSTREAM_OPENAI_BASE_URL") or "").rstrip("/")
UPSTREAM_OPENAI_API_KEY = os.environ.get("UPSTREAM_OPENAI_API_KEY") or ""
UPSTREAM_MODEL_ID = os.environ.get("UPSTREAM_MODEL_ID") or "/workspace/models/DeepSeek-V4-Flash-0731-serve"

DEFAULT_MODEL = "deepseek-v4-flash"
BUDGET_TOKENS_DEFAULT = 1024
RECALL_TOP_K_DEFAULT = 8
RECALL_TOP_K_MAX = 32
DOGFOOD_TENANT = "ten_dogfood"
DOGFOOD_KEY = "sk-lecore-dogfood"
DOGFOOD_KEY_ID = "key_dogfood"

ATTACH_TIMEOUT = 10.0
POWER_TIMEOUT = float(os.environ.get("POWER_TIMEOUT") or "60")
MAX_JSON_BODY = int(os.environ.get("MAX_JSON_BODY") or str(32 * 1024 * 1024 * 1024))  # 32GiB

HEALTH_TIMEOUT = 2.0
UPSTREAM_TIMEOUT = 120.0
# Flash attention window, in lock-step with vLLM's --max-model-len
# (start-runpod.sh serves 131072). The gateway spills only what exceeds THIS.
FLASH_MAX_MODEL_LEN = int(os.environ.get("FLASH_MAX_MODEL_LEN") or "131072")
KV_LIVE_TOKENS = int(os.environ.get("KV_LIVE_TOKENS") or "4096")
KV_SPILL_BIND_TIMEOUT = float(os.environ.get("KV_SPILL_BIND_TIMEOUT") or "300")
KV_SPILL_CHUNK_CHARS = int(os.environ.get("KV_SPILL_CHUNK_CHARS") or "100000")
KV_LIVE_ASK_TOKENS = int(os.environ.get("KV_LIVE_ASK_TOKENS") or "512")
# Extra small bind item: query-window of overflow so 1024-token attach can
# keep a mid-chunk needle. Do not shrink KV_SPILL_CHUNK_CHARS for throughput.
KV_SPILL_QUERY_WINDOW_CHARS = int(os.environ.get("KV_SPILL_QUERY_WINDOW_CHARS") or "3000")
# History compaction: keep this many tokens of recent turns as a live,
# role-preserving window; older turns spill to HRR role-marked.
COMPACT_LIVE_TOKENS = int(os.environ.get("COMPACT_LIVE_TOKENS") or "2048")

INTERNAL_HOST_RE = re.compile(
    r"https?://[^\s]+|127\.0\.0\.1:\d+|localhost:\d+|0\.0\.0\.0:\d+",
    re.I,
)

# sha256(plaintext key) -> {tenant_id, key_id, status}
KEY_MAP: dict[str, dict[str, str]] = {}
USAGE_EVENTS: list[dict[str, Any]] = []
HTTP: Optional[httpx.AsyncClient] = None


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        err_type: str = "invalid_request_error",
        param: Optional[str] = None,
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = sanitize(message)
        self.err_type = err_type
        self.param = param
        self.code = code

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.err_type,
                "param": self.param,
                "code": self.code,
            }
        }


def sanitize(msg: str) -> str:
    return INTERNAL_HOST_RE.sub("[internal]", str(msg))


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_env_keys() -> int:
    """Register keys from GATEWAY_API_KEYS (comma-separated).

    Serverless workers have no shell and the keys file would have to live on a
    network volume; an env var can be a RunPod Secret instead. Env keys are
    additive to the file and are what keeps the public DOGFOOD_KEY from being
    the only way in.
    """
    raw = os.environ.get("GATEWAY_API_KEYS") or ""
    added = 0
    for item in raw.split(","):
        token = item.strip()
        if not token:
            continue
        KEY_MAP[_hash_key(token)] = {
            "tenant_id": os.environ.get("GATEWAY_TENANT_ID") or DOGFOOD_TENANT,
            "key_id": f"key_{_hash_key(token)[:8]}",
            "status": "active",
        }
        added += 1
    return added


def ensure_keys() -> None:
    KEY_MAP.clear()
    env_keys = _load_env_keys()
    if env_keys:
        print(f"Loaded {env_keys} key(s) from GATEWAY_API_KEYS", flush=True)
        # Do not mint the public dogfood key file when real keys were supplied.
        if not KEYS_PATH.exists():
            return
    if not KEYS_PATH.exists():
        payload = {
            "keys": [
                {
                    "tenant_id": DOGFOOD_TENANT,
                    "key_id": DOGFOOD_KEY_ID,
                    "key": DOGFOOD_KEY,
                    "status": "active",
                }
            ]
        }
        KEYS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"Created {KEYS_PATH} tenant={DOGFOOD_TENANT} key={DOGFOOD_KEY}",
            flush=True,
        )
    data = json.loads(KEYS_PATH.read_text(encoding="utf-8"))
    for row in data.get("keys") or []:
        raw = row.get("key") or ""
        if not raw:
            continue
        kid = row.get("key_id")
        if not kid:
            kid = DOGFOOD_KEY_ID if raw == DOGFOOD_KEY else f"key_{_hash_key(raw)[:8]}"
        KEY_MAP[_hash_key(raw)] = {
            "tenant_id": row.get("tenant_id") or DOGFOOD_TENANT,
            "key_id": kid,
            "status": row.get("status") or "active",
        }


def content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                parts.append(str(p.get("text") or ""))
        return " ".join(parts)
    return str(content)


def estimate_tokens(text: str) -> int:
    if not text or not str(text).strip():
        return 0
    return max(1, len(str(text).split()))


def estimate_messages_tokens(messages: list[Any]) -> int:
    chunks = []
    for m in messages or []:
        if isinstance(m, dict):
            chunks.append(content_text(m.get("content")))
    return estimate_tokens("\n".join(chunks))


def conservative_messages_tokens(messages: list[Any]) -> int:
    """Word-count undercounts tokenizer — take max(words, chars/3)."""
    words = estimate_messages_tokens(messages)
    chars = 0
    for m in messages or []:
        if isinstance(m, dict):
            chars += len(content_text(m.get("content")))
    return max(words, chars // 3)


def _chunk_text(text: str, max_chars: int) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + max_chars, n)
        if end < n:
            sp = text.rfind(" ", i, end)
            nl = text.rfind("\n", i, end)
            brk = max(sp, nl)
            if brk > i + max_chars // 2:
                end = brk
        chunk = text[i:end].strip()
        if chunk:
            chunks.append(chunk)
        i = max(end, i + 1)
        while i < n and text[i].isspace():
            i += 1
    return chunks


def _window_for_query(text: str, query: str, max_chars: int) -> str:
    """Char window centered on a distinctive query-token match; else prefix."""
    text = text or ""
    try:
        max_chars = int(max_chars)
    except (TypeError, ValueError):
        max_chars = 0
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    terms: list[str] = []
    seen: set[str] = set()
    for t in re.findall(r"[a-z0-9]+", (query or "").lower()):
        if t and t not in seen:
            seen.add(t)
            terms.append(t)
    if not terms:
        return text[:max_chars]
    low = text.lower()
    best_pos = -1
    best_count = None
    for term in terms:
        n = len(term)
        first = -1
        count = 0
        start = 0
        ln = len(low)
        while True:
            pos = low.find(term, start)
            if pos < 0:
                break
            before = pos == 0 or not low[pos - 1].isalnum()
            after = pos + n >= ln or not low[pos + n].isalnum()
            if before and after:
                count += 1
                if first < 0:
                    first = pos
            start = pos + n
        if first < 0:
            continue
        if best_count is None or count < best_count or (
            count == best_count and (best_pos < 0 or first < best_pos)
        ):
            best_count = count
            best_pos = first
    if best_pos < 0:
        return text[:max_chars]
    half = max_chars // 2
    start = best_pos - half
    end = start + max_chars
    if start < 0:
        start = 0
        end = max_chars
    if end > len(text):
        end = len(text)
        start = max(0, end - max_chars)
    return text[start:end]


def _spill_live_and_overflow(
    messages: list[Any], live_ask_max_tokens: int
) -> tuple[str, list[str]]:
    """Keep a short live user ask; overflow everything else for HRR bind."""
    last_idx = None
    last_text = ""
    for i in range(len(messages or []) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "user":
            t = content_text(m.get("content")).strip()
            if t:
                last_idx = i
                last_text = t
                break
    overflow: list[str] = []
    live_ask = last_text
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        text = content_text(m.get("content")).strip()
        if not text:
            continue
        if i == last_idx:
            words = text.split()
            cap = max(1, int(live_ask_max_tokens))
            if len(words) > cap:
                live_ask = " ".join(words[-cap:])
                prefix = " ".join(words[:-cap]).strip()
                if prefix:
                    overflow.append(prefix)
            # short last user stays live-only (not rebound here)
        else:
            overflow.append(text)
    return live_ask, overflow


def _compact_history(
    messages: list[Any], live_budget_tokens: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Role-preserving compaction for long multi-turn dumps.

    Keep a small live window of the most recent turns (whole messages, roles
    intact) and overflow older turns as role-marked text for HRR bind. A single
    oversized message, or an oversized last user turn, degrades to the
    last-ask-only spill (needle path unchanged).
    """
    msgs = [m for m in (messages or []) if isinstance(m, dict)]
    if not msgs:
        return [], []

    last_user_idx = None
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user" and content_text(msgs[i].get("content")).strip():
            last_user_idx = i
            break
    if last_user_idx is None:
        last_user_idx = len(msgs) - 1

    last_user_txt = content_text(msgs[last_user_idx].get("content")).strip()
    if len(msgs) == 1 or estimate_tokens(last_user_txt) > KV_LIVE_ASK_TOKENS:
        live_ask, overflow = _spill_live_and_overflow(msgs, KV_LIVE_ASK_TOKENS)
        if live_ask:
            return [{"role": "user", "content": live_ask}], overflow
        return [], overflow

    # Multi-turn, last turn fits: keep a role-preserving window of recent turns.
    live_window: list[dict[str, Any]] = []
    acc = 0
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        tok = estimate_tokens(content_text(m.get("content")).strip())
        if i == last_user_idx or acc + tok <= live_budget_tokens:
            live_window.insert(0, dict(m))
            acc += tok
        else:
            break

    overflow: list[str] = []
    for m in msgs[: len(msgs) - len(live_window)]:
        t = content_text(m.get("content")).strip()
        if t:
            overflow.append(f"{m.get('role', 'user')}: {t}")
    return live_window, overflow


def _should_kv_spill(est: int, max_tokens_out: int) -> bool:
    if est > KV_LIVE_TOKENS:
        return True
    if est + BUDGET_TOKENS_DEFAULT + max_tokens_out > FLASH_MAX_MODEL_LEN:
        return True
    return False


def _is_context_length_error(status: int, body: Any) -> bool:
    if status != 400:
        return False
    text = ""
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            text = str(err.get("message") or "")
        elif isinstance(err, str):
            text = err
        elif body.get("message"):
            text = str(body["message"])
        else:
            try:
                text = json.dumps(body)
            except Exception:
                text = str(body)
    elif isinstance(body, str):
        text = body
    low = text.lower()
    needles = (
        "context length",
        "max_model_len",
        "maximum context",
        "max context",
        "context_length",
        "too many tokens",
        "prompt is too long",
        "exceeds the model's",
        "exceeds model",
    )
    return any(s in low for s in needles)


def merge_messages(client: list[Any], inject: list[Any]) -> list[Any]:
    """System-anchored prefix. v1 inject is system-only. Never drop client system."""
    client_msgs = list(client or [])
    inject_sys = []
    for m in inject or []:
        if isinstance(m, dict) and m.get("role") == "system":
            inject_sys.append({"role": "system", "content": m.get("content", "")})
    i = 0
    while (
        i < len(client_msgs)
        and isinstance(client_msgs[i], dict)
        and client_msgs[i].get("role") == "system"
    ):
        i += 1
    return client_msgs[:i] + inject_sys + client_msgs[i:]


def resolve_context_id(header_val: Optional[str], body_val: Any) -> Optional[str]:
    header = (header_val or "").strip() or None
    body = None
    if isinstance(body_val, str):
        body = body_val.strip() or None
    elif body_val is not None:
        body = str(body_val).strip() or None
    if header and body and header != body:
        raise GatewayError(
            400,
            "Conflicting context_id: X-HRR-Context header and body differ",
            "invalid_request_error",
            param="context_id",
            code="context_conflict",
        )
    return header or body


def last_user_text(messages: list[Any]) -> str:
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            t = content_text(m.get("content")).strip()
            if t:
                return t
    return ""


def sticky_map_key(tenant_id: str, key_id: str, thread: str) -> str:
    return f"{tenant_id}|{key_id}|{thread}"


def _sticky_thread(x_hrr_thread: Optional[str], body: dict[str, Any]) -> Optional[str]:
    """Sticky scope: a chat (X-HRR-Thread header) or a user (body.user).
    No default thread — absent both, auto-sticky is off (stateless turn)."""
    if x_hrr_thread and x_hrr_thread.strip():
        return x_hrr_thread.strip()
    u = body.get("user") if isinstance(body, dict) else None
    if isinstance(u, str) and u.strip():
        return "user:" + u.strip()
    return None


def load_sticky() -> dict[str, str]:
    if not STICKY_PATH.exists():
        return {}
    try:
        data = json.loads(STICKY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in data.items():
        if isinstance(k, str) and isinstance(v, str) and v.strip():
            out[k] = v.strip()
    return out


def save_sticky(mapping: dict[str, str]) -> None:
    STICKY_PATH.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")


def auto_sticky_enabled(header_val: Optional[str]) -> bool:
    hv = (header_val or "").strip().lower()
    if hv in ("off", "0", "false", "no"):
        return False
    env = (os.environ.get("GATEWAY_AUTO_STICKY") or "1").strip().lower()
    return env not in ("0", "false", "off", "no")


def _bound_count(data: dict[str, Any], fallback: int) -> int:
    bound = data.get("bound")
    if bound is None:
        bound = len(data.get("item_ids") or [])
    try:
        n = int(bound)
    except (TypeError, ValueError):
        n = fallback
    return max(0, n)


async def hrr_bind_items(
    tenant_id: str,
    items: list[dict[str, Any]],
    context_id: Optional[str] = None,
    mode: str = "append",
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    internal: dict[str, Any] = {
        "tenant_id": tenant_id,
        "items": items,
        "mode": mode,
    }
    if context_id:
        internal["context_id"] = context_id
    return await hrr_post(
        "/internal/v1/hrr/bind",
        internal,
        timeout=POWER_TIMEOUT if timeout is None else timeout,
    )


async def hrr_bind_items_spill(
    tenant_id: str,
    texts: list[str],
    context_id: Optional[str] = None,
    query: Optional[str] = None,
) -> tuple[Optional[str], int]:
    """Chunk + bind overflow. Retry smaller chunks if HRR rejects / times out."""
    chunk_size = max(1024, KV_SPILL_CHUNK_CHARS)
    last_err: Optional[Exception] = None
    for attempt in range(4):
        items: list[dict[str, Any]] = []
        for t in texts:
            for c in _chunk_text(t, chunk_size):
                items.append({"text": c})
        if query:
            win_chars = max(2000, min(3500, KV_SPILL_QUERY_WINDOW_CHARS))
            # One extra small high-IDF item around live-ask tokens so attach
            # (1024 tok) can keep a mid-100k-chunk needle. Keep 100k chunks.
            best_win = ""
            for t in texts:
                w = _window_for_query(t, query, win_chars)
                if w and (not best_win or len(t) > win_chars):
                    # Prefer a window taken from a long overflow blob (likely
                    # centered on a rare ask token) over a short prefix copy.
                    if len(t) > win_chars and w != t[: len(w)]:
                        best_win = w
                        break
                    if not best_win:
                        best_win = w
            if not best_win and texts:
                best_win = _window_for_query("\n".join(texts), query, win_chars)
            if best_win:
                items.append(
                    {
                        "text": best_win,
                        "metadata": {"kind": "kv_spill_query_window"},
                    }
                )
        if not items:
            return context_id, 0
        cid = context_id
        bound_total = 0
        batch_n = 64 if attempt == 0 else max(8, 64 // (attempt + 1))
        try:
            for i in range(0, len(items), batch_n):
                batch = items[i : i + batch_n]
                data = await hrr_bind_items(
                    tenant_id,
                    batch,
                    context_id=cid,
                    mode="append",
                    timeout=KV_SPILL_BIND_TIMEOUT,
                )
                new_cid = data.get("context_id")
                if isinstance(new_cid, str) and new_cid.strip():
                    cid = new_cid.strip()
                bound_total += _bound_count(data, len(batch))
            return cid, bound_total
        except GatewayError as e:
            last_err = e
            retryable = e.status in (400, 413, 503) or "unavail" in (e.message or "").lower()
            if retryable and chunk_size > 1024:
                chunk_size = max(1024, chunk_size // 2)
                print(
                    f"WARN: spill bind failed status={e.status} {e.message}; "
                    f"retry chunk_chars={chunk_size}",
                    flush=True,
                )
                continue
            raise
    if last_err:
        raise last_err
    return context_id, 0


def _salient_assistant(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 20:
        return False
    low = t.lower()
    if t.startswith("[hrr") or "hrr attached" in low:
        return False
    if low.startswith("hrr external context"):
        return False
    return True


async def sticky_bind_after(
    *,
    tenant_id: str,
    context_id: str,
    last_user: str,
    assistant: str,
    bind_user: bool,
) -> int:
    items: list[dict[str, Any]] = []
    if bind_user and last_user:
        items.append({"text": last_user})
    asst = (assistant or "").strip()
    if _salient_assistant(asst):
        items.append({"text": asst})
    if not items:
        return 0
    try:
        data = await hrr_bind_items(
            tenant_id, items, context_id=context_id, mode="append",
        )
        return _bound_count(data, len(items))
    except GatewayError as e:
        print(f"WARN: sticky bind-after failed: {e.message}", flush=True)
        return 0
    except Exception as e:
        print(f"WARN: sticky bind-after failed: {e}", flush=True)
        return 0


def emit_usage(event: dict[str, Any]) -> None:
    event = dict(event)
    event.setdefault("id", f"ue_{uuid.uuid4().hex[:16]}")
    event.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    USAGE_EVENTS.append(event)
    try:
        with USAGE_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _hrr_configured() -> bool:
    return bool(HRR_BASE_URL)


def _require_hrr() -> None:
    if not _hrr_configured():
        raise GatewayError(
            503,
            "HRR Context is not configured (set HRR_BASE_URL)",
            "server_error",
            code="hrr_unconfigured",
        )


def _hrr_headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if HRR_SERVICE_SECRET:
        h[HRR_SERVICE_HEADER] = HRR_SERVICE_SECRET
    return h


def _extract_hrr_message(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
        if payload.get("message"):
            return str(payload["message"])
        if payload.get("detail"):
            d = payload["detail"]
            if isinstance(d, str):
                return d
    return fallback


def map_hrr_status(status: int, payload: Any) -> GatewayError:
    msg = _extract_hrr_message(payload, "HRR Context error")
    if status == 404:
        return GatewayError(
            404, msg or "Context not found", "invalid_request_error",
            param="context_id", code="context_not_found",
        )
    if status == 403:
        return GatewayError(
            403, msg or "Context forbidden", "invalid_request_error",
            param="context_id", code="context_forbidden",
        )
    if status == 400:
        return GatewayError(
            400, msg or "Invalid HRR request", "invalid_request_error",
            param="context_id",
        )
    if status == 401:
        return GatewayError(
            503, "HRR Context unavailable", "server_error", code="hrr_unavailable",
        )
    if status in (502, 503, 504):
        return GatewayError(
            503, "HRR Context unavailable", "server_error", code="hrr_unavailable",
        )
    return GatewayError(502, "HRR Context error", "server_error", code="hrr_error")


async def hrr_post(path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    _require_hrr()
    assert HTTP is not None
    url = f"{HRR_BASE_URL}{path}"
    try:
        r = await HTTP.post(url, json=payload, headers=_hrr_headers(), timeout=timeout)
    except httpx.TimeoutException:
        raise GatewayError(
            503, "HRR Context unavailable", "server_error", code="hrr_unavailable",
        ) from None
    except httpx.HTTPError:
        raise GatewayError(
            503, "HRR Context unavailable", "server_error", code="hrr_unavailable",
        ) from None
    try:
        body = r.json()
    except Exception:
        body = None
    if r.status_code >= 400:
        raise map_hrr_status(r.status_code, body)
    if not isinstance(body, dict):
        raise GatewayError(502, "HRR Context error", "server_error", code="hrr_error")
    return body


def require_tenant(
    authorization: Optional[str] = Header(default=None),
    x_client_authorization: Optional[str] = Header(default=None),
) -> dict[str, str]:
    # Behind RunPod's load balancer, Authorization carries the RunPod API key
    # (the LB rejects the request without it), so the front door forwards the
    # caller's gateway key in X-Client-Authorization. Prefer it when present.
    if x_client_authorization:
        authorization = x_client_authorization
    if not authorization or not authorization.lower().startswith("bearer "):
        raise GatewayError(
            401,
            "Missing API key. Expected Authorization: Bearer sk-lecore-...",
            "invalid_request_error",
            code="invalid_api_key",
        )
    token = authorization.split(" ", 1)[1].strip()
    rec = KEY_MAP.get(_hash_key(token))
    if not rec or rec.get("status") != "active":
        raise GatewayError(
            401,
            "Invalid API key",
            "invalid_request_error",
            code="invalid_api_key",
        )
    return rec


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HTTP
    ensure_keys()
    HTTP = httpx.AsyncClient()
    yield
    await HTTP.aclose()
    HTTP = None


app = FastAPI(title="Lecore API Gateway (dogfood)", lifespan=lifespan)
v1 = APIRouter(prefix="/v1")


@app.exception_handler(GatewayError)
async def _gw_err(_request: Request, exc: GatewayError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=exc.body())


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    configured = _hrr_configured()
    reachable = False
    if configured and HTTP is not None:
        for path in ("/health", "/healthz", ""):
            try:
                await HTTP.get(
                    f"{HRR_BASE_URL}{path}",
                    headers=_hrr_headers(),
                    timeout=HEALTH_TIMEOUT,
                )
                reachable = True
                break
            except httpx.HTTPError:
                continue
    hrr: dict[str, Any] = {"configured": configured, "reachable": reachable}
    # Fail-closed: never report in-memory backend.
    if configured:
        hrr["backend"] = "remote"
    out: dict[str, Any] = {"ok": True, "hrr": hrr}
    if configured:
        out["backend"] = "remote"
    return out


# --- RunPod load-balancer health probe -------------------------------------
# LB endpoints route traffic only to workers whose /ping returns 200.
# 204 = still initializing (cold start); anything else = unhealthy and the
# worker is yanked from the pool. uvicorn is up seconds after boot but vLLM
# may still be pulling a 156GB model, so an unconditional 200 hands requests
# to a worker that can only 502. Stay 204 until the upstream answers once,
# then latch (the model does not unload). PING_ALWAYS_OK=1 reports ready
# from boot.
_UPSTREAM_READY = False
PING_ALWAYS_OK = (os.environ.get("PING_ALWAYS_OK") or "").strip().lower() in (
    "1",
    "true",
    "yes",
)


async def _upstream_ready() -> bool:
    global _UPSTREAM_READY
    if _UPSTREAM_READY:
        return True
    if not UPSTREAM_OPENAI_BASE_URL or HTTP is None:
        return False
    base = UPSTREAM_OPENAI_BASE_URL.rstrip("/")
    root = base[: -len("/v1")] if base.endswith("/v1") else base
    for url in (f"{root}/health", f"{base}/models"):
        try:
            r = await HTTP.get(url, timeout=HEALTH_TIMEOUT)
        except httpx.HTTPError:
            continue
        if r.status_code < 500:
            _UPSTREAM_READY = True
            return True
    return False


@app.get("/ping")
async def ping() -> Response:
    # 204 MUST carry no body (RFC 9110 15.3.5). Returning JSON with a 204 makes
    # uvicorn declare Content-Length: 0 and then overflow it —
    # "RuntimeError: Response content longer than Content-Length" on every
    # health probe, so RunPod never sees a clean response and the worker never
    # goes healthy. Bodyless Response for 204; JSON only on 200.
    try:
        ready = PING_ALWAYS_OK or await _upstream_ready()
    except Exception:
        # A probe must never 500: an unhandled error here reads as "unhealthy"
        # rather than "still loading" and gets the worker recycled mid-load.
        ready = False
    if ready:
        return JSONResponse({"status": "ok", "ready": True})
    return Response(status_code=204)


@v1.get("/models")
async def list_models(_tenant: dict[str, str] = Depends(require_tenant)) -> dict[str, Any]:
    # Always the public alias. Never proxy raw vLLM ids to clients.
    # CLIENT_CONTEXT_LENGTH is what Cursor/OpenRouter meter against. Spill
    # happens after they send. GPU max_model_len stays FLASH_MAX_MODEL_LEN.
    ctx = int(os.environ.get("CLIENT_CONTEXT_LENGTH") or "128000000")
    return {
        "object": "list",
        "data": [
            {
                "id": DEFAULT_MODEL,
                "object": "model",
                "created": 1710000000,
                "owned_by": "lecore",
                "context_length": ctx,
                "max_model_len": FLASH_MAX_MODEL_LEN,
                "architecture": {
                    "modality": "text->text",
                    "instruct_type": "deepseek",
                },
                "top_provider": {
                    "context_length": ctx,
                    "max_completion_tokens": 8192,
                    "is_moderated": False,
                },
            }
        ],
    }


def _stub_content(attached: bool, context_id: Optional[str], attach: Optional[dict]) -> str:
    if not attached:
        return "[hrr none]"
    inject = (attach or {}).get("inject") or {}
    usage = (attach or {}).get("usage") or {}
    recalled = usage.get("recalled")
    if recalled is None:
        recalled = len(inject.get("item_ids") or [])
    tokens_est = inject.get("tokens_est")
    if tokens_est is None:
        tokens_est = 0
    echo = ""
    msgs = inject.get("messages") or []
    if msgs and isinstance(msgs[0], dict):
        echo = content_text(msgs[0].get("content"))
        if len(echo) > 400:
            echo = echo[:397] + "..."
    line = f"[hrr attached {context_id} recalled={recalled} tokens_est={tokens_est}]"
    if echo:
        line = f"{line} {echo}"
    return line


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def _stub_completion(model: str, content: str, prompt_tokens: int, completion_tokens: int) -> dict[str, Any]:
    return {
        "id": _completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _sse_pack(obj: Any) -> str:
    if obj == "[DONE]":
        return "data: [DONE]\n\n"
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _stub_sse(model: str, content: str, prompt_tokens: int, completion_tokens: int, include_usage: bool):
    cid = _completion_id()
    created = int(time.time())
    yield _sse_pack(
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": None,
                }
            ],
        }
    )
    yield _sse_pack(
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    if include_usage:
        yield _sse_pack(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )
    yield _sse_pack("[DONE]")


async def _attach(tenant_id: str, context_id: str, messages: list[Any], model: str) -> dict[str, Any]:
    return await hrr_post(
        "/internal/v1/hrr/attach",
        {
            "tenant_id": tenant_id,
            "context_id": context_id,
            "messages": messages,
            "budget_tokens": BUDGET_TOKENS_DEFAULT,
            "top_k": RECALL_TOP_K_MAX,
            "model": model,
        },
        timeout=ATTACH_TIMEOUT,
    )



async def _read_json_body(request: Request) -> dict[str, Any]:
    """Parse JSON with a huge body cap. Log the real error (truncation vs decode)."""
    raw = await request.body()
    n = len(raw)
    if n > MAX_JSON_BODY:
        raise GatewayError(
            413,
            f"JSON body {n} bytes exceeds MAX_JSON_BODY={MAX_JSON_BODY}",
            code="payload_too_large",
        )
    try:
        body = json.loads(raw)
    except Exception as e:
        print(f"WARN: json parse fail bytes={n} err={type(e).__name__}: {e}", flush=True)
        raise GatewayError(400, "Invalid JSON body", code="invalid_json") from e
    if not isinstance(body, dict):
        raise GatewayError(400, "JSON object required", code="invalid_json")
    return body

def _upstream_chat_url() -> str:
    b = UPSTREAM_OPENAI_BASE_URL.rstrip("/")
    if b.endswith("/v1"):
        return f"{b}/chat/completions"
    return f"{b}/v1/chat/completions"


@v1.post("/chat/completions")
async def chat_completions(
    request: Request,
    tenant: dict[str, str] = Depends(require_tenant),
    x_hrr_context: Optional[str] = Header(default=None, alias="X-HRR-Context"),
    x_hrr_thread: Optional[str] = Header(default=None, alias="X-HRR-Thread"),
    x_hrr_sticky: Optional[str] = Header(default=None, alias="X-HRR-Sticky"),
):
    body = await _read_json_body(request)

    messages = body.get("messages")
    if not isinstance(messages, list):
        raise GatewayError(
            400, "messages is required", param="messages", code="invalid_request_error",
        )
    model = body.get("model") or DEFAULT_MODEL
    stream = bool(body.get("stream"))
    stream_options = body.get("stream_options") or {}
    include_usage = bool(
        isinstance(stream_options, dict) and stream_options.get("include_usage")
    )

    return await _run_chat_core(
        tenant=tenant,
        body=body,
        messages=messages,
        model=model,
        stream=stream,
        stream_options=stream_options,
        include_usage=include_usage,
        x_hrr_context=x_hrr_context,
        x_hrr_thread=x_hrr_thread,
        x_hrr_sticky=x_hrr_sticky,
        route="/v1/chat/completions",
        context_id_hint=None,
    )


async def _run_chat_core(
    *,
    tenant: dict[str, str],
    body: dict[str, Any],
    messages: list[Any],
    model: str,
    stream: bool,
    stream_options: dict,
    include_usage: bool,
    x_hrr_context: Optional[str],
    x_hrr_thread: Optional[str],
    x_hrr_sticky: Optional[str],
    route: str,
    context_id_hint: Optional[str],
) -> Any:
    # Flash required. 503 before auto-sticky mint / bind-after so failed chats
    # do not write memory. Stub helpers stay unused — never the user-facing answer.
    if not UPSTREAM_OPENAI_BASE_URL:
        raise GatewayError(
            503,
            "Flash upstream is not configured",
            "server_error",
            code="flash_unavailable",
        )

    context_id = context_id_hint or resolve_context_id(x_hrr_context, body.get("context_id"))
    explicit_context = bool(context_id)
    sticky_hit = False
    auto_used = False
    memory_units = 0
    last_user = last_user_text(messages)
    thread = _sticky_thread(x_hrr_thread, body)

    # Auto-sticky: no explicit context → lookup/mint from (tenant, key, thread).
    # Explicit X-HRR-Context / body context_id still wins (power path).
    # Sticky is scoped to a chat (X-HRR-Thread) or user (body.user); no default.
    if not explicit_context and auto_sticky_enabled(x_hrr_sticky) and thread:
        sk = sticky_map_key(tenant["tenant_id"], tenant["key_id"], thread)
        mapping = load_sticky()
        found = (mapping.get(sk) or "").strip() or None
        if found:
            context_id = found
            sticky_hit = True
            auto_used = True
        elif last_user:
            # Huge last_user, or a spill turn: do not bind the live ask as one
            # competing memory item before attach (it would crowd out overflow).
            would_spill = conservative_messages_tokens(messages) > KV_LIVE_TOKENS
            if estimate_tokens(last_user) > KV_LIVE_TOKENS or would_spill:
                auto_used = True
            else:
                minted = await hrr_bind_items(
                    tenant["tenant_id"],
                    [{"text": last_user}],
                    context_id=None,
                    mode="append",
                )
                cid = minted.get("context_id")
                if not isinstance(cid, str) or not cid.strip():
                    raise GatewayError(502, "HRR Context error", "server_error", code="hrr_error")
                context_id = cid.strip()
                mapping[sk] = context_id
                save_sticky(mapping)
                memory_units += _bound_count(minted, 1)
                auto_used = True

    kv_spill = False
    spill_tokens_est = 0
    live_messages = list(messages)
    try:
        raw_mt = body.get("max_tokens", 256)
        max_tokens_out = int(raw_mt)
    except (TypeError, ValueError):
        max_tokens_out = 256
    if max_tokens_out < 0:
        max_tokens_out = 256

    est_tokens = conservative_messages_tokens(messages)
    if _should_kv_spill(est_tokens, max_tokens_out):
        live_window, overflow = _compact_history(messages, COMPACT_LIVE_TOKENS)
        if not live_window:
            live_window = [{"role": "user", "content": last_user}]
        kv_spill = True
        spill_tokens_est = est_tokens
        last_user = last_user_text(live_window) or last_user
        if overflow:
            cid, nbound = await hrr_bind_items_spill(
                tenant["tenant_id"],
                overflow,
                context_id=context_id or None,
                query=last_user,
            )
            if isinstance(cid, str) and cid.strip():
                context_id = cid.strip()
            memory_units += nbound
            if (
                context_id
                and not explicit_context
                and auto_sticky_enabled(x_hrr_sticky)
                and thread
            ):
                sk = sticky_map_key(tenant["tenant_id"], tenant["key_id"], thread)
                mapping = load_sticky()
                if mapping.get(sk) != context_id:
                    mapping[sk] = context_id
                    save_sticky(mapping)
                auto_used = True
        live_messages = live_window
        print(
            f"KV_SPILL fired tokens_est={est_tokens} overflow_items={len(overflow)} "
            f"live_window_msgs={len(live_window)} live_ask_chars={len(last_user)} "
            f"context_id={context_id}",
            flush=True,
        )

    attached = False
    attach_resp: Optional[dict[str, Any]] = None
    merged = list(live_messages)

    if context_id:
        attach_resp = await _attach(
            tenant["tenant_id"], context_id, live_messages, model
        )
        attached = True
        inject = (attach_resp.get("inject") or {}) if attach_resp else {}
        merged = merge_messages(live_messages, inject.get("messages") or [])
        inj_msgs = inject.get("messages") or []
        inj_txt = ""
        if inj_msgs and isinstance(inj_msgs[0], dict):
            inj_txt = content_text(inj_msgs[0].get("content"))
        print(
            f"ATTACH context_id={context_id} recalled={len(inject.get('item_ids') or [])} "
            f"tokens_est={inject.get('tokens_est')} top_k={RECALL_TOP_K_MAX} "
            f"inject_chars={len(inj_txt)} needle_in_inject={'NEEDLE_KV_SPILL_9f3c' in inj_txt} "
            f"inject_head={inj_txt[:180]!r}",
            flush=True,
        )

    forward = {k: v for k, v in body.items() if k != "context_id"}
    forward["messages"] = merged
    forward["model"] = model
    fwd_est = estimate_messages_tokens(merged)
    print(
        f"KV_SPILL forward_tokens_est={fwd_est} kv_spill={kv_spill} "
        f"merged_msgs={len(merged)}",
        flush=True,
    )

    attach_tokens_est = None
    attach_recalled = None
    if attached and attach_resp:
        inject = attach_resp.get("inject") or {}
        usage_a = attach_resp.get("usage") or {}
        attach_tokens_est = inject.get("tokens_est")
        attach_recalled = usage_a.get("recalled")
        if attach_recalled is None:
            attach_recalled = len(inject.get("item_ids") or [])

    async def _after_ok(assistant: Optional[str]) -> None:
        nonlocal memory_units
        if not auto_used or not context_id:
            return
        n = await sticky_bind_after(
            tenant_id=tenant["tenant_id"],
            context_id=context_id,
            last_user=last_user,
            assistant=assistant or "",
            bind_user=sticky_hit,
        )
        memory_units += n

    def _meter(status: str, pt: Any, ct: Any, extra: Optional[dict] = None) -> None:
        ev = {
            "tenant_id": tenant["tenant_id"],
            "key_id": tenant["key_id"],
            "route": route,
            "model": model,
            "prompt_tokens": pt,
            "gpu_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": (pt or 0) + (ct or 0) if pt is not None and ct is not None else None,
            "context_id": context_id,
            "attach_recalled": attach_recalled,
            "attach_tokens_est": attach_tokens_est,
            "attach_budget_tokens": BUDGET_TOKENS_DEFAULT if attached else None,
            "stream": stream,
            "status": status,
            "memory_op": "bind" if memory_units else None,
            "memory_units": memory_units or None,
        }
        if kv_spill:
            ev["kv_spill"] = True
            ev["spill_tokens_est"] = spill_tokens_est
            ev["spill_tokens"] = spill_tokens_est
        if extra:
            ev.update(extra)
        emit_usage(ev)

    usage_extra: dict[str, Any] = {}
    if kv_spill:
        usage_extra["kv_spill"] = True
        usage_extra["spill_tokens_est"] = spill_tokens_est
        usage_extra["spill_tokens"] = spill_tokens_est

    # Lab: always rewrite public alias → vLLM served-model-name.
    # Clients keep sending deepseek-v4-flash.
    forward["model"] = UPSTREAM_MODEL_ID
    return await _proxy_upstream(
        forward=forward,
        stream=stream,
        meter=_meter,
        after_ok=_after_ok,
        usage_extra=usage_extra or None,
    )


@v1.post("/responses")
async def responses_api(
    request: Request,
    tenant: dict[str, str] = Depends(require_tenant),
    x_hrr_thread: Optional[str] = Header(default=None, alias="X-HRR-Thread"),
    x_hrr_sticky: Optional[str] = Header(default=None, alias="X-HRR-Sticky"),
):
    """OpenAI Responses-API façade: input → messages, previous_response_id →
    sticky thread (memory without X-HRR-Context), then the shared chat core."""
    body = await _read_json_body(request)
    model = body.get("model") or DEFAULT_MODEL
    store = bool(body.get("store", True))
    previous_response_id = (body.get("previous_response_id") or "").strip() or None

    inp = body.get("input")
    if isinstance(inp, str):
        messages = [{"role": "user", "content": inp}]
    elif isinstance(inp, list):
        messages = [dict(m) for m in inp if isinstance(m, dict)]
    else:
        raise GatewayError(400, "input is required (string or list)", param="input", code="invalid_request_error")
    if not messages:
        raise GatewayError(400, "input is empty", param="input", code="invalid_request_error")
    instructions = body.get("instructions")
    if instructions:
        messages = merge_messages(messages, [{"role": "system", "content": instructions}])

    thread = (x_hrr_thread or "").strip() or previous_response_id
    sticky = x_hrr_sticky if store else "off"
    stream = bool(body.get("stream"))
    chat_body = {
        "messages": messages,
        "model": model,
        "max_tokens": body.get("max_output_tokens", body.get("max_tokens", 256)),
        "stream": stream,
        "stream_options": body.get("stream_options") or {},
    }
    return await _run_chat_core(
        tenant=tenant,
        body=chat_body,
        messages=messages,
        model=model,
        stream=stream,
        stream_options=chat_body["stream_options"],
        include_usage=True,
        x_hrr_context=None,
        x_hrr_thread=thread,
        x_hrr_sticky=sticky,
        route="/v1/responses",
        context_id_hint=None,
    )


def _raise_upstream_http_error(status: int, body: Any) -> None:
    if _is_context_length_error(status, body):
        raise GatewayError(
            400,
            "Prompt exceeds Flash context window even after KV spill; "
            "live turn still too large",
            "invalid_request_error",
            code="context_length_exceeded",
        )
    raise GatewayError(
        502, "Upstream completion error", "server_error", code="upstream_error",
    )


async def _proxy_upstream(
    *,
    forward: dict[str, Any],
    stream: bool,
    meter,
    after_ok=None,
    usage_extra: Optional[dict[str, Any]] = None,
):
    assert HTTP is not None
    headers = {"Content-Type": "application/json"}
    if UPSTREAM_OPENAI_API_KEY:
        headers["Authorization"] = f"Bearer {UPSTREAM_OPENAI_API_KEY}"
    url = _upstream_chat_url()
    try:
        if stream:
            req = HTTP.build_request(
                "POST", url, json=forward, headers=headers, timeout=UPSTREAM_TIMEOUT,
            )
            r = await HTTP.send(req, stream=True)
            if r.status_code >= 400:
                raw = await r.aread()
                await r.aclose()
                err_body: Any = None
                try:
                    err_body = json.loads(raw.decode("utf-8", errors="replace"))
                except Exception:
                    err_body = raw.decode("utf-8", errors="replace")[:800]
                extra_err: dict[str, Any] = {"tokens_unknown": True}
                if usage_extra:
                    extra_err.update(usage_extra)
                meter("upstream_error", None, None, extra_err)
                _raise_upstream_http_error(r.status_code, err_body)

            async def gen():
                try:
                    async for chunk in r.aiter_bytes():
                        yield chunk
                finally:
                    await r.aclose()
                    if after_ok is not None:
                        try:
                            await after_ok(None)
                        except Exception as e:
                            print(f"WARN: sticky after_ok failed: {e}", flush=True)
                    extra_ok: dict[str, Any] = {"tokens_unknown": True}
                    if usage_extra:
                        extra_ok.update(usage_extra)
                    meter("ok", None, None, extra_ok)

            return StreamingResponse(
                gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        r = await HTTP.post(url, json=forward, headers=headers, timeout=UPSTREAM_TIMEOUT)
    except GatewayError:
        raise
    except httpx.HTTPError:
        extra_err = {"tokens_unknown": True}
        if usage_extra:
            extra_err.update(usage_extra)
        meter("upstream_error", None, None, extra_err)
        raise GatewayError(
            503, "Upstream completion unavailable", "server_error", code="upstream_unavailable",
        ) from None

    if r.status_code >= 400:
        try:
            err_body = r.json()
        except Exception:
            err_body = (r.text or "")[:800]
        extra_err = {"tokens_unknown": True}
        if usage_extra:
            extra_err.update(usage_extra)
        meter("upstream_error", None, None, extra_err)
        _raise_upstream_http_error(r.status_code, err_body)
    try:
        data = r.json()
    except Exception:
        extra_err = {"tokens_unknown": True}
        if usage_extra:
            extra_err.update(usage_extra)
        meter("upstream_error", None, None, extra_err)
        raise GatewayError(
            502, "Upstream completion error", "server_error", code="upstream_error",
        )
    usage = data.get("usage") if isinstance(data, dict) else None
    extra: dict[str, Any] = {}
    pt = ct = None
    if isinstance(usage, dict):
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        usage["gpu_tokens"] = pt
        if usage_extra:
            usage.update(usage_extra)
            data["usage"] = usage
    else:
        extra["tokens_unknown"] = True
        if usage_extra and isinstance(data, dict):
            data["usage"] = dict(usage_extra)
    if usage_extra:
        extra.update(usage_extra)
    if after_ok is not None:
        assistant = ""
        if isinstance(data, dict):
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                msg = choices[0].get("message") or {}
                if isinstance(msg, dict):
                    assistant = content_text(msg.get("content"))
        try:
            await after_ok(assistant)
        except Exception as e:
            print(f"WARN: sticky after_ok failed: {e}", flush=True)
    meter("ok", pt, ct, extra)
    return JSONResponse(content=data)


def _clamp_top_k(raw: Any) -> int:
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = RECALL_TOP_K_DEFAULT
    return max(1, min(n, RECALL_TOP_K_MAX))


@v1.post("/hrr/bind")
async def hrr_bind(request: Request, tenant: dict[str, str] = Depends(require_tenant)):
    body = await _read_json_body(request)
    items = body.get("items")
    if items is None:
        raise GatewayError(400, "items is required", param="items")
    if not isinstance(items, list):
        raise GatewayError(400, "items must be an array", param="items")
    mode = body.get("mode") or "append"
    if mode not in ("append", "replace"):
        raise GatewayError(400, "mode must be append or replace", param="mode")

    internal: dict[str, Any] = {
        "tenant_id": tenant["tenant_id"],
        "items": items,
        "mode": mode,
    }
    cid = body.get("context_id")
    if isinstance(cid, str) and cid.strip():
        internal["context_id"] = cid.strip()

    data = await hrr_post("/internal/v1/hrr/bind", internal, timeout=POWER_TIMEOUT)
    bound = data.get("bound")
    if bound is None:
        bound = len(data.get("item_ids") or [])
    emit_usage(
        {
            "tenant_id": tenant["tenant_id"],
            "key_id": tenant["key_id"],
            "route": "/v1/hrr/bind",
            "model": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "context_id": data.get("context_id") or internal.get("context_id"),
            "attach_recalled": None,
            "attach_tokens_est": None,
            "attach_budget_tokens": None,
            "stream": False,
            "status": "ok",
            "memory_op": "bind",
            "memory_units": bound,
        }
    )
    return data


@v1.post("/hrr/unbind")
async def hrr_unbind(request: Request, tenant: dict[str, str] = Depends(require_tenant)):
    body = await _read_json_body(request)
    cid = body.get("context_id")
    if not isinstance(cid, str) or not cid.strip():
        raise GatewayError(
            400, "context_id is required", param="context_id", code="invalid_request_error",
        )
    item_ids = body.get("item_ids") or []
    if not isinstance(item_ids, list):
        raise GatewayError(400, "item_ids must be an array", param="item_ids")
    all_flag = bool(body.get("all"))
    has_ids = len(item_ids) > 0
    if all_flag == has_ids:
        raise GatewayError(
            400,
            "exactly one of non-empty item_ids or all:true is required",
            param="item_ids",
            code="invalid_request_error",
        )
    internal = {
        "tenant_id": tenant["tenant_id"],
        "context_id": cid.strip(),
        "item_ids": item_ids,
        "all": all_flag,
    }
    data = await hrr_post("/internal/v1/hrr/unbind", internal, timeout=POWER_TIMEOUT)
    unbound = data.get("unbound")
    if unbound is None:
        unbound = len(item_ids) if has_ids else 1
    emit_usage(
        {
            "tenant_id": tenant["tenant_id"],
            "key_id": tenant["key_id"],
            "route": "/v1/hrr/unbind",
            "model": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "context_id": cid.strip(),
            "attach_recalled": None,
            "attach_tokens_est": None,
            "attach_budget_tokens": None,
            "stream": False,
            "status": "ok",
            "memory_op": "unbind",
            "memory_units": unbound,
        }
    )
    return data


@v1.post("/hrr/recall")
async def hrr_recall(request: Request, tenant: dict[str, str] = Depends(require_tenant)):
    body = await _read_json_body(request)
    cid = body.get("context_id")
    if not isinstance(cid, str) or not cid.strip():
        raise GatewayError(
            400, "context_id is required", param="context_id", code="invalid_request_error",
        )
    if "query" not in body:
        raise GatewayError(400, "query is required", param="query")
    top_k = _clamp_top_k(body.get("top_k", RECALL_TOP_K_DEFAULT))
    internal: dict[str, Any] = {
        "tenant_id": tenant["tenant_id"],
        "context_id": cid.strip(),
        "query": body.get("query"),
        "top_k": top_k,
    }
    if body.get("budget_tokens") is not None:
        internal["budget_tokens"] = body.get("budget_tokens")
    data = await hrr_post("/internal/v1/hrr/recall", internal, timeout=POWER_TIMEOUT)
    emit_usage(
        {
            "tenant_id": tenant["tenant_id"],
            "key_id": tenant["key_id"],
            "route": "/v1/hrr/recall",
            "model": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "context_id": cid.strip(),
            "attach_recalled": None,
            "attach_tokens_est": None,
            "attach_budget_tokens": None,
            "stream": False,
            "status": "ok",
            "memory_op": "recall",
            "memory_units": 1,
        }
    )
    return data


app.include_router(v1)
