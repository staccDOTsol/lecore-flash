#!/usr/bin/env python3
"""HRR Context dogfood service — frozen internal attach/power API (stdlib only)."""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

# local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rank import estimate_tokens, rank_items, rank_stored, tokenize  # noqa: E402
from store import ContextStore, StoreError  # noqa: E402

VERSION = "0.1.0-dogfood"
DEFAULT_BUDGET = 1024
DEFAULT_TOKEN = "hrr-lab-token"
DEFAULT_PORT = 7090
MAX_BODY = int(os.environ.get("HRR_MAX_BODY") or 34_359_738_368)  # 32GiB


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


class App:
    def __init__(self):
        data = _env("HRR_DATA_DIR", "/workspace/hrr-context/data")
        self.store = ContextStore(data)
        self.token = _env("HRR_SERVICE_TOKEN", DEFAULT_TOKEN)

    def auth_ok(self, headers) -> bool:
        h = headers.get("X-HRR-Service-Token") or ""
        if h and h == self.token:
            return True
        auth = headers.get("Authorization") or ""
        if auth.startswith("Bearer ") and auth[7:] == self.token:
            return True
        return False


APP = App()


def _json_error(code: str, message: str, http: int = 400) -> Tuple[int, dict]:
    return http, {"ok": False, "error": message, "code": code}


def handle_bind(body: dict) -> Tuple[int, dict]:
    tenant = body.get("tenant_id")
    items = body.get("items")
    mode = body.get("mode") or "append"
    cid = body.get("context_id")
    out = APP.store.bind(tenant, items, context_id=cid, mode=mode)
    # public façade shape — drop internal minted flag from required fields but keep harmless
    return 200, {
        "object": out["object"],
        "context_id": out["context_id"],
        "bound": out["bound"],
        "item_ids": out["item_ids"],
    }


def handle_unbind(body: dict) -> Tuple[int, dict]:
    out = APP.store.unbind(
        body.get("tenant_id"),
        body.get("context_id"),
        item_ids=body.get("item_ids") or [],
        all_items=bool(body.get("all")),
    )
    return 200, out


def _rank(query: str, items: list, top_k: int):
    """Bind-time vectors first. Legacy full-scan only for tiny unindexed
    contexts — on a 99M-word bind the scan misses ATTACH_TIMEOUT and the
    gateway fail-closes 503 hrr_unavailable."""
    ranked = rank_stored(query, items, top_k=top_k)
    if ranked is not None:
        return ranked
    nchars = sum(len(it.get("text") or "") for it in items)
    if nchars > 200_000 or len(items) > 16:
        return []
    return rank_items(query, items, top_k=top_k)


def handle_recall(body: dict) -> Tuple[int, dict]:
    tenant = body.get("tenant_id")
    cid = body.get("context_id")
    query = body.get("query") or ""
    top_k = int(body.get("top_k") or 8)
    top_k = max(1, min(32, top_k))
    budget = body.get("budget_tokens")
    items = APP.store.list_items(tenant, cid, load_text=False)
    ranked = _rank(query, items, top_k=max(24, top_k * 8))
    # Drop Telegram HTML shells without inflating them. Paths were not
    # persisted on early binds; peek the [file:] / doctype prefix instead.
    peek = APP.store.peek_prefixes(
        tenant, cid, [it.get("id") for it, _ in ranked if it.get("id")]
    )
    kept = []
    for it, score in ranked:
        path = str((it.get("metadata") or {}).get("path") or peek.get(str(it.get("id") or ""), "")).lower()
        pref = peek.get(str(it.get("id") or ""), "")
        if path.endswith((".html", ".htm", ".css", ".xml")):
            continue
        if "<!doctype" in pref.lower() or pref.lstrip().startswith("<html"):
            continue
        if "messages.html" in pref.lower() or "/chats/chat_" in pref.lower():
            continue
        if ".app/" in pref.lower() or "discordchatexporter" in pref.lower():
            continue
        kept.append((it, score))
        if len(kept) >= top_k:
            break
    ranked = kept
    texts = APP.store.load_item_texts(
        tenant, cid, [it.get("id") for it, _ in ranked if it.get("id")]
    )
    out_items = []
    used = 0
    for it, score in ranked:
        text = texts.get(str(it.get("id") or "")) or it.get("text") or ""
        if budget is not None:
            try:
                b = int(budget)
            except (TypeError, ValueError):
                raise StoreError("invalid_request", "budget_tokens must be int", 400)
            est = estimate_tokens(text)
            if used + est > b and out_items:
                break
            if est > b:
                chars = max(16, b * 4)
                text = _center_window(text, query, chars)
                est = estimate_tokens(text)
            used += est
        out_items.append(
            {
                "id": it.get("id"),
                "text": text,
                "score": round(float(score), 6),
                "metadata": it.get("metadata") or {},
            }
        )
    return 200, {
        "object": "hrr.recall",
        "context_id": cid,
        "items": out_items,
    }


def _query_from_messages(messages) -> str:
    if not isinstance(messages, list):
        return ""
    users = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                users.append(c)
            elif isinstance(c, list):
                # OpenAI multi-part — take text bits
                users.append(
                    " ".join(
                        p.get("text", "")
                        for p in c
                        if isinstance(p, dict) and p.get("type") == "text"
                    )
                )
    if users:
        return users[-1]
    # fallback: concat all string contents
    bits = []
    for m in messages:
        if isinstance(m, dict) and isinstance(m.get("content"), str):
            bits.append(m["content"])
    return "\n".join(bits)


def _center_window(text: str, query: str, max_chars: int) -> str:
    """Keep a max_chars window centered on the query's rarest matching term, so a
    needle at the END/middle of a long chunk survives budget truncation."""
    text = text or ""
    if len(text) <= max_chars:
        return text
    low = text.lower()
    best_pos = -1
    best_count = None
    for tok in tokenize(query):
        n = len(tok)
        first = -1
        count = 0
        start = 0
        while True:
            pos = low.find(tok, start)
            if pos < 0:
                break
            before = pos == 0 or not low[pos - 1].isalnum()
            after = pos + n >= len(low) or not low[pos + n].isalnum()
            if before and after:
                count += 1
                if first < 0:
                    first = pos
            start = pos + n
        if first < 0:
            continue
        if best_count is None or count < best_count:
            best_count = count
            best_pos = first
    if best_pos < 0:
        return text[:max_chars]
    half = max_chars // 2
    start = best_pos - half
    if start < 0:
        start = 0
    end = start + max_chars
    if end > len(text):
        end = len(text)
        start = max(0, end - max_chars)
    return text[start:end]


def handle_attach(body: dict) -> Tuple[int, dict]:
    tenant = body.get("tenant_id")
    cid = body.get("context_id")
    messages = body.get("messages")
    if not tenant:
        raise StoreError("invalid_request", "tenant_id required", 400)
    if not cid:
        raise StoreError("invalid_request", "context_id required", 400)
    if messages is None:
        raise StoreError("invalid_request", "messages required", 400)
    budget = body.get("budget_tokens")
    if budget is None:
        budget = DEFAULT_BUDGET
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        raise StoreError("invalid_request", "budget_tokens must be int", 400)
    budget = max(0, budget)

    items = APP.store.list_items(tenant, cid, load_text=False)
    if not items:
        return 200, {
            "object": "hrr.attach",
            "context_id": cid,
            "inject": {
                "mode": "messages_prefix",
                "messages": [],
                "item_ids": [],
                "tokens_est": 0,
            },
            "usage": {"recalled": 0, "budget_tokens": budget},
        }

    query = _query_from_messages(messages)
    ranked = _rank(query, items, top_k=min(8, 32))
    texts = APP.store.load_item_texts(
        tenant, cid, [it.get("id") for it, _ in ranked if it.get("id")]
    )
    # Pack into one system message under budget
    header = (
        "HRR external context (selected memory for this turn; "
        "not a larger native window):\n"
    )
    used = estimate_tokens(header)
    chosen_ids = []
    parts = []
    for it, score in ranked:
        text = texts.get(str(it.get("id") or "")) or it.get("text") or ""
        block = f"- [{it.get('id')}] {text}\n"
        est = estimate_tokens(block)
        if used + est > budget:
            # query-aware truncation: keep a window centered on the query's rarest
            # term so a needle at the END of a long chunk is not lost to front-cut.
            if not parts and budget > used + 8:
                remain = (budget - used) * 4
                win = _center_window(text, query, remain)
                trunc = f"- [{it.get('id')}] {win}\n"
                parts.append(trunc)
                chosen_ids.append(it.get("id"))
                used += estimate_tokens(trunc)
            break
        parts.append(block)
        chosen_ids.append(it.get("id"))
        used += est

    inject_msgs = []
    if parts:
        inject_msgs = [{"role": "system", "content": header + "".join(parts)}]

    return 200, {
        "object": "hrr.attach",
        "context_id": cid,
        "inject": {
            "mode": "messages_prefix",
            "messages": inject_msgs,
            "item_ids": chosen_ids,
            "tokens_est": used if parts else 0,
        },
        "usage": {"recalled": len(chosen_ids), "budget_tokens": budget},
    }


ROUTES = {
    ("GET", "/health"): lambda _b: (
        200,
        {
            "ok": True,
            "name": "hrr-context",
            "version": VERSION,
            "routes": [
                "GET /health",
                "POST /internal/v1/hrr/bind",
                "POST /internal/v1/hrr/unbind",
                "POST /internal/v1/hrr/recall",
                "POST /internal/v1/hrr/attach",
            ],
        },
    ),
    ("POST", "/internal/v1/hrr/bind"): handle_bind,
    ("POST", "/internal/v1/hrr/unbind"): handle_unbind,
    ("POST", "/internal/v1/hrr/recall"): handle_recall,
    ("POST", "/internal/v1/hrr/attach"): handle_attach,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "HRRContext/" + VERSION

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        if n > MAX_BODY:
            raise StoreError("invalid_request", "body too large", 413)
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8") or "{}")
        except ValueError:
            raise StoreError("invalid_request", "body must be JSON", 400)

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str):
        path = urlparse(self.path).path
        key = (method, path)
        if key not in ROUTES:
            self._send(404, {"ok": False, "error": "no such endpoint", "code": "not_found"})
            return
        if path != "/health" and not APP.auth_ok(self.headers):
            self._send(401, {"ok": False, "error": "unauthorized", "code": "unauthorized"})
            return
        try:
            body = self._read_json() if method == "POST" else {}
            code, payload = ROUTES[key](body)
            self._send(code, payload)
        except StoreError as e:
            self._send(e.http, {"ok": False, "error": e.message, "code": e.code})
        except Exception as e:
            self._send(
                500,
                {
                    "ok": False,
                    "error": "%s: %s" % (type(e).__name__, e),
                    "code": "server_error",
                },
            )


def main():
    host = _env("HRR_HOST", "127.0.0.1")
    port = int(_env("HRR_PORT", str(DEFAULT_PORT)))
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(
        "HRR Context dogfood listening on http://%s:%d  token=%s  data=%s"
        % (host, port, APP.token, APP.store.root),
        flush=True,
    )
    httpd.serve_forever()


if __name__ == "__main__":
    main()
