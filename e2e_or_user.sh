#!/usr/bin/env bash
# Regular-user chat, the way OpenRouter / Cline / an OpenAI SDK would hit us.
# POST /v1/chat/completions only. No X-HRR-Context (that is attach).
# No /v1/hrr/recall. No /v1/hrr/bind.
#
#   ./e2e_or_user.sh
#   FRONT=... KEY=... ./e2e_or_user.sh
set -uo pipefail

FRONT="${FRONT:-https://lecore-front.fly.dev}"
KEY="${KEY:-sk-lecore-z3IkDwPCItdl847fX1R-DyUksaMzCXWi}"
MODEL="${MODEL:-deepseek-v4-flash}"
ASK="${ASK:-Who is Jarett Dunn, also known as stacc / STACCoverflow / @STACCoverflow? If you do not know, say you do not know.}"
CID="${CID:-}"
if [ -z "$CID" ] && [ -f /tmp/dl_bind_state.json ]; then
  CID=$(python3 -c 'import json;print(json.load(open("/tmp/dl_bind_state.json")).get("context_id") or "")')
fi
TOP_K="${TOP_K:-3}"

chat() {
  local body="$1"
  curl -sS -o /tmp/or_user_r.json -w '%{http_code}' --max-time 180 \
    -X POST "$FRONT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $KEY" \
    --data-binary "@$body"
}

report() {
  python3 - <<'PY'
import json
d = json.load(open("/tmp/or_user_r.json"))
err = d.get("error")
if err:
    print("       error:", err)
    raise SystemExit
u = d.get("usage") or {}
ans = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
print(f"       usage: gpu_tokens={u.get('gpu_tokens')} prompt={u.get('prompt_tokens')} completion={u.get('completion_tokens')} spill={u.get('spill_tokens')}")
print("       answer:")
print(ans if ans else "<empty>")
open("/tmp/or_user_last_answer.txt", "w").write(ans or "")
PY
}

echo "== 1. OpenRouter-shaped chat: one question, no extra headers =="
python3 - "$MODEL" "$ASK" <<'PY'
import json, sys
json.dump({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": sys.argv[2]}],
    "max_tokens": 400,
    "temperature": 0,
}, open("/tmp/or_user_body.json", "w"))
PY
code=$(chat /tmp/or_user_body.json)
echo "       HTTP $code"
report

echo
echo "== 2. recall top_k=$TOP_K then chat (no attach header) =="
python3 - "$MODEL" "$ASK" "$FRONT" "$KEY" "$CID" "$TOP_K" <<'PY'
import json, sys, urllib.request, urllib.error
model, ask, front, key, cid, top_k = sys.argv[1:7]
top_k = int(top_k)
hits = []
if not cid:
    print("       no context_id — cannot recall")
else:
    body = json.dumps({
        "context_id": cid,
        "query": ask,
        "top_k": top_k,
        "budget_tokens": 768,
    }).encode()
    req = urllib.request.Request(
        front.rstrip("/") + "/v1/hrr/recall",
        data=body,
        method="POST",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.loads(r.read())
            code = r.status
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            d = json.loads(raw)
        except Exception:
            d = {"error": raw[:200].decode("utf-8", "replace")}
        code = e.code
    hits = d.get("items") or []
    err = d.get("error")
    print(f"       recall HTTP {code} k={top_k} hits={len(hits)} cid={cid}")
    if err:
        print(f"       recall error: {err}")
    for i, it in enumerate(hits, 1):
        prev = (it.get("text") or "").replace("\n", " ")[:100]
        print(f"       #{i} score={it.get('score')} id={it.get('id')} {prev!r}")
    open("/tmp/or_user_recall.json", "w").write(json.dumps({"http": code, "n": len(hits), "error": err, "items": hits}, default=str))

parts = []
for it in hits:
    parts.append(f"[{it.get('id')} score={it.get('score')}]\n{(it.get('text') or '')[:2500]}")
ctx = "\n\n".join(parts)
if not ctx:
    print("       SKIP chat — top_k empty (recall failed or no hits). Not a real arm-2.")
    open("/tmp/or_user_body.json", "w").write("")
    raise SystemExit(0)
content = (
    "Retrieved memory (top hits for this question). Use only this.\n\n"
    f"{ctx}\n\n{ask}"
)
json.dump({
    "model": model,
    "messages": [{"role": "user", "content": content}],
    "max_tokens": 400,
    "temperature": 0,
}, open("/tmp/or_user_body.json", "w"))
PY
if [ ! -s /tmp/or_user_body.json ]; then
  echo "       HTTP skip"
  echo "       usage: skipped"
  echo "       answer:"
  echo "SKIP: recall returned no hits (not a model answer)."
else
  code=$(chat /tmp/or_user_body.json)
  echo "       HTTP $code"
  report
fi
