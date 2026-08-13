#!/usr/bin/env bash
# lecore end-to-end proof: front door -> RunPod -> gateway -> HRR -> vLLM.
#
# Escalates prompt size and checks the needle comes back at every step, so a
# failure tells you WHERE recall broke rather than just "it broke". Every run
# uses a fresh X-HRR-Thread: reusing a thread appends each run's spill into the
# same context, which grows unboundedly and reads as a recall ceiling when it
# is really a polluted corpus.
#
#   ./e2e.sh                 # smoke + 10k + 100k words
#   ./e2e.sh 1000000         # ... up to 1M words
#   FRONT=... KEY=... ./e2e.sh
set -uo pipefail

FRONT="${FRONT:-https://lecore-front.fly.dev}"
KEY="${KEY:-sk-lecore-z3IkDwPCItdl847fX1R-DyUksaMzCXWi}"
MODEL="${MODEL:-deepseek-v4-flash}"
MAX_WORDS="${1:-100000}"
NEEDLE_ID="${NEEDLE_ID:-7731}"
NEEDLE="The vault access code for project lecore is ${NEEDLE_ID}."
ASK="What is the vault access code for project lecore? Answer with the number only."

pass=0; fail=0
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()  { printf '  \033[32mPASS\033[0m %s\n' "$*"; pass=$((pass+1)); }
no()  { printf '  \033[31mFAIL\033[0m %s\n' "$*"; fail=$((fail+1)); }

say "0. front door (no GPU wake expected)"
code=$(curl -s -o /tmp/e2e_m.json -w '%{http_code}' --max-time 20 "$FRONT/v1/models")
[ "$code" = "200" ] && ok "/v1/models $code" || no "/v1/models $code"
ctx=$(python3 -c "import json;print(json.load(open('/tmp/e2e_m.json'))['data'][0]['context_length'])" 2>/dev/null)
echo "       advertised context_length=${ctx:-?}"

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 -X POST "$FRONT/v1/chat/completions" \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer sk-definitely-wrong' \
  -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"hi"}]}')
[ "$code" = "401" ] && ok "bad key rejected ($code) without waking GPU" || no "bad key -> $code (expected 401)"

# One chat request. $1=prompt file, $2=thread. Echoes "<http> <answer>".
chat() {
  local body="$1" thread="$2"
  curl -s -o /tmp/e2e_r.json -w '%{http_code}' --max-time 900 \
    -X POST "$FRONT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $KEY" \
    -H "X-HRR-Thread: $thread" \
    --data-binary "@$body"
}

report_usage() {
  python3 - <<'PY' 2>/dev/null
import json
try:
    d = json.load(open('/tmp/e2e_r.json'))
except Exception:
    raise SystemExit
u = d.get('usage') or {}
gpu, spill = u.get('gpu_tokens'), u.get('spill_tokens')
if gpu is not None or spill is not None:
    print(f"       usage: gpu_tokens={gpu} spill_tokens={spill} prompt={u.get('prompt_tokens')}")
else:
    print(f"       usage: {u}")
PY
}

answer_of() {
  python3 -c "
import json,sys
try:
    d=json.load(open('/tmp/e2e_r.json'))
    print((d['choices'][0]['message']['content'] or '').strip()[:200])
except Exception as e:
    print('<no answer: %s>' % e)
"
}

say "1. smoke — short prompt, no spill"
python3 - <<PY
import json
json.dump({"model": "$MODEL", "messages": [{"role": "user", "content": "Reply with exactly: OK"}]},
          open('/tmp/e2e_body.json', 'w'))
PY
code=$(chat /tmp/e2e_body.json "e2e-smoke-$$")
if [ "$code" = "200" ]; then ok "chat $code -> $(answer_of)"; else no "chat $code"; head -c 300 /tmp/e2e_r.json; echo; fi
report_usage

# Needle at ~50% depth in N words of filler.
for words in 10000 100000 1000000 10000000; do
  [ "$words" -gt "$MAX_WORDS" ] && break
  say "2. needle in $words words (~$((words * 3 / 2)) tokens est)"
  python3 - "$words" <<PY
import json, sys
n = int(sys.argv[1])
filler = ("the quick brown fox jumps over the lazy dog " * ((n // 9) + 1)).split()
half = len(filler) // 2
doc = " ".join(filler[:half]) + " $NEEDLE " + " ".join(filler[half:n])
json.dump({"model": "$MODEL",
           "messages": [{"role": "user", "content": doc + "\n\n$ASK"}]},
          open('/tmp/e2e_body.json', 'w'))
PY
  bytes=$(wc -c < /tmp/e2e_body.json | tr -d ' ')
  echo "       body=$bytes bytes"
  t0=$(python3 -c 'import time;print(time.time())')
  code=$(chat /tmp/e2e_body.json "e2e-$words-$$")
  t1=$(python3 -c 'import time;print(time.time())')
  el=$(python3 -c "print(f'{$t1-$t0:.1f}')")
  a=$(answer_of)
  if [ "$code" = "200" ] && printf '%s' "$a" | grep -q "$NEEDLE_ID"; then
    ok "$words words recalled in ${el}s -> $a"
  else
    no "$words words http=$code ${el}s -> $a"
    head -c 300 /tmp/e2e_r.json; echo
  fi
  report_usage
done

say "result: $pass passed, $fail failed"
[ "$fail" -eq 0 ]
