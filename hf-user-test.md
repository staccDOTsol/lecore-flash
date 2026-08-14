# Live user test — OpenRouter-shaped chat (2026-08-13)

<!-- LIVE-PASS-START -->
## Live passes

None published. Recall was returning HTML shells or empty top-k. New files only after a real non-HTML hit.

<!-- LIVE-PASS-END -->

This is what a regular client sees. Not an internal ranker probe. Not `X-HRR-Context` attach.

Script: [`e2e_or_user.sh`](e2e_or_user.sh)  
Door: `https://lecore-front.fly.dev/v1`  
Model id: `deepseek-v4-flash`  
Auth: `Authorization: Bearer <issued key>` only. **No API keys in this file.**

Question, both arms:

> Who is Jarett Dunn, also known as stacc / STACCoverflow / @STACCoverflow?

## What we did not send

- No `X-HRR-Context`
- No `X-HRR-Thread`
- No `POST /v1/hrr/bind` in this test
- No `POST /v1/hrr/recall`

Attach is the power header. Once a fat sidecar is bound, attach hits `ATTACH_TIMEOUT=10s` and the gateway fail-closes with `503 hrr_unavailable`. An OpenRouter / Cline / OpenAI-SDK user never sends that header. They chat, or they paste.

## Arm 1 — bare chat

`POST /v1/chat/completions` with one user message. No files.

| | |
| --- | --- |
| HTTP | **200** |
| `usage.gpu_tokens` | **38** |
| `usage.prompt_tokens` | 38 |
| `usage.spill_tokens` | none (nothing to spill) |

**Answer (verbatim, pass 2):**

> I do not know who Jarett Dunn, also known as stacc / STACCoverflow / @STACCoverflow, is. I have no verified information about this individual in my training data.

Pass 1 said the same thing (37 completion tokens). Correct: the transformer has no bound Downloads and no paste.

## Arm 2 — same question, user pasted a file

Same endpoint, same model, same key. The user dropped `Clockwork___staccoverfow.txt` from `~/Downloads` (first **8000** characters) into the message, the way Cline / Cursor paste a file.

| | |
| --- | --- |
| HTTP | **200** |
| pasted | 8000 chars |
| `usage.gpu_tokens` | **2664** |
| `usage.prompt_tokens` | 2664 |
| `usage.spill_tokens` | none (8k fits the live window) |

**Answer (verbatim, pass 2, 163 completion tokens):**

> Based on the provided chat log, I can tell you that Jarett Dunn (also known as stacc / STACCoverflow / @STACCoverflow) is a participant in a hackathon who is working on a crypto arbitrage product. He describes himself as a "rust noob" who is good at "backwards eng shit" and mentions having built a backend for a BSC app on Solana devnet. He is also the co-founder of a project called "Azoth" (with his co-founder AzothZephyr), and he mentions moving to Montreal recently.
>
> However, I do not have any information about him beyond what is shown in this chat log. I do not know his real-world identity, his full background, or any other details about him outside of this conversation.

**Pass 1 of the same paste** (234 completion tokens) was more specific and named: Solana hackathon, LUTs / aggregators, Clockwork, Helius, co-founder Azoth Zephyr, “rust noob” / reverse-engineering on-chain data, GitHub `staccDOTsol/address-lookup-table-multi-swap`, recently moved to Montreal, 9–5 job.

Pass 2 mashed the person Azoth Zephyr into “a project called Azoth.” Both answers are **only** from the 8k paste. They are not from the Downloads sidecar.

## What this proves

| Claim | Result |
| --- | --- |
| OpenAI-compatible chat works without extra headers | yes, HTTP 200 |
| Bare model knows Jarett from weights | **no** |
| Paste-in-the-body is how a normal user feeds memory | yes, 2664 GPU tokens, answer from the file |
| Sidecar attach (`X-HRR-Context`) is required for that answer | **no** |
| 8k paste spilled to HRR | **no** — still under the live window |

The storefront path is a normal chat body. Spill kicks in when the body is huge. Bind + `X-HRR-Context` is the power path for a corpus you do not want to re-send.

## Sidecar attach — why we stopped using it for this test

A separate job bound text-like files from `~/Downloads` into `ctx_01KZXXS0WTR15Z9ME88F2H9N1F`. Asking with `X-HRR-Context` on that context:

- Early probes: `503 hrr_unavailable` in **10.2s** = `ATTACH_TIMEOUT`
- Attach does `list_items` + rank over the whole store. Bind itself grew from ~2s to 20s+ on fat JSON (`mintlist.json`). Attach cannot finish in 10s.
- `/v1/hrr/recall` still returned 200 (smaller call). Chat does not use recall; it uses attach.
- Token-repeat “questions” (`<!DOCTYPE html>`, sliced mint addresses) were a bad probe. They are not this test.

Do not cite attach-on-Downloads as a who-is prove. It did not complete.

## Downloads bind (in progress, not the user test)

Scan: **4839** text-like files under `~/Downloads`, ~1.27 GB, ~212M words estimated. Binaries skipped. Private key suffixes skipped. **No file bodies are in this card.**

| when | batch | words in | tok est (chars/4) | notes |
| --- | ---: | ---: | ---: | --- |
| first run | 23 | 1.82M | 8.0M | died batch 24, origin 502 |
| resume, bind-only (no attach ASK) | **92** (live, climbing) | **10.6M** | **36.1M** | ~3s/batch, `BIND ok` |

Context id: `ctx_01KZXXS0WTR15Z9ME88F2H9N1F`. This is **not finished**. Do not call it a completed Downloads prove. Do not mix it with the 99M-word Wikipedia ASK.

## 99M-word Wikipedia ASK (separate, already on the main card)

Bound Wikipedia (~33 items). Planted fact returned. `usage.gpu_tokens=938`, 9.6s. That used bind + `X-HRR-Context` when attach still fit in 10s. It is a different context. 1B-word bind is **not done**.

## How to replay the user test

```bash
# issued key in KEY. never commit the key.
FRONT=https://lecore-front.fly.dev KEY=sk-… ./e2e_or_user.sh
```

That script is two `curl`s to `/v1/chat/completions`. Cursor Hobby cannot BYOK; Cline / any OpenAI SDK / this script can.

## Not claims

- Not “the model knows Jarett from 10M words of Downloads.” Bare chat said it does not know.
- Not “attach retrieved the encyclopedia of my laptop.” Attach 503’d.
- Not a 128M-token attention window.
- Not a rewritten Flash kernel.
- Not 1B words.
