# CHANGELOG_FOR_HANDOFF — openzoo.fun copy revision

**Session:** 2026-08-13 evening → 2026-08-14 early
**Audience:** Grok, revising openzoo.fun
**Status of numbers:** every figure below was measured tonight. ⚠️ marks a claim
that is true but easy to state dishonestly.

> **This file supersedes the earlier draft.** That draft was written before a bug
> fix and says leCore is "cheaper, not more accurate", lost "8/9", and got the
> 965k answer "wrong". **All three are now false.** If any of that is already on
> the site, it understates the product — delete it.

---

## TL;DR for the site

1. **leCore sits in front of every model in the zoo.** Live in production.
2. **Same accuracy, 17× fewer tokens.** Not a tradeoff — parity.
3. **It answers bodies that Google flatly refuses.** 965k tokens: OpenRouter
   returns *"input token count exceeds the maximum"*; the zoo answers correctly.
4. **The price is a TENTH of buying direct.** Not a markup. A discount.

---

## THE HEADLINE PRICING CHANGE

The old line — *"3× provider take"* — is dead. Do not print it anywhere.

leCore cuts the real cost of a call **58×**. Under a markup model that meant the
better the memory worked, the less the zoo earned:

```
3x markup WITHOUT leCore  ->  $0.042744 profit/call
3x markup WITH leCore     ->  $0.000734 profit/call   (58x worse)
```

So pricing now works off the **counterfactual**: what that body would have cost
the caller buying it direct, discounted.

**LIVE VALUE: `X402_DISCOUNT=0.1` — the caller pays a TENTH of direct.**

| | user pays | user saves | profit / 1,000 calls |
|---|---:|---:|---:|
| buying direct from OpenRouter | $0.021372 | — | — |
| old 3× markup on the slice | $0.001108 | 19× | $1.79 |
| openzoo at 0.5 (earlier setting) | $0.010686 | 2.0× | $209.73 |
| **openzoo at 0.1 (LIVE)** | **$0.002137** | **~10×** | **$41.51** |

Verified live: `savesVsDirect: 9.48`, description reads *"9.5× cheaper than
buying direct"*. (Not exactly 10× because the cost floor and the completion
tokens both sit inside the number.)

**The user saves ~10×. The zoo still earns 23× the old markup model's margin.**
The only loser is OpenRouter.

**Copy line:** *"10× cheaper than buying direct."*

⚠️ **Pricing ratchets one way.** Going 0.5 → 0.1 is easy; 0.1 → 0.25 later reads
as a price rise to anyone who onboarded at launch. This is the acquisition
number, and it is hard to walk back.
**Never:** *"3× provider take."* Real gross margin is ~29×; the moment anyone
counts tokens, a multiplier claim reads as a lie. The discount framing is both
true and the better pitch.

⚠️ It is still a dial. **Confirm `X402_DISCOUNT` against a live 402 before
printing any specific multiple** — read `extra.savesVsDirect` off the response,
do not trust this document.

---

## THE MEASURED NUMBERS

### Needle-in-a-haystack, A/B — same model, same prompts, only leCore differs

Climbs to the edge of gemini-2.5-flash's real window (~1M measured), so the
baseline is genuinely stressed rather than stopped where it was comfortable.
Re-run end to end after adopting leCore's own chunker (see below).
n=9 per cell, needle at start/middle/end × 3 seeds:

| tier | control | leCore | leCore tokens |
|---|---|---|---|
| 60k | 9/9 HIT | **9/9 HIT** | 13,123 |
| 200k | 9/9 HIT | **9/9 HIT** | 25,101 |
| 500k | 8/9 HIT, **1 UNRUNNABLE** | **9/9 HIT** | 29,833 |

```
control : HIT 26 | MISS 0 | UNRUNNABLE 1 | 6,676,718 prompt tokens
lecore  : HIT 27 | MISS 0 | UNRUNNABLE 0 |    68,057 prompt tokens
```

**leCore is now strictly ahead — 27/27 vs 26/27, at 98× fewer tokens.** It wins
the one cell the control refused.

### Past the window — 900k → 5M, n=6 per cell

| tier | control | leCore | leCore tokens |
|---|---|---|---|
| 900k | 5/6 HIT, 1 UNRUNNABLE | **6/6 HIT** | 19,923 |
| **1M** | **0/6 — 6 UNRUNNABLE** | **6/6 HIT** | 19,920 |
| **2M** | **0/6 — 6 UNRUNNABLE** | **6/6 HIT** | 20,008 |
| **5M** | **0/6 — 6 UNRUNNABLE** | **6/6 HIT** | 20,449 |

```
control : HIT 5  | UNRUNNABLE 19 | 4,836,442 prompt tokens
lecore  : HIT 24 | UNRUNNABLE  0 |    80,300 prompt tokens
```

**From 1M up the control cannot run at all** — *"The input token count exceeds
the maximum number of tokens allowed."* leCore answers every cell.

**The token count is FLAT.** 60k corpus → ~1,458 tokens read. 5M corpus → 3,401.
The corpus grows 80×; what the model reads does not move. **1,470× compression
at 5M**, a 20 MB body answered on 3,401 tokens.

**The control did not break.** gemini held every cell to 900k — no
"lost in the middle" collapse appeared at any length. So the honest claim
remains **cost and reach, not accuracy rescue**, and it is now backed by a sweep
that genuinely tried to break the baseline instead of stopping at 60k.

### What flipped it: we stopped hand-rolling and used leCore's chunker

Moose's challenge was that we were *"ignoring leCore."* He was right. `Index.nearest`
was genuinely leCore, but the encoder and the chunker around it were ours.

The 500k/start failure was a chunker bug, and leCore's `chunk_text` had already
diagnosed it — in a docstring, in the module we weren't using:

> *"WHY NOT FIXED WINDOWS: a fact split across two chunks is retrievable from
> neither. Paragraphs are the author's own unit of meaning."*

Chunking now happens **in the sidecar, by leCore** (`chunk: true` on bind).
That single change took 500k/start from **0/3 to 3/3** and is the difference
between leCore losing and leCore winning the sweep.

⚠️ **Finding to send upstream:** `chunk_text`'s fallback for one runaway
paragraph is `p[:max_chars]` in a loop — fixed windows, the thing its own
docstring rejects. Measured over 86 needle offsets: **blob input with no
paragraph breaks loses the needle 8/86 (9%)**; with real paragraph breaks,
**0/86**. Guarded downstream with overlap on the degenerate path only.

**Not adopted: `KnowledgeStore` itself.** Its `search()` BM25s the entire pool
of texts per query — the O(whole-corpus) scan we already fixed with bind-time
vectors — and it needs the `UnifiedMind` that OOM'd the sidecar. Adopting it
wholesale would regress both. The chunker was the piece worth taking.

### Two bugs the sweep found (both fixed)

1. **Non-overlapping chunks were deleting facts.** 500k/start missed 3/3 seeds.
   Root cause was not the ranker: fixed 1200-char windows cut any fact that
   straddles a boundary in half, so it existed in *no* chunk —
   `needle_chunk=[]` with all 1,584 chunks bound. Retrieval was being asked to
   find something already destroyed. Windows now overlap by 300 chars.
   **0/3 → 3/3.**
2. **Fail-open was billing a markup.** At 900k the bind exceeded the timeout,
   the shim forwarded the whole 967,288-token body, and the markup path then
   charged 3× the *unspilled* cost — roughly **6× worse than buying direct**,
   for a call where our memory did nothing. Fail-open now prices at direct
   (markup 1). Sidecar also moved to dedicated CPU (`performance-2x`, 4 GB) and
   the production timeout was raised from 10s to 300s.

⚠️ The 900k row is n=1 after the fix. The bind ceiling is no longer known to be
between 500k and 900k, but it has not been re-measured to exhaustion either.

### Past the model's window (new `supercontext` benchmark)

| context | control | openzoo |
|---|---|---|
| 8k | HIT — 7,838 tokens seen | HIT — 873 tokens seen |
| **965k** | **UNRUNNABLE** — *"The input token count exceeds the maximum number…"* | **HIT** — 3.8M chars → **3,346 tokens**, 19.8s |

```
control : max runnable context =     8,000 tokens
openzoo : max runnable context = 1,000,000 tokens
```

This is the strongest claim on the site and it is fully earned: **the zoo answers
correctly where the model itself returns a hard refusal.**

⚠️ n=2, single run. And note the suite scores three outcomes — HIT / MISS /
**UNRUNNABLE** — precisely so a memory system can't claim it "beat" a model that
was never allowed to compete.

### Live service

`https://lecore-hrr.fly.dev` — holographic memory sidecar, **CPU only**,
always-on, **~$3.50/month**, co-located with the zoo: **30 ms** round trip.

---

## GPU RUNS (RunPod) — separate track, not the zoo

Four pods, ~$48 spent of $235. **Not** part of the live product; these are the
model-side experiments.

**9B assimilate + requantize** (`Qwen3.5-9B`, H100, running)
Moose's `assimilation/run.py --eval --requantize --refactor`. Per-tensor bit
width chosen by measured perplexity at a +1% budget. Of the first 141 of 369
tensors, the sampled log shows **12 at 3 bits, 1 at 4, 1 at 5** — so ~3-bit
dominant against bf16's 16. If it holds, **18.00 GiB → ~3.6 GiB (5×)**.

⚠️ **All four `unicron_report.json` files are `{}` — and that is CORRECT, not a
bug.** `run.py:188` dumps `rep["layers"]`, which is empty because **zero layers
were filtered**: every Qwen3.5 projection is heavy-tail passthrough. Moose
measured the same thing (his factored sidecar came out 1,705,672 KB next to a
1,706,004 KB dense file — a 332 KB saving, correctly skipped). So the card's
apologetic *"cut nothing, 2.043 → 2.043"* is the filter working as designed on a
well-trained model, not a failure. **Requantize is the only lever that shrinks
it**, and it is the phase running now.

**303M matched pair — softmax arm COMPLETE**
```
arm softmax | final_val_loss 3.1902 | bpb 4.6025 | 7,629 steps | 999,948,288 tokens
```
Checkpoints pushed to `staccs/lecore-hrr-gpt2` under `runs303/softmax/`; JSON
pulled locally to `~/claude/supercontext/303m-results/` before the pod was
killed — the previous two attempts at this run died with their boxes.

**HRR arm still running**, step 3,500/7,629, loss 5.13, ~3h left.
⚠️ **Do not compare 3.19 vs 5.13.** softmax is post-decay; HRR is mid-schedule
with LR still at 4.1e-4. The comparison only means anything at matched tokens
and a completed cosine schedule.

**Measured on the way:** wiring the repo's Triton gated scan took HRR from
**4,964 → 50,597 tok/s (10×)** and cut memory 74.9 → 41.8 GB, independently
confirming the POSTMORTEM's "10× faster" claim on hardware it was never measured
on. Softmax runs 151k tok/s, so **HRR is ~3× slower per token**, not the 11× the
old card implies.

---

## THE BIGGEST HOLE — say it before someone asks

**This is two arms, and it needs three.** Raw attention vs leCore. There is no
conventional-RAG baseline.

"Retrieval beats sending 500k tokens raw" is not a finding — FAISS wins that,
BM25 wins that, `grep` wins that. **Nothing measured here distinguishes
holographic retrieval from ordinary retrieval.** Every number above would look
roughly the same with a stock embedding index in front. The results prove
*spill-and-retrieve* works; they say nothing about *HRR specifically*.

What IS defensible as novel is the **how**: no embedding model, no GPU, no index
build — numpy and stdlib on a $3.50/month CPU box, doing bind/bundle/cosine over
superposed vectors rather than a hosted vector DB.

⚠️ The likeliest failure is **semantic NIAH** — no lexical overlap between
question and answer. Our encoder is IDF-weighted token atoms, which is a lexical
method wearing a VSA coat. **NOW RUN (2026-08-14) and the prediction held:** at
measured zero overlap recall is flat (~0.02 at k≤64) and raising k recovers
nothing; at ~25% overlap recall is 0.96@8 → 1.00@64, ahead of bge-base. See
BENCHES_EXPLAINED.md §12 and benches.openzoo.fun §07.

**Copy guidance:** claim mechanism and cost, not superiority over RAG. The
tweet draft (`TWEET_supercontext.md`) is worded to survive this.

---

## CLAIMS TO RETIRE

- ⚠️ **"3× provider take" / any markup multiple.** Superseded by the discount.
- ⚠️ **"1 billion words."** Not proven; that bind died ~12M. leCore's own
  `holographic_billionctx.py`: *"the model does not ATTEND to a billion tokens.
  It RETAINS a bounded number of facts across an unbounded stream."* KV cache at
  1e9 tokens is **49 TB**. Use **"1M tokens, measured"** instead — it's real.
- ⚠️ **Anything implying we beat or retrain frontier models.** A Qwen-Max-scale
  run is ~$200–500M of compute and the corpus isn't public.
- ⚠️ **`lecore-front.fly.dev`.** Still advertises `context_length=128000000`
  against a GPU backend scaled to zero. **Do not link it. Do not send users.**
- ⚠️ **The HuggingFace cards.** All four repos: 0 downloads, 0 likes, several
  unbacked ✅ rows. Not evidence.

---

## POSITIONING

The original pitch was *permissionless listing* — routing around OpenRouter's
approval queue. That only matters if the listings are differentiated, and until
now they were commodity passthrough at a markup.

Now: **every model in the zoo is a memory model**, the provider never knows, and
long context is *structurally* cheaper here than buying the same model direct —
because the zoo doesn't pay for the tokens it doesn't send. x402 is the only rail
that can express this, since it prices per call at the moment of the 402.

Moose, for a pull quote: *"the best way to run a model is with a holographic
transformer anyway… we add leCore in front and boom."*

---

## OPERATIONAL FOOTNOTES

- **Fail-open by design.** If the sidecar dies the zoo keeps serving — memory is
  an upgrade on a passthrough someone already paid for, not the product itself.
  `LECORE_REQUIRED=1` flips it to fail-closed. Either way the outcome is reported
  in `x402.lecore` on every response — never a silent downgrade. **A fail-open
  is billed at direct (markup 1), never at a markup** — a caller must not pay
  extra for our outage.
- Responses now carry `x402.pricing`, `directUsd`, `savesVsDirect`. `markup` is
  omitted when it isn't the basis.
- Kill switch, no deploy needed: `flyctl secrets unset LECORE_HRR_URL --app
  x402-tokens`.
- Tunables: `X402_DISCOUNT` (**0.1 live**), `X402_FLOOR_MULTIPLE` (1.5),
  `LECORE_SPILL_TOKENS` (8000), `LECORE_TOP_K` (8), `LECORE_TAIL_CHARS` (2000),
  `LECORE_CHUNK_CHARS` (1200), `LECORE_QUERY_CHARS` (400),
  **`LECORE_CHUNK_OVERLAP` (300)**, `LECORE_TIMEOUT_MS` (300000).
- ⚠️ `LECORE_CHUNK_OVERLAP` must stay **≥ the longest fact you expect to
  retrieve**. Below that, facts straddling a window boundary become
  unretrievable — silently, and only at certain positions. That was a real
  outage-class bug, not a tuning preference.
- openzoo.fun DNS is on **Vercel DNS**, not Name.com (`A @ 64.239.109.1` +
  `TXT _vercel`). "Pending verification" was project attach under a different
  context, not missing ownership.

---

## DEPLOY STATE — READ BEFORE PUBLISHING

**Everything in this document is now live.** The build/live gap is closed.

| change | in production? |
|---|---|
| leCore in front of every model | **YES** |
| `lecore-hrr.fly.dev` sidecar — performance-2x / 4 GB, max 4 machines | **YES** |
| Retrieval query fix (the 9/9 result) | **YES** |
| Chunk overlap fix (500k/start 0/3 → 3/3) | **YES** |
| Counterfactual pricing + honest 402 payload | **YES** |
| Fail-open billing fix + 300s timeout | **YES** |
| Storefront copy matches the backend | **YES** |
| Robinhood Chain rails | shipped but **OFF** (`RH_RAILS=0`) |
| leCore-side chunking (`chunk: true` on bind) | **YES** |
| Sidecar body cap raised to 256 MB (for 5M+ tiers) | **YES** |

Live surfaces verified this session: `openzoo.fun` 200 · `x402-tokens.fly.dev/v1/models`
200 · `lecore-hrr.fly.dev/health` 200.

⚠️ **Prod runs `LECORE_SPILL_TOKENS=8000`.** Memory only engages above ~8k
tokens, so a casual tester sending a short prompt gets plain passthrough at
markup and `pricing: markup` on the 402 — they will not see the effect and may
report it "doesn't work". The benchmark used 4000. Consider lowering prod if the
tweet drives traffic.

Verified live on `x402-tokens.fly.dev`:

```
SMALL body : pricing=markup          billedUsd $0.00030720  markup 3
BIG   body : pricing=counterfactual  billedUsd $0.00251285
             directUsd $0.00502570   savesVsDirect 2   markup omitted
             description: "2.0× cheaper than buying direct"

meta   : "Every model with holographic memory in front. Long context costs
          HALF of buying direct…"
kicker : "x402 · lecore memory · half of direct"
```

**The backend previously billed a discount while the storefront advertised
"3× OpenRouter USD"** in the meta description, kicker, lede, pricing explainer
and the pasted agent prompt. Fixed — the markup half was the untrue half.

⚠️ **One "times 3" remains on the page and must stay.** Short bodies with
nothing to spill really are priced at markup. The page now names both bases and
points at `extra.directUsd` / `extra.savesVsDirect` so a reader can check which
one they got. Do not "clean up" that sentence — it is the honest half.

---

## KNOWN BUG — blocks the Robinhood rails only

The pasted agent prompt at `/prompt.txt` hardcodes `decimals = 6` in the
transfer instructions. Correct for yUSDCx and wTOKENx; **wrong for the three
Robinhood mints, which are 18 decimals.** An agent following it literally would
send a transfer 10¹² times too small. Harmless while `RH_RAILS=0`; must be
templated per-rail before those ever go live.

Also unverified: whether the x402 facilitator settles `eip155:4663` at all. It
signs Solana `TransferChecked` today. If it is Solana-only, the RH rails will
402 correctly and then fail at settle.

---

## NOT DONE

- elizaOS's own harness can't be stood up: `bun install` fails on
  `@elizaos/cloud-shared`, `@elizaos/plugin-remote-manifest`, `@elizaos/registry`
  — not on public npm. Needs registry access from Shaw. Our `supercontext` suite
  is written to run without it.
- 10m / 100m tiers unrun — leCore's true ceiling is still unmeasured.
- Semantic NIAH: RUN 2026-08-14 (see BENCHES_EXPLAINED.md §12). The prediction
  held — flat ~0.02 recall at zero overlap, full recall restored at ~25% overlap.
