# HANDOFF TO CLAUDE CODE

Written 2026-08-14. Everything a fresh agent needs to pick this up cold.
Read `.claude/wiki.md` too — it holds the durable landmines and is re-injected
each session. This file is the narrative; the wiki is the rulebook.

---

## 0. THE ONE THING TO GET RIGHT

**We are not claiming to be better. We claim: much cheaper, and usable at
context lengths where the alternative cannot run at all.**

Every framing decision follows from this. A counterclaim that is CONFIRMED is
only a *defeat* if it contradicts something we actually asserted. bge-base
beating us on nDCG is **the trade, priced in from the start** — not a loss.

Multiple times this project drifted into scoring itself against a
precision-retrieval thesis it never held, and had to be pulled back. Do not let
it drift again. Concretely: the adversarial bench did **not** kill the thesis.
It killed the *precision-retrieval* thesis and revealed a **cost/recall
tradeoff** in its place — we recover recall by raising `top_k` (buying more
context), which is the exact axis we are cheap on.

Honesty is the product's credibility, and publishing what went against us is a
feature, not damage control. Never delete a negative result, soften a measured
number, or state something unmeasured without labelling it unmeasured.

---

## 1. LIVE SURFACES

| Surface | What | Notes |
|---|---|---|
| `benches.openzoo.fun` | Benchmarks dashboard | Vercel project **`lecore-benches`**. Source: `benches-site/index.html` |
| `openzoo.fun` | x402 token gateway | Grok owns the frontend |
| `x402-tokens.fly.dev` | Payment/quote backend | `X402_DISCOUNT=0.1` is LIVE |
| `lecore-hrr.fly.dev` | HRR sidecar | performance-2x/4GB, iad, ~$3.50/mo |
| `github.com/staccDOTsol/supercontext` | Public repro repo | MIT, has the benches + results JSON |
| `huggingface.co/staccs` | Model cards | `lecore-hrr-gpt2` holds the 303M artifacts |

**Do not** deploy to a project named `site` — see §6 landmines.

---

## 2. BENCHMARK STATE

### DONE — numbers exist and are published

**Cost to first answer** (`cost_bench.py`) — the one unambiguous win.
```
   tokens   docs |  leCore idx    q   TTFA |  flat idx   TTFA |  HNSW idx   TTFA
   50,000    597 |    0.05s 2.39ms  0.05s |  10.60s   12.98s |  10.60s   13.02s
  200,000   2388 |    0.57s 0.86ms  0.57s |  42.38s   43.17s |  42.41s   43.23s
1,000,000  11940 |   13.31s 4.86ms 13.32s | 182.03s  182.90s | 182.28s  183.19s
```
**13.7× faster to first answer at 1M.** HNSW makes *queries* sub-linear but does
not touch the dominant term — graph build is ~0.3s on top of ~182s of embedding.

**MTEB retrieval quality** — we lose, and that is the trade.
```
             SciFact  ArguAna  NFCorpus  SCIDOCS
leCore BM25   0.6705   0.4314    0.3167   0.1577
MiniLM        0.6451   0.5017    0.3159   0.2164
e5-large      0.7221   0.4642    0.3715   0.2050
bge-base      0.7404   0.6375    0.3735   0.2172   <- wins 4/4
```

**Past the model's window** (`suites/supercontext/`) — the capability claim.
Scored three ways (HIT / MISS / **UNRUNNABLE**), never two. 60k–500k: control
26 HIT / 1 UNRUNNABLE on 6,676,718 prompt tokens; leCore 27 HIT / 0 on 68,057.
At 1M/2M/5M the control is 0/6 HIT and 6/6 UNRUNNABLE at every tier; leCore 6/6
HIT. Tokens the model reads stay flat (60k corpus → ~1,458; 5M → 3,401).

**Adversarial near-match** (`adversarial_bench.py`) — the bench that landed.
The control row is the finding: a **dumb exact-substring counter scores
precision@1 = 1.00** on the zero-decoy corpus, identical to leCore. A benchmark
a substring counter aces measures corpus lexical confusability, not a ranker.
With decoys carrying the full query vocabulary (32 seeds/cell, scattered, k=8):
```
decoys   P@1    R@8    mean rank   margin
     0   1.00   1.00        1.00      n/a
     2   0.19   1.00        2.09   -0.014
    10   0.09   0.91        5.69   -0.348
    25   0.03   0.22       11.97   -0.444   <- breaks
   100   0.06   0.25       34.62   -0.533
```
**…and the fix is to buy more context.** Sweeping `top_k`:
```
competing |  R@8   R@16   R@24   R@32   R@48   R@64
       25 | 0.22   0.97   1.00   1.00   1.00   1.00
       50 | 0.12   0.25   0.31   0.97   1.00   1.00
      100 | 0.25   0.34   0.34   0.41   0.50   1.00
```
Recall is fully recoverable at every level; required k ≈ the number of competing
passages. k=8→64 is 8× tokens (68,057 → ~544k), still **12.3× fewer than the
control's 6,676,718**. What survives on quality: `tied@top` ≈1.0 for leCore vs
5–85 for the floor, so the floor's wins are argsort index luck and leCore's are
real separation.

**303M matched pair — HRR vs softmax** (negative).
Identical data (5,000,002,551 tokens), seed, schedule, step count, RoPE both
arms; only the attention operator differs.
```
softmax : val_loss 3.1902 | bpb 4.6025
hrr     : val_loss 4.5138 | bpb 6.5120   -> 41.5% worse
```
The POSTMORTEM's open question ("does the ~14% from-scratch gap narrow at
scale?") is answered: **it widened to 41.5%.** Also corrected: HRR is **3.0×
slower per token, not 11×** (151,269 vs 50,797 tok/s) after wiring the repo's
Triton scan, which alone gave 10.2× (4,964→50,597) and cut memory 74.9→41.8 GB.
Caveats we own: both arms undertrained (1B tokens ≈ 1/6 Chinchilla), zero LR
tuning, torch.compile on for softmax and off for HRR.

### RUNNING (as of writing)

- **9B requantize** — `assimilation/run.py --model Qwen/Qwen3.5-9B --requantize`,
  7.3h in on pod `lecore-303m-hrr-vs-softmax`. Target ~3 bits/weight (18.00 GiB → ~4 GiB).
- **leCore-in-front** — `mteb_lecore_front.py`, 2.2h in on the same pod. Early
  read is that it is dead: 13.7 *seconds* per query at 1M because it moves
  O(corpus) embedding to O(pool × queries).
- **Shotgun bench** — `shotgun_bench.py` on `bench-mteb`, SciFact/NFCorpus/ArguAna.
  NEW and unfinished; see §3.

### NOT BUILT — and these are the two that matter

1. **Real semantic near-matches.** The §adversarial decoys are *templated
   strings*. Real corpora contain genuinely topically-adjacent passages (a
   SciFact claim has dozens of papers on the same protein differing in
   conclusion). Whether recall-recovers-with-k survives real confusability is
   **unmeasured**, and it is the thing that could still break the cost/recall
   tradeoff. `shotgun_bench.py` was written to answer exactly this.
2. **Does a bigger k eat the cost win?** Raising k multiplies retrieved tokens.
   8× k leaves 12.3× headroom on *one* corpus size; the **crossover point is
   unmeasured**.
3. LM NIAH on the 303M pair — `lm_niah_bench.py` written, never run.
4. Latency reconciliation with Cotten — he measures 518 ms, we measure 0.2–4.9 ms.
   A 100× gap left as "we disagree" is not acceptable. Hypothesis: he timed the
   deployed sidecar (HTTP hop + the dead VSA encoder), not leCore's ranker.
   **Unverified.**
5. elizaOS PR — never opened.

---

## 3. `shotgun_bench.py` — the unfinished centerpiece

`/Users/stacc/claude/supercontext/shotgun_bench.py`. Re-scores every retrieval
claim on **recall@k at high k** instead of nDCG@10 / precision@1, because
precision was never the product. Loads real BEIR corpora + qrels via mteb 2.18,
runs leCore BM25 vs bge-base / e5-large / MiniLM / bge-HNSW, and reports
`hit@k` (≥1 relevant in top-k — what the model actually experiences) alongside
`recall@k` (the comparable literature number). Computes the **crossover k**
where leCore matches bge-base's hit@10, and tokens-at-k so the tradeoff is
priced rather than asserted.

Guards already in it: official prompt prefixes for bge/e5 (running them bare is
a known handicap and would be a fake win); HNSW over the *same* bge vectors as
exact flat so its recall delta isolates the ANN approximation.

**Status: runs, not finished.** Known issues:
- Segfaults (exit 139) on macOS when faiss and torch are both imported —
  OpenMP clash. Partially mitigated with `KMP_DUPLICATE_LIB_OK`; the real fix is
  to use numpy matmul for the flat path and keep faiss for HNSW only.
- On `bench-mteb`, torch is cu130 against driver 12.8 → `cuda=False`, so it
  embeds on CPU. Slow but correct.

---

## 4. INFRASTRUCTURE

### RunPod — $156.85, burning $7.57/hr → **~20.7h runway**

| pod | GPU | $/hr | state |
|---|---|---|---|
| `bench-mteb` | L40S | 0.99 | shotgun bench, CPU-only torch (driver 12.8 vs cu130) |
| `lecore-303m-hrr` | H100 | 3.29 | 303M HRR training **finished**; deps being installed |
| `lecore-303m-hrr-vs-softmax` | H100 | 3.29 | 9B requantize + `mteb_lecore_front` |

### Vast — **$474.78 credit, ZERO instances**

All boxes gone. The money is sitting unused while RunPod runs a 20-hour clock.
Preferred plan: spin Vast for heavy sweeps, free RunPod's runway.

### Checkpoints — SAFE, verified on the Hub

`staccs/lecore-hrr-gpt2` contains `runs303/hrr/final.pt`, `final_hrr.json`,
`log_hrr.json`, `runs303/softmax/final.pt`, `latest.pt`, `RESULTS_303M.md`.
Missing only the softmax metrics JSONs (`final_softmax.json`, `log_softmax.json`)
— those exist locally at `/Users/stacc/claude/supercontext/303m-results/`.
**This matters**: checkpoints were lost twice earlier in this project by
destroying boxes. Verify the Hub before terminating anything.

---

## 5. WHERE THINGS LIVE

```
/Users/stacc/New Folder With Items/     <- this repo
  BENCHES_EXPLAINED.md                  <- prose source of truth, ELI5/ELI18/ELIVitalik
  benches-site/index.html               <- the dashboard (hand-authored, NOT generated)
  HANDOFF_TO_CLAUDE_CODE.md             <- this file
  .claude/wiki.md                       <- durable landmines, re-injected each session
  .claude/agents/benches-site.md        <- agent that maintains + redeploys the dashboard
  hrr-context/service/{server,rank}.py  <- the deployed sidecar

/Users/stacc/claude/supercontext/       <- all benchmarks
  adversarial_bench.py  shotgun_bench.py  cost_bench.py
  mteb_lecore*.py  mteb_baseline.py  lm_niah_bench.py  assimilate_encoder.py
  suites/supercontext/{corpus,run,sweep}.py
  303m-results/{final_softmax,log_softmax}.json

/Users/stacc/core/leCore/               <- Moose's library (holographic/)
/Users/stacc/Downloads/benches-redesign-with-dark-editorial-styling/
                                        <- Claude Design bundle for the dashboard redesign
```

**`BENCHES_EXPLAINED.md` and `benches-site/index.html` are NOT generated from
each other. When a number changes, edit BOTH.**

---

## 6. LANDMINES

**`vercel deploy` auto-links by DIRECTORY NAME.** Deploying from `/tmp/site`
silently linked to the existing `site` project (= holdsum.lol) and repointed its
domains; `--yes` answers the "link to existing?" prompt *yes*. Recovery:
`vercel rollback <previous-prod-url> --yes`. Always deploy from a uniquely-named
dir and check `vercel alias ls` first.

**Host load contaminates every timing number.** Load average was 55 on
`bench-mteb` and **157** on the third pod. BM25 index time measured 27.9s there
vs 17.0s locally on the identical corpus. Recall/quality numbers are
deterministic and fine; **any latency or index-build number off a loaded box is
unusable.** An earlier cost-bench run had to be discarded for exactly this.

**The dense VSA encoder is dead and was removed from prod recall.** MTEB
SciFact: dense-only 0.4160 vs BM25 0.6705. Fusion degrades monotonically
(w_dense 0.05→0.6596, 0.15→0.6307, 0.30→0.6057). Do not reintroduce it.

**`chunk_text` loses 8/86 needle offsets (9%)** on input with no paragraph
breaks; 0/86 with paragraphs. Report upstream to Moose.

**`rank.py:263-327` is unreachable** (dead code after `return out` at line 261).

**Production `top_k` defaults to 8 and hard-caps at 32.** DONE 2026-08-14:
raised to default 16 / cap 128 in `hrr-context/service/server.py` and deployed
to `lecore-hrr`; verified live (48 items returned at top_k=64). Remaining:
`x402-tokens` still passes `LECORE_TOP_K=8` as its own default — bump it there.

**`X402_DISCOUNT=0.1` is LIVE.** Pricing ratchets one way; hard to raise later.

**RH rails are OFF** (`RH_RAILS=0`). Facilitator support for eip155:4663
UNVERIFIED. `/prompt.txt` hardcodes `decimals = 6`, wrong for 18-decimal RH mints.

**Moose's `assimilation/run.py` breaks on sentence-transformers repos** —
`IsADirectoryError` on `1_Pooling`; also requires an HF repo id, rejects local
paths. `assimilate_encoder.py` calls the library directly to work around it.

**Empty POST `{}` to RunPod creates a pod** (schema has `required: None`). Cost
$0.58 once. Read the schema before POSTing.

**Never `pkill -f <name>`** on a pod — it killed tmux and the agent's own SSH
shell. Use the bracket trick: `pkill -f '[t]rain303'`.

**This repo's path contains spaces.** Quote every path in Bash.

**A `bash-guard` hook blocks piping build/deploy commands into `head`/`tail`/`grep`**
because the pipeline reports the filter's exit status. Re-running the *identical*
command passes (acknowledged for 24h).

---

## 7. IMMEDIATE NEXT ACTIONS, IN ORDER

1. **Implement the dark editorial redesign** of `benches-site/index.html` from
   `/Users/stacc/Downloads/benches-redesign-with-dark-editorial-styling/project/leCore Benchmarks.dc.html`.
   It already carries the corrected copy. Design tokens: bg `#0a0b0d`, panel
   `#0d0f12`, hairline `#1c2027`, text `#e8e6e1`/`#f4f2ec`, muted
   `#9aa0a8`/`#7d838c`/`#6d737c`, accent lime `#d8ff4f`, negative `#ff7a55`;
   Instrument Serif display, IBM Plex Sans body, IBM Plex Mono numerals.
   **Every element needs a unique `data-*` attribute** (enforced by a hook).
2. **Finish `shotgun_bench.py` on real corpora** — this answers both open
   questions and is the highest-value measurement left.
3. **Raise production `top_k`** default and cap in `hrr-context/service/server.py`.
   The adversarial result says the shipped default drops the answer.
4. Spin Vast (money is idle) and free the RunPod runway.
5. Push the two softmax metrics JSONs to the Hub to complete the 303M record.
6. Latency reconciliation with Cotten — the 100× gap is the last open counterclaim.

---

## 8. THE PEOPLE

- **@shawmakesmagic (Shaw)** — asked for MTEB, then for HNSW rather than flat
  FAISS. Correct on both. His framing "embeddings are quality, search is
  performance" is exactly the split we found, and we compete on a third axis.
- **@CottenIO (Cotten)** — asked for FAISS comparison and, twice, for
  adversarial near-match testing. The second ask is the one that landed hardest.
  Also reports 518 ms/query, which we cannot reproduce.
- **Moose** — author of leCore. Told us twice we were ignoring his library while
  hand-rolling chunkers and encoders. Both times correct. `CAPABILITIES.md` in
  the leCore checkout is the contract; read it before writing retrieval code.
