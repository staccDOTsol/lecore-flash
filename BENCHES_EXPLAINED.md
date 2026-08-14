# Every bench, three ways

Each one explained for a five-year-old, a smart eighteen-year-old, and Vitalik.
Status is honest: DONE means the number exists, RUNNING means it doesn't yet,
NOT BUILT means exactly that.

---

## 1. supercontext — needle past the window · **DONE**

**ELI5.** You hide one sentence inside a giant pile of boring sentences, then
ask "what did I hide?" The pile gets bigger and bigger until the robot says
"that's too much, I refuse." Our thing keeps answering after the robot quits.

**ELI18.** Needle-in-a-haystack, but the sweep continues past the model's
context limit. Three outcomes, not two: HIT (found), MISS (answered wrong),
UNRUNNABLE (the API refused the request). Most benchmarks only have two, which
lets you claim a "win" against a model that was never allowed to compete.

**ELI-Vitalik.** The scoring function is the contribution. Prior art conflates
capability ceiling with quality failure, so a memory system's win at n > window
is unfalsifiable — the baseline's score is undefined, not bad. Separating
UNRUNNABLE makes the comparison honest and, incidentally, caught our own runner
scoring an HTTP 200-with-error-body as MISS, which would have manufactured a win.

**Numbers.**
```
60k–500k : control HIT 26 | UNRUNNABLE 1 | 6,676,718 prompt tokens
           lecore  HIT 27 | UNRUNNABLE 0 |    68,057 prompt tokens
1M/2M/5M : control 0/6 HIT, 6/6 UNRUNNABLE at every tier
           lecore  6/6 HIT at every tier
```
Tokens the model reads stay flat: 60k corpus → ~1,458. 5M corpus → 3,401.

---

## 2. MTEB retrieval quality · **DONE**

**ELI5.** There's a standard exam that all the search robots take. We took it.

**ELI18.** MTEB is the standard retrieval benchmark. Shaw asked us to run it
instead of quoting our own homemade test. We ran five tasks with leCore's BM25.

**ELI-Vitalik.** nDCG@10 on BEIR-derived tasks. The point is external
validity — our own harness can be tuned to flatter us; MTEB can't.

**Numbers.** SciFact 0.6705 · ArguAna 0.4314 · NFCorpus 0.3167 · FiQA 0.2378 ·
SCIDOCS 0.1577. All at published-BM25 parity, ArguAna above it.

---

## 3. Embedding baselines, same harness · **DONE**

**ELI5.** We made the fancy robots take the *same* exam in the *same* room, so
nobody can say we cheated.

**ELI18.** Quoting our score against a *published* baseline compares two
different setups. So we ran MiniLM, bge-base and e5-large through our own
harness on the same tasks, same box.

**ELI-Vitalik.** Controls for harness variance. It also killed a flattering
result: against MiniLM we were 2–2, which looked like "competitive with
embeddings." Against a modern encoder it's 0–4.

**Numbers.**
```
             SciFact  ArguAna  NFCorpus  SCIDOCS
leCore BM25   0.6705   0.4314    0.3167   0.1577
MiniLM        0.6451   0.5017    0.3159   0.2164
e5-large      0.7221   0.4642    0.3715   0.2050
bge-base      0.7404   0.6375    0.3735   0.2172   <- wins everything
```
**Shaw was right. BM25 is a floor.**

---

## 4. Cost to first answer (+ HNSW) · **DONE**

**ELI5.** Before the fancy robot can search your book, it has to *read the whole
book first*. We don't. So we answer sooner.

**ELI18.** Latency-only comparisons skip index construction. A FAISS index does
not exist until an embedding model has processed every document. We measure
model load + index build + one query. Shaw correctly pointed out that flat FAISS
is brute-force and the real comparison is HNSW, so both are here.

**ELI-Vitalik.** Amortisation is the whole argument. Embedding is O(corpus)
one-time; BM25 posting-list construction is also O(corpus) but with a
~14× smaller constant and no model. HNSW changes query complexity to sub-linear
but does **not** touch the dominant term — graph build is ~0.3s on top of ~106s
of embedding. For a query-once-per-corpus workload the amortisation never
happens, which is precisely openzoo's shape.

**Numbers (quiet box).**
```
   tokens   docs |  leCore idx    q    TTFA |  flat idx    q    TTFA |  HNSW idx    q    TTFA
   50,000    597 |    0.05s  2.39ms  0.05s |  10.60s  1.02ms  12.98s |  10.60s 31.23ms 13.02s
  200,000   2388 |    0.57s  0.86ms  0.57s |  42.38s  0.24ms  43.17s |  42.41s 31.03ms 43.23s
1,000,000  11940 |   13.31s  4.86ms 13.32s | 182.03s  0.65ms 182.90s | 182.28s 35.83ms 183.19s
```
**13.7× faster to first answer at 1M. This is the one axis we clearly win.**

---

## 5. 303M matched pair — HRR vs softmax · **DONE (negative)**

**ELI5.** We built the same robot twice. The only difference was how it pays
attention. The normal one learned better.

**ELI18.** Two 303M language models, identical data (5,000,002,551 tokens),
identical seed, schedule and step count, RoPE in both arms. Only the attention
operator differs: softmax vs gated-HRR (a linear recurrence).

**ELI-Vitalik.** This answers the POSTMORTEM's stated open question — whether
the ~14% from-scratch quality cost measured at 12M params narrows with scale.
It did not; it widened to 41.5%. HRR buys O(T) cost and a fixed-size state, and
this is the price at 303M/1B.

**Numbers.**
```
softmax : val_loss 3.1902 | bpb 4.6025
hrr     : val_loss 4.5138 | bpb 6.5120     -> 41.5% worse
```
Also corrected: HRR is **3.0× slower per token, not 11×** as the old card
implies (151,269 vs 50,797 tok/s), after wiring the repo's Triton scan — which
itself gave 10.2× (4,964 → 50,597) and cut memory 74.9 → 41.8 GB.

**Caveats I own:** both arms undertrained (1B tokens ≈ 1/6 Chinchilla-optimal),
zero hyperparameter tuning (the LR was chosen for softmax), and I ran
torch.compile on softmax but not HRR — that doesn't change the math but it's an
asymmetry I introduced. The Vast rerun below fixes all three.

---

## RUNNING

### 6. Assimilate an embedder, MTEB before vs after
**ELI5.** Squeeze the fancy robot smaller and check it still passes the exam.
**ELI18.** Run Unicron's Marchenko-Pastur filter over bge-base's weights, then
re-run MTEB on the filtered model. RMT says untrained weights follow the MP
bulk; training pushes real structure out of it, so you can drop the bulk.
**ELI-Vitalik.** Spectral compression with an eval gate. The library's own
contract: *"assimilation without that measurement is narrative."* On Qwen3.5-9B
every projection was heavy-tail passthrough and the filter correctly did
nothing, so the expected result here is ~no change and the real lever is
requantization.

### 7. 9B requantize
Per-tensor bit width chosen by measured perplexity at a +1% budget. Landing at
**~3 bits/weight** vs bf16's 16 → 18.00 GiB should become ~4 GiB. At 241/369.

### 8. leCore-in-front (BM25 → embedder rerank)
**ELI5.** Cheap robot picks 200 pages, expensive robot reads only those.
**ELI18.** First-stage candidate generation; the corpus is never embedded.
**ELI-Vitalik.** Already looks dead: 13.7 *seconds* per query even at 1M, because
you move O(corpus) embedding to O(pool × queries). Only pays if pool ≪ corpus
*and* queries are few — a narrower window than it first appears.

### 9. Vast rerun — the honest 303M
Fixes all three caveats above: symmetric compile (OFF on both), an LR sweep for
HRR (3e-4 / 6e-4 / 1.2e-3), then a matched run at **6B tokens** instead of 1B.
Triton scan verified on A100 at 0.9 ms/call before committing.

---

## 10. Adversarial near-match / collision test · **DONE (negative — this one hurt)**

**ELI5.** Before, the hidden sentence was the *only* one that said "vault code,"
so finding it was easy — a robot that just checks "does this page contain the
words" wins every time. So we added a hundred *fake* vault-code sentences. Now
our thing usually grabs a fake one.

**ELI18.** Cotten asked for this twice. Our filler shared zero vocabulary with
the query, so BM25 scored every non-needle document at exactly 0.0 and won by
walkover. We salted the haystack with decoys carrying the **full** query
vocabulary but not the answer — *"the vault access code was rotated last
quarter"*, *"do not share the vault access code with contractors"*, and the
nastiest one, *"Archived: previous vault access code was MALLARD-0000-TULIP"*,
which is a code-shaped wrong answer.

**ELI-Vitalik.** The control row is the finding. A dumb exact-substring counter
with no idf, no length normalisation and no saturation scores **P@1 = 1.00** on
the zero-decoy corpus — identical to leCore. A benchmark a substring counter
aces is not measuring a ranker; it is measuring the corpus's lexical
confusability, which was ~zero. Once decoys carry the query terms, ranking must
separate *contains the answer* from *is about the answer*, and a bag-of-words
model has no representation for that distinction. The negative mean margins
below say the best decoy **outscores** the needle.

**Numbers** (200 docs, 32 seeds/cell, scattered decoys = the hard case,
k=8 because that is production's default `top_k`).
```
decoys   leCore P@1   leCore R@8   floor R@8   mean rank   margin
     0        1.00         1.00        1.00         1.00      n/a   <- floor also 1.00
     2        0.19         1.00        1.00         2.09   -0.014
     5        0.25         1.00        1.00         3.06   -0.008
    10        0.09         0.91        0.78         5.69   -0.348
    25        0.03         0.22        0.28        11.97   -0.444   <- breaks here
    50        0.03         0.12        0.16        23.47   -0.536
   100        0.06         0.25        0.03        34.62   -0.533
```
**Precision@1 dies at TWO decoys** — 1.00 → 0.19. The operating envelope is
recall, not precision: at production k=8 the answer still reaches the model's
context up to ~10 competing passages (R@8 0.91) and **breaks between 10 and
25** (0.22). Past that the answer is not in the context at all, so no amount of
model quality recovers it.

**What survives.** leCore's BM25 is genuinely ranking, not guessing: `tied@top`
is ~1.0 for leCore versus 5–85 for the substring floor, so the floor's
occasional "wins" are argsort index luck while leCore's are real separation. At
100 decoys, half-clustered, leCore puts the needle at mean rank 6.66 with R@20 =
1.00 against the floor's 31.22 and 0.28 — a 4.7× separation. And clustering
*helps* (P@1 1.00 at 5 decoys clustered vs 0.25 scattered) because a clustered
decoy lands inside the needle's own chunk instead of competing with it.

**The honest reading.** Our headline NIAH number was inflated by vocabulary
isolation. The lexical stage cannot be the last stage: this needs a reranker
over the top-k, or the retrieval claim must be scoped to corpora with low
lexical confusability and stated as recall@k, never precision@1.

---

## NOT BUILT

### 11. LM NIAH on the 303M pair
Script written, not run. Tests length robustness of the *operator* now that both
arms have RoPE — the confound the POSTMORTEM flagged.

### 12. Latency reconciliation with Cotten
He measures 518 ms, we measure 0.2–4.5 ms. A 100× gap is too large to leave as
"we disagree." Our hypothesis: he timed the deployed sidecar (HTTP hop + the
dense VSA encoder now shown to be dead weight), not leCore's BM25. Unverified.

---

## Scorecard on the counterclaims

| claim | verdict |
|---|---|
| Shaw: BM25 is not SOTA | **CONFIRMED** — bge-base 4/4 |
| Shaw: compare against HNSW, not flat | **CONFIRMED** — HNSW is sub-linear as stated |
| Shaw: embeddings = quality, ANN = performance | **CONFIRMED** — exactly the split found |
| Cotten: leCore recall below FAISS | **CONFIRMED** — our dense arm was 0.416 |
| Cotten: test adversarially, with near-matches | **CONFIRMED, and it cost us the headline** — P@1 1.00 → 0.19 at two decoys; the zero-decoy corpus is aced by a substring counter |
| Moose: you're ignoring leCore | **CONFIRMED twice** — chunker and encoder both hand-rolled |
| Cotten: 518 ms per query | **NOT REPRODUCED** — 100× gap, unresolved |
| implied: embeddings win everywhere | **REFUTED on cost** — 13.7× index, 13.32s vs 182.90s TTFA |

**We confirmed more counterclaims than we refuted, and the adversarial bench
took the retrieval-quality claim off the table entirely.** What is left is one
narrow, real product claim: **cost to first answer**, 13.7× at 1M tokens. The
supercontext result still stands as *"we answer where the model cannot run at
all"* — a capability claim, not a quality one — and only on corpora with low
lexical confusability, which is now a measured caveat rather than an assumption.
