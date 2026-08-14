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
900k–5M  : control HIT 5  | UNRUNNABLE 19 | 4,836,442 prompt tokens
           lecore  HIT 24 | UNRUNNABLE  0 |    80,300 prompt tokens
           (900k is the last tier the control can still run: 5/6 HIT there)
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

### 10b. …and the fix is to buy more context, which is the entire pitch

**We were never trying to out-rank bge-base.** The claim is cheaper and longer,
not better. So the right response to "the answer fell to rank 12" is not a
better ranker — it is a bigger `top_k`. Sweeping it:

```
competing passages |  R@8   R@12   R@16   R@24   R@32   R@48   R@64
              25   | 0.22   0.31   0.97   1.00   1.00   1.00   1.00
              50   | 0.12   0.12   0.25   0.31   0.97   1.00   1.00
             100   | 0.25   0.31   0.34   0.34   0.41   0.50   1.00
```
**Recall is fully recoverable at every decoy level measured.** The required k is
roughly the number of competing passages (25→24, 50→48, 100→64).

**And we can afford it.** Going k=8 → 64 is 8× the retrieved tokens: 68,057 →
~544k on the 60k–500k sweep, still **12.3× fewer than the control's 6,676,718**.
Precision@1 was never the product; the product is that the answer is in the
context at a cost the alternative cannot match.

**The honest limit.** This is a scaling relationship, not a free lunch: token
cost grows with the number of *confusable* passages. That is a property of the
query, not of corpus size — but whether confusability grows with corpus size is
**not measured here**, and it is the thing that would break this. That bench
has since run on real corpora — §11 below: recall recovers within k ≤ 64 on all
three BEIR sets. Corpus-size scaling beyond ~8.7k docs is still open. And §12
now marks the lever's hard boundary: k-recovery requires at least one shared
content word — at measured zero question–answer overlap, recall is flat (~0.02)
no matter the k.

**What changed.** Production defaulted to `top_k=8` and hard-capped at 32 —
both too low; the cap alone foreclosed the 100-decoy case. Fixed and deployed
2026-08-14 (`hrr-context/service/server.py`: default 16, cap 128; verified live
with a 48-doc recall at `top_k=64`). Still open: the zoo backend passes its own
`LECORE_TOP_K=8`, so callers through that path do not get the headroom yet.

---

## 11. Shotgun on real corpora — BEIR crossover · **DONE**

**ELI5.** Last time we hid fake look-alike sentences that we wrote ourselves.
This time we used three real libraries where lots of pages genuinely sound
alike, and asked: if our robot is allowed to bring back a bigger pile of pages,
does the right page end up in the pile? Yes — the pile just has to be a few
times bigger than the fancy robot's pile.

**ELI18.** §10b showed recall recovers with k against *templated* decoys, which
left an honest caveat: unmeasured on real corpora. So: three BEIR corpora with
real judged queries (SciFact, NFCorpus, ArguAna), leCore BM25 against
GPU-embedded baselines (bge-base, e5-large, MiniLM, plus bge-HNSW) in the same
harness, hit@k swept k = 1 → 200. The question is the **crossover**: at what k
does leCore's hit@k reach what bge-base delivers at k=10?

**ELI-Vitalik.** The claim under test is the cost/recall tradeoff, not ranking
quality. Real topically-confusable corpora are the case the templated bench
could not speak to — and they land at *gentler* k than the worst-case decoys
(crossover 32–64, vs k ≈ number of competing passages up to 100 in §10b). The
sellable number is cost-per-hit without a GPU or an embedding pass, priced in
retrieved tokens — the axis we are cheap on.

**Numbers** (clean Vast RTX 4090, load avg 1.5; GPU embedding for baselines).
```
corpus     docs/queries   bge hit@10   leCore hit@10   crossover k   leCore hit@k   token cost
SciFact    5,183 / 300        0.883         0.820          k=64          0.893      6.4× · ~17,857 tok/q
NFCorpus   3,633 / 323        0.746         0.681          k=32          0.755      3.2× · ~9,725 tok/q
ArguAna    8,674 / 1,401      0.884         0.685          k=48          0.894      4.8× · ~10,431 tok/q
```

**The honesty guard.** Raising k helps the embedders too: give bge-base the
same k=64 and it scores **0.950 / 0.854 / 0.991** on the three corpora. This
bench does not show parity; it shows the recall-recovery lever survives real
corpora and what it costs — 3.2–6.4× tokens to match bge's k=10. The sellable
number is cost-per-hit, never "we catch up."

**More fine print I own.** bge-HNSW matched exact flat search on every corpus
(identical on SciFact and ArguAna, within 0.007 hit on NFCorpus) — no ANN
recall loss to exploit at these sizes. And on this box the embedders' *index
build* was as fast or faster than our BM25 build (bge 11.3–15.5 s on GPU vs
leCore 15.8–50.5 s on CPU): the §4 cost-to-first-answer win assumes no GPU.

**Prod fit.** Production default is `top_k=16`, cap 128 (shipped 2026-08-14).
Every crossover k measured here (32–64) sits inside the cap; the old cap of 32
would have foreclosed SciFact's k=64 outright.

---

## 12. Semantic NIAH — zero lexical overlap · **DONE (negative at J=0 — the honest limit)**

**ELI5.** Before, our questions always shared at least one word with the hidden
sentence. This time we asked questions that share *no* words with it at all —
like hiding "the dog is brown" and asking "what colour is the puppy?" Our robot
cannot find it, even when it brings back a huge pile of pages. But if the
question shares even a few words, it finds it perfectly again.

**ELI18.** The loss, plainly: **leCore's ranker is lexical; a question sharing
zero vocabulary with its answer defeats it, and buying more context does not
help.** 64 needle/question pairs per overlap level (Qwen2.5-7B-generated, then
gate-*enforced* in code: stemmed content-token sets must not intersect, no two
content tokens may share a 4-char prefix, no shared numeric token; rejects
counted and published — 65 stem / 15 prefix / 8 digit at L0). Needles embedded
in ~222k tokens of real fineweb prose (~1.9k chunks), 3 positions × 2 seeds,
the deployed 600-char chunker, 0 needles destroyed. At measured Jaccard 0.000,
lecore-bm25 is R@8 = 0.005 → R@64 = 0.023 — **flat**. Raising k recovers
nothing here, unlike §10b/§11, because there is no lexical anchor to rank on.

**ELI-Vitalik.** The measured boundary: **the cliff is at exactly zero — one
shared content word in four restores full recall at deployed k, ahead of
bge-base.** At mean measured overlap J=0.257, lecore-bm25 is 0.96@8 → 1.00@64
vs bge-base's 0.88@8 → 0.97@64. At J=0.476 everything saturates ~1.00. This
**bounds the §10b/§11 recall-recovers-with-k story**: the k lever works when
any lexical anchor exists; it does not exist at zero overlap. Two more honest
readings: even the semantic reference struggles at J=0 (bge-base 0.85@64, not
1.0), and the leCore VSA arm's 0.10@64 is position-skewed (0.16/0.10/0.03
start/middle/end) — argsort luck, not retrieval.

**Numbers** (384 trials at J=0, 378 at the other levels; fineweb ~222k tok/seed).
```
overlap (measured J)   system        R@8     R@16    R@32    R@64
0.000                  lecore-bm25   0.005   0.005   0.008   0.023  <- FLAT: k recovers nothing
                       lecore-vsa    0.008   0.023   0.052   0.096  <- position-skewed = argsort luck
                       bge-base      0.615   0.706   0.784   0.846  <- the reference struggles too
0.257 (~25%)           lecore-bm25   0.958   0.987   0.995   1.000  <- ahead of bge at every k
                       bge-base      0.881   0.913   0.958   0.968
0.476 (~50%)           lecore-bm25   1.000   1.000   1.000   1.000
                       bge-base      0.942   0.958   0.966   0.976
```

**Caveat to carry.** The no-shared-digit rule sometimes forces L0 questions to
*alter quantities* (a "50 new sensors" needle asked as "30 extra devices").
Fine for retrieval scoring — only chunk identity is scored — but the L0 pairs
are not quotable as QA pairs.

---

## 13. LM NIAH on the 303M pair · **DONE (negative, small)**

**ELI5.** We hid a secret code in the text and asked each robot to say it back.
The normal robot manages it for short texts, then forgets. Our robot never
manages it at any length.

**ELI18.** Logit-margin scoring: plant "The secret code is XXXX" at
start/middle/end of filler, then compare log P(true code token) vs a random
wrong code at the final position — >0 means the needle won. 3 seeds/cell, both
arms RoPE, training block 1024. Softmax retrieves inside training length
(margins +4.8 to +5.8 at 512, +1.3 to +4.9 at 1024), decays at 2048 (+0.1 to
+1.7), is dead by 4096 (≈+0.1) and 8192 (negative). **HRR never localizes at
any length** (−0.60 to +0.16 across the whole sweep).

**ELI-Vitalik.** HRR's lone positive cells (+0.16 at 8192) are
position-INSENSITIVE — near-identical at start/middle/end (0.159/0.159/0.151)
— a uniform bias toward the answer token, not retrieval. At 8192 the honest
read is *both arms fail*.

**Numbers** (logit margin, true vs distractor; >0 = needle recovered).
```
  ctx | softmax  start/mid/end   |   hrr  start/mid/end
  512 |  +4.84  +4.82  +5.79    |  -0.05  -0.05  +0.06
 1024 |  +1.33  +4.85  +4.71    |  -0.14  -0.14  -0.10
 2048 |  +0.13  +1.72  +0.47    |  -0.28  -0.28  -0.28
 4096 |  +0.13  +0.07  +0.08    |  -0.59  -0.59  -0.60
 8192 |  -0.31  -0.30  -0.37    |  +0.16  +0.16  +0.15   <- position-insensitive: bias, not retrieval
```

**Mandatory caveat.** The pair is **not loss-matched** (hrr val 4.5138 vs
softmax 3.1902 — 41.5% worse), so this confounds the operator with plain LM
quality: a worse language model fails NIAH for reasons that have nothing to do
with attention. A matched-loss rerun is in flight; §5's caveats apply in full.

---

## 14. VSA/_Index profile — Cotten's request · **DONE (the VSA's first outright win, losses republished)**

This bench exists because a critic asked. @CottenIO, publicly: *"rewrite the
benchmark so it never skips to BM25; always profile the VSA over 1024d and pay
attention to _Index — btw the _Index wrapper isn't optimized."* So the pure VSA
path is now a first-class, never-skipped row, and every number ships regardless
of direction. It also closes the old §14 (latency reconciliation), which was
NOT BUILT until this run.

**ELI5.** A person on the internet said "you keep benchmarking your backup
robot — test the weird one, and by the way its front door is slow." He was
right about the door: the math inside takes a blink, but the door rebuilds
itself every single time someone knocks. And behind the door, the weird robot
turned out to be the only one that doesn't grab look-alike fakes.

**ELI18.** Three findings. (1) **Latency decomposition** at 100k docs × 1024d
on CPU: the raw f32 matmul floor is ~4.8 ms; a *prebuilt* `Index.nearest`
answers warm in 2–16 ms depending on k; the **deployed sidecar wrapper takes
20.5 s** because it rebuilds the HoloForest on every query — the one-time
forest build is 19.6–20.4 s, i.e. essentially all of it, ~4,200× the floor.
Cotten's independently measured 518 ms sits 40× *below* our deployed number:
his complaint was charitable. The fix is a cache (build the forest once at
bind); it is shipping now — the 20.5 s stands as the deployed number until the
cached path is re-measured. (2) **The VSA wins the adversarial bench** — the
same decoy corpus that broke BM25 in §10. (3) **The VSA's losses reproduce
unfiltered** — SciFact 0.4160, semantic J=0 R@64 = 0.0964, identical to the
recorded numbers.

**ELI-Vitalik.** The decomposition separates algorithm from deployment: the
operator (bundled-atom cosine over a forest of leaves) costs milliseconds; the
19.6 s is amortizable state being recomputed per query — an engineering defect,
not an algorithmic one, and now the third such config-class bug these benches
have found (top_k=8, cap 32, per-query rebuild). The adversarial result is the
interesting one: idf-weighted *dense* superposition degrades gracefully under
term-collision where BM25's scoring is exactly inverted by it — P@1 0.81 vs
0.19 at two scattered decoys, and at 25 scattered decoys the VSA still gets
the needle into a k=8 context 69% of the time vs BM25's 22%. Clustered decoys
cost it nothing (P@1 = 1.00 throughout). This is not "VSA is good now" — its
ranking generality (SciFact) and zero-overlap semantics (J=0) are still losses,
republished below.

**Numbers — latency, 100k docs × 1024d, Apple M5 Pro CPU.**
```
raw f32 matmul+argmax (math floor)      4.8 ms   p50 (3.7 ms single-thread arm)
Index.nearest, prebuilt forest, warm    2.3 ms   k=1  ·  15.7 ms  k=64
forest build (one-time)                19.6–20.4 s
@CottenIO independent measurement     518   ms
deployed wrapper (rank_stored top-8)  20,536 ms  = per-query rebuild, ~4,200× floor
encoder (item_vector, 600-char chunk)   0.72–0.87 ms/chunk  (~1,150–1,380 chunks/s)
```
At 1k docs the auto index is exact and the wrapper is 2–4 ms; at 12k the forest
kicks in and the wrapper is already 1.7–2.3 s. The rebuild dominates everywhere
the forest exists.

**Numbers — adversarial, same protocol as §10** (800 lines, 32 seeds/cell,
k=8, scattered = the hard case).
```
decoys   arrangement   VSA P@1   BM25 P@1   VSA R@8   BM25 R@8   VSA margin   BM25 margin
   0     —               1.00       1.00      1.00       1.00        n/a          n/a
   2     scattered       0.81       0.19      1.00       1.00      +0.059       -0.014
  10     scattered       0.09       0.09      1.00       0.91      -0.273       -0.348
  25     scattered       0.03       0.03      0.69       0.22      -0.460       -0.444
   2     clustered       1.00       1.00      1.00       1.00      +0.448       +0.301
  10     clustered       1.00       0.72      1.00       1.00      +0.048       +0.008
  25     clustered       1.00       0.25      1.00       1.00      +0.036       -0.008
```
The honest read: at 10+ scattered decoys the VSA's P@1 collapses too — the win
there is recall (0.69 vs 0.22 at 25) and rank (mean 7.4 vs 12.0), not
precision. At two scattered decoys the VSA's margin is *positive* (+0.059):
the needle genuinely outscores the best decoy, where BM25's is negative.

**Numbers — the losses, republished.** SciFact VSA-only nDCG@10 **0.4160**
(recorded baselines in the same file: leCore BM25 0.6705, bge-base 0.7404).
Semantic NIAH J=0: R@8 0.0078 → R@64 **0.0964**, reproduced to the fourth
decimal against §12's recorded run, position skew and all.

**The three-lane picture this leaves.** Each lane cited to the bench where it
wins: **BM25 = anchored recall** — any shared content word and it beats bge at
deployed k (§12, J=.257: 0.958@8), on the cost axis (§4). **VSA = decoy
resistance** — holds the needle under term-collision that inverts BM25 (this
section). **A quantized-bge semantic stage = zero overlap** — bge-base is the
only system not flat at J=0 (0.615@8 → 0.846@64, §12). That third lane is
*staged, not shipped*: as an integrated stage it is unmeasured, and this
document does not claim otherwise.

**Method.** Local Apple M5 Pro (18 cores, 24 GB), Python 3.14.6 / numpy 2.5.0,
$0 spent, wall clock 137 s. Load average was 5–6 throughout and is recorded
per-section in results.json — a timing-contamination flag published rather than
hidden. Two thread arms (pinned single-thread and free); both reported.
Source: `results/vsa_profile/results.json` + `bench.log`.

---

## Scorecard on the counterclaims

**Read this against the actual claim.** We are not trying to beat bge-base on
nDCG. The pitch is **much cheaper, and usable at context lengths where the
alternative cannot run at all.** Several rows below are true *and* were priced
in from the start — a confirmed counterclaim is only a defeat if it contradicts
something we asserted.

| claim | verdict | does it hit the pitch? |
|---|---|---|
| Shaw: BM25 is not SOTA | **CONFIRMED** — bge-base 4/4 | **No.** Never claimed quality parity; this is the trade |
| Shaw: compare against HNSW, not flat | **CONFIRMED** — HNSW is sub-linear | **No.** HNSW fixes query time, not the O(corpus) embed we skip |
| Shaw: embeddings = quality, ANN = performance | **CONFIRMED** — exactly that split | **No.** We compete on the third axis, cost |
| Cotten: leCore recall below FAISS | **CONFIRMED** — dense arm 0.416 | **No** — and we deleted that arm |
| Cotten: test adversarially | **CONFIRMED at k=8** — P@1 1.00 → 0.19 at two decoys | **Yes, briefly** — fixed by raising k; R@24 = 1.00 at 25 decoys; holds on real BEIR corpora at crossover k ≤ 64 (§11) |
| Moose: you're ignoring leCore | **CONFIRMED twice** — chunker and encoder hand-rolled | **Process, not product** — both now use leCore |
| Cotten: 518 ms per query | **EXPLAINED (§14)** — prebuilt Index 2–16 ms; deployed wrapper 20.5 s (per-query forest rebuild). His number was charitable | **Deployment, not algorithm** — fix (cache the forest) shipping; 20.5 s stands until re-measured |
| Cotten: never skip the VSA; profile _Index; the wrapper isn't optimized | **CONFIRMED on the wrapper (§14)** — ~4,200× the math floor | **No** — and the same profile found the VSA's first outright win: decoy resistance |
| implied: embeddings win everywhere | **REFUTED on cost** — 13.32s vs 182.90s TTFA | **This is the pitch** |

**The two claims that survive intact are the only two we made:**

1. **Much cheaper** — 13.7× faster to first answer at 1M tokens, 98× fewer
   prompt tokens, and enough headroom to raise `top_k` 8× and still be 12.3×
   cheaper than sending the corpus.
2. **Much longer** — 24/24 answered at 1M–5M where the control returns
   UNRUNNABLE at every tier.

The adversarial bench is the one that genuinely landed, and only at the shipped
`top_k=8`; the finding is a **config bug, not an architecture defeat**. The
real-corpora shotgun (§11) then confirmed the recovery lever on BEIR data at
k ≤ 64 — with the caveat that corpus-size scaling beyond ~8.7k docs is still
unmeasured. The semantic NIAH (§12) then drew the lever's hard boundary: it
requires at least one shared content word, and at measured zero overlap raising
k recovers nothing — while one word in four restores full recall at deployed k,
ahead of bge-base. That boundary was named in the changelog as the likeliest
failure before it was run, and it is published here either way. And the VSA
profile (§14) — run because a critic asked for it — both vindicated the critic
on latency (the deployed wrapper is 4,200× the math floor) and handed the VSA
its first outright win, on the exact adversarial bench that broke BM25.
