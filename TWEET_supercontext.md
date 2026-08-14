a tale of magick told by four screenshots and @shawmakesmagic benchmarking (slightly revised to prove a point)

same model. same prompts. same seeds. same scorer. one arm just has holographic memory bolted in front of it. that's the only thing that changes.

━━━━━━━━━━━━━━━━━━━━

the headline

control : HIT 26 | MISS 0 | UNRUNNABLE 1 | 6,676,718 prompt tokens
lecore  : HIT 27 | MISS 0 | UNRUNNABLE 0 |    68,057 prompt tokens

98× fewer tokens. and it wins the one cell the control couldn't even run.

━━━━━━━━━━━━━━━━━━━━

what we actually measured

eliza's context-bench measures retrieval INSIDE a window the model can attend to - so its ceiling is the model's ceiling. past that there's no axis at all; the control doesn't score badly, it just stops existing.

so we extended it. three outcomes, never two:

  HIT — answered, fact recovered
  MISS — answered, fact not recovered  ← quality failure
  UNRUNNABLE — the endpoint refused the body  ← capability ceiling

that third one is the whole design. fold UNRUNNABLE into MISS and you get to claim you "beat" a model that was never allowed on the field. which is exactly the dishonesty the suite exists to stop - and the first thing it caught was our own runner doing it. openrouter hands back HTTP 200 with an error inside for oversized prompts, and we were scoring that as a MISS. a 200 is not a run.

━━━━━━━━━━━━━━━━━━━━

results — gemini-2.5-flash, needle at start/middle/end, 3 seeds per cell

tier    control                          lecore
60k     9/9 HIT      552,384 tok         9/9 HIT   13,123 tok
200k    9/9 HIT    1,864,887 tok         9/9 HIT   25,101 tok
500k    8/9 HIT ¹  4,259,447 tok         9/9 HIT   29,833 tok

¹ one cell UNRUNNABLE — the model just said no

━━━━━━━━━━━━━━━━━━━━

then past where it can follow

1M  → control UNRUNNABLE on every cell. lecore HIT on every cell.
2M  → control UNRUNNABLE on every cell. lecore HIT on every cell.
5M  → a 20 MB body. answered on 3,401 tokens.

"the input token count exceeds the maximum number of tokens allowed" isn't a wrong answer. it's a wall. we went through it.

━━━━━━━━━━━━━━━━━━━━

the number that actually matters is that it's flat

  60k corpus  → model reads ~1,458 tokens
 500k corpus  → model reads ~3,315 tokens
   5M corpus  → model reads  3,401 tokens

corpus grows 80×. what the model reads doesn't move.

1,470× compression at 5M. same answer.

━━━━━━━━━━━━━━━━━━━━

the part i owe moose

i was slicing bodies into fixed 1200-char windows before handing them to retrieval.

a 57-char fact straddling a boundary showed up in ZERO of 1,584 chunks. all 1,584 bound fine. retrieval was being asked to find text that didn't exist anywhere anymore. looked exactly like a bad ranker. wasn't. was a bad chunker.

lecore's own chunk_text had already called it, in the docstring, in the module i wasn't using:

  "WHY NOT FIXED WINDOWS: a fact split across two chunks is
   retrievable from neither. Paragraphs are the author's own
   unit of meaning."

i had been debugging a reimplementation of a module that ships with the answer inside it. lmao.

swapped my chunker for lecore's. moved chunking into the sidecar where lecore actually lives.

500k / needle-at-start: 0/3 → 3/3.

that one change is the entire difference between "lecore loses" and "lecore wins."

━━━━━━━━━━━━━━━━━━━━

and one finding back upstream

chunk_text's fallback for a single runaway paragraph is p[:max_chars] in a loop - fixed windows, the exact thing its own docstring rejects.

measured, sweeping 86 needle offsets:
  blob input, no paragraph breaks → needle LOST in 8/86 (9%)
  real paragraph breaks           → needle LOST in 0/86 (0%)

guarded it downstream. probably wants fixing at the source.

━━━━━━━━━━━━━━━━━━━━

what this does not prove

there's almost certainly other tek out there that gets you spill-and-retrieve. FAISS, embeddings, plain old BM25 - point any of them at a 500k body and you'll beat "send the whole thing raw" on token count. that's not the interesting part and i'm not going to pretend it is.

what's ours is HOW. no embedding model. no GPU. no index build. numpy and stdlib on a $3.50/month CPU box, and the thing it's doing underneath is holographic - bind, bundle, cosine over superposed vectors - not a vector db with a bill attached.

haven't run it head-to-head against FAISS yet. when i do i'll post whatever falls out, including if it loses.

━━━━━━━━━━━━━━━━━━━━

the rest of the honest part

the control never degraded. gemini held 9/9 in every single cell where it could actually run. no "lost in the middle" collapse showed up at any length. so this is COST and REACH - not accuracy rescue. it never got beaten on quality. it hit a wall and refused.

bind time grows with the corpus: 12s at 500k → 195s at 5M. inference stays flat. so inference latency is a real win and end-to-end at 5M is not. both true.

n=9 per cell at 60k–500k. n=2 past it. single runs, temp 0.

couldn't run eliza's own harness either - bun install dies on @elizaos/cloud-shared, @elizaos/plugin-remote-manifest and @elizaos/registry, none of which are on public npm. so the suite runs without the bridge, against any openai-compatible endpoint. numbers are ours, scored by our runner, using their methodology. that distinction matters and i'm not blurring it.

━━━━━━━━━━━━━━━━━━━━

and if you wanna just try it yourself - live, right now, in prod, on any openrouter model, paid in crypto:

https://openzoo.fun/

no api key. no signup. no waiting on a provider application. every model on there has the memory in front of it, so send it a book and watch the 402 price the slice instead of the book.

━━━━━━━━━━━━━━━━━━━━

benchmarks: @shawmakesmagic / elizaOS
engine: lecore, by moose
harness: supercontext — HIT / MISS / UNRUNNABLE, budgets, deterministic seeded corpora
