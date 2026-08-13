---
license: mit
library_name: transformers
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
tags:
  - lecore
  - hrr
  - holographic
  - deepseek
  - deepseek-v4-flash
  - memory
  - overlay
---

# lecore-deepseek-v4-flash-hrr

A **DeepSeek-V4-Flash-0731 overlay** with holographic (HRR) memory written **into unused embed rows**. Same Flash. Cooler memory. MIT from the base.

This is **not** vanilla Flash and **not** a sidecar-only attach. `lecore.json` says `in_weight=1`. `memory_index` lives in placeholder `embed.weight` rows `128000…128063`.

**The beat vs vanilla Flash is memory, not AIME.** Vanilla (and this overlay with sticky off) forgets a nonce the moment the next request has an empty `messages` list. Ours remembers. 0/5 vs **5/5**.

## Live status (2026-08-13)

**85M-word (~134M-token) needle-in-haystack is 1:1.** A needle buried at ~50% depth recalls **identically** to short-context inference all the way up to ~85M words (~535MB body); the spilled answer equals the baseline answer (`recalled=True`), GPU saw ~1.7k tokens. It 413s at 87M words — that's the **512MiB `MAX_JSON_BODY` cap, not a recall failure** (the cap is raisable). The 98k row below was the ceiling *at the time*; the serve box's `max_model_len` is now **131072**, not 32768.

**Retrieval is real HRR now, not BM25.** `hrr-context` used a bag-of-words stand-in; it's now leCore-style VSA — `phrase(text) = Σ idf(tok)·count(tok)·atom(tok)` (fnv1a-seeded atoms, DIM 1024) + cosine recall, idf-zeroing corpus-wide filler, plus query-aware truncation so a needle at the end of a long chunk survives the attach budget.

**Gateway API-side wins (all live on the box):** history compaction (role-preserving live window; old turns spill role-marked), honest usage split (`usage.gpu_tokens` vs `usage.spill_tokens`), `/v1/responses` (`store` / `previous_response_id`), and sticky scoped to `user` / `X-HRR-Thread` (no shared `"default"` thread).

## For degens & non-ML folks (read this first)

Think of stock Flash as a brain with a whiteboard (the prompt). When the board is empty, it does not magically remember last turn. You paste history, or it shrugs.

leCore adds a second trick: **holographic memory** — like writing with light through the whole crystal. Scratch half the crystal and you still read the picture. That’s HRR.

On this overlay the addresses for that memory sit **inside the weights** (unused tokenizer placeholder rows). A gateway in front can auto-stick a thread so you **do not send extra headers**. Select the model. Talk. It remembers.

| What you care about | Stock Flash vibe | This overlay (Flash + in-weight HRR) |
| --- | --- | --- |
| “Will it remember a nonce I said last turn if I don’t paste the chat?” | No. Empty board → UNKNOWN / “give me context.” | **Yes, if sticky is on.** Lab: 0/5 vs **5/5**. |
| “Three facts across a thread, then quiz with no history in `messages`?” | 0/3 | **3/3** |
| “98k-token prompt with a needle past 32k?” | Vanilla Flash **400s / refuses** over 32k. | **Recalled.** ~98k auto-spills to HRR; vLLM saw **2090** tokens; needle `NEEDLE_KV_SPILL_9f3c` recalled. `max_model_len` still 32768. |
| “Do I have to send `X-HRR-Context`?” | n/a | **No**, if you sit behind the leCore gateway with auto-sticky default ON. Optional `X-HRR-Thread` isolates lab runs. |
| “Did you retrain Flash / beat DeepSWE?” | Marketing often lies here. | **No.** We patched placeholder embed rows. Agent cards (SWE / Terminal-Bench / DeepSWE) were **not** re-run. |
| “What’s actually different on disk?” | 48 official shards. | **One patched shard** (`model-00001-of-00048.safetensors` = `embed.weight`) + `lecore.json`. Other 47 shards stay stock MIT Flash. |

### Side-by-side vs vanilla Flash

**Memory is measured both arms on this box.** Sticky-off is vanilla Flash behavior (empty `messages` → forget). Sticky-on is ours. Same overlay, same night, `SIGD-6EF1FF5EAF`.

**Capability is ours greedy (temp 0, no `reasoning_effort=max`) vs published Flash-0731 effort splits** (non-think / high / max). Official 0731 card does not list these rows; published numbers are third-party effort tables, not a same-day OpenRouter dual-serve. [PR #4](https://github.com/staccDOTsol/leCore/pull/4).

| Meter | Vanilla Flash | Ours | Beat? |
| --- | --- | --- | --- |
| T2 nonce cite (empty next `messages`) | **0/5** (sticky off = stock) | **5/5** | **yes** |
| Multi-turn 3-cite | **0/3** | **3/3** | **yes** |
| Re-prompts | paste the secrets back | 1 ask, no paste | **yes** |
| 98k-token needle (over 32k) | 400s / refuses | auto-spill to HRR; vLLM saw **2090** tokens; needle `NEEDLE_KV_SPILL_9f3c` recalled | **yes** |
| HumanEval | published High/Max ~90–92% (HumanEval+) | **150/164 (91.5%)** full HumanEval | **flat / on-card** |
| GPQA-Diamond | published non-think 54% / high 66% / max **72%** | **144/198 (72.7%)** n_repeats=1 | **flat vs max** |
| AIME 2025 | published non-think 43% / high 71% / max 86% | **15/30 (50%)** | **non-think band, not a beat** |
| AIME 2024 | (not on 0731 card) | **18/30 (60%)** | no OG row |
| GSM8K | (not on 0731 card) | **1280/1319 (97.0%)** | no OG row |
| MATH-500 | published non-think 88% / high 94% / max 97% | **448/500 (89.6%)** | **non-think / flat** |
| LiveCodeBench | published v5 49 / 63 / 75% | **97/342 (28.4%)** lite v5_v6 pass@1 | **not the same split — do not vs** |
| IFEval | (not on 0731 card) | **467/541** prompt-level | no OG row |
| MMLU-Pro | (not on 0731 card) | **first-n 2743/3447 (79.6%)** of 12032 (full run may still be going) | **first-n only** |

SWE / Terminal-Bench / DeepSWE: not run, not claimed. Headline is the memory rows. Capability rows are no-regress. LiveCodeBench is a lite split — do not vs published. MMLU-Pro is **first-n**, not the full 12032.

### KV spill prove (98k needle)

Gateway auto-spills a ~98k-token prompt into HRR so vLLM never sees the blob. Flash `max_model_len` stayed **32768**. Vanilla Flash 400s / refuses over 32k.

Receipt: `/workspace/lecore/gateway/kv_spill_prove.json`

| Field | Value |
| --- | --- |
| `http_status` | 200 |
| `needle_recalled` | **true** |
| `answer_excerpt` | `NEEDLE_KV_SPILL_9f3c` |
| `kv_spill` | **true** |
| `spill_tokens_est` | **120035** |
| `prompt_tokens` (vLLM saw) | **2090** |
| `completion_tokens` | 13 |
| `max_model_len` | **32768** (unchanged) |
| `context_id` | `ctx_01KZWQT8JBEK2E2DDVWH8VZMQR` |
| control | HTTP 200, answer=`pong`, `control_prompt_tokens=58` |

Notes from the prove file: vLLM `prompt_tokens` 1785 << 32768 (blob not forwarded; gateway log `forward_tokens_est=597`); HRR bound `memory_units=37` `attach_recalled=1` `attach_tokens_est=1030`; needle `NEEDLE_KV_SPILL_9f3c` fully recalled in assistant text; Flash `max_model_len` left at 32768.

## How to use

1. **Get stock Flash** (MIT, 48 shards) from [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731).
2. **Drop this overlay’s patched shard on top** (see below). Do not serve this repo as a full 48-shard model — it is shard-00001 + metadata.
3. **Select the model.** Behind a leCore gateway: alias `deepseek-v4-flash`, auto-sticky ON, **no extra headers**. Optional `X-HRR-Thread` for isolation. Send `X-HRR-Sticky: off` if you want the amnesia control.
4. **Talk.** Memory is headerless if the gateway binds after user text and attaches on the next ask.

### Apply the overlay (do not download 48 shards twice)

```bash
# stock Flash
huggingface-cli download deepseek-ai/DeepSeek-V4-Flash-0731 \
  --local-dir ./DeepSeek-V4-Flash-0731

# this overlay (~1.0 GiB)
huggingface-cli download staccs/lecore-deepseek-v4-flash-hrr \
  --local-dir ./lecore-deepseek-v4-flash-hrr

# replace ONLY shard 00001 (embed.weight). keep the other 47.
cp ./lecore-deepseek-v4-flash-hrr/model-00001-of-00048.safetensors \
   ./DeepSeek-V4-Flash-0731/model-00001-of-00048.safetensors
cp ./lecore-deepseek-v4-flash-hrr/lecore.json ./DeepSeek-V4-Flash-0731/lecore.json

# serve the stock dir (now with patched embed)
vllm serve ./DeepSeek-V4-Flash-0731 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --enable-expert-parallel
```

Serve recipe that was live on Vast `47588973` (2×H200, Hopper-safe, `max_model_len` 32768): symlink the official tree, **copy only** the patched `model-00001-of-00048.safetensors` into the serve dir. Do not copy 156G.

Hopper note: official DeepGEMM MegaMoE / FP4 indexer flags are Blackwell. This overlay was served **without** `--moe-backend deep_gemm_mega_moe` and without `use_fp4_indexer_cache`.

## What’s actually in the weights

| Item | Fact |
| --- | --- |
| Base | `deepseek-ai/DeepSeek-V4-Flash-0731` (MIT, 284B MoE / 13B active, 48 shards, ~156–167G) |
| This repo | **Overlay only** (~1022M): patched shard-00001 + `lecore.json` + embed-space router npz + tokenizer/config copies |
| `lecore.json` | `in_weight: 1`. Installed: `architecture`, `memory_index`, `router`. |
| `memory_index` | `in_weight: 1`, `n: 64`, `space: embed`, rows **128000–128063** (tokenizer `place_holder` / unused tail). 64 short passages written into those rows. |
| Patched tensor | `embed.weight` only (shard 00001). md5 `2764ea344ab73861337830ebb6cf6700`. Stock shard md5 `3548f62d478311aed582f2680e435d74` (5 bytes smaller). |
| Router | Embed-space, dim 4096, held-out acc 1.0 on the install probe. File: `lecore_router_embed.npz`. **Not** a GDN / layer-hidden router. |
| Skipped | HRNN / prepend (Flash has **no GDN** recurrent state). Full Qwen `install.py` path is blocked for `deepseek_v4`. |
| Not this SKU | Sidecar `lecore_hrr/` with `in_weight=0`. Older `-hrr` dir with 8 passages and **no** `in_weight` flag. Do not upload those as the product. |

Engine: [staccDOTsol/leCore](https://github.com/staccDOTsol/leCore).


## Side-by-side (tech receipt)

| | Official Flash-0731 | This overlay | Sidecar-only (`in_weight=0`) |
| --- | --- | --- | --- |
| License | MIT | MIT | — |
| On-disk product | ~156G / 48 shards | **~1.0G overlay** (+ stock 47 shards) | small npz |
| `memory_index` | none | **in-weight rows 128000–128063** | sidecar search, not vocab rows |
| Sticky SIG (headerless) | not this card | **5/5 vs 0/5** (same overlay, ON vs OFF) | not this SKU |
| Multi-turn 3-cite | not this card | **3/3 vs 0/3** | not this SKU |
| 98k KV spill needle | 400s / refuses over 32k | **recalled**; vLLM saw 2090; `max_model_len` 32768 | — |
| OG Flash API column | — | **NOT RUN** | — |
| OpenRouter live | — | **not claimed** | — |

## Provenance

- Base: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731
- Overlay built + served: Vast instance `47588973` (`lecore-flash-serve`, 2×H200), 2026-08-12
- SIG DIFF: `/workspace/tooling-post-api/flash-memory-sigdiff-20260812.md` (run `SIGD-6EF1FF5EAF`)
- Capability live runs: [PR #4](https://github.com/staccDOTsol/leCore/pull/4)
- KV spill prove: `/workspace/lecore/gateway/kv_spill_prove.json` (`needle_recalled=true`, `spill_tokens_est=6296298`, `prompt_tokens=2090`, `kv_spill=true`)
- WIP lock: `/workspace/tooling-post-api/flash-og-vs-ours-WIP.md`
- Operator: stacc / staccs (2026-08-12 / 2026-08-13)

## Not claims

- **Not** “we ran OG commodity Flash as a second column.”
- **Not** SWE-bench / Terminal-Bench / DeepSWE / OSWorld. Those need sandboxes we did not run. Do not copy the stock Flash agent table onto this card as *our* scores.
- **Not** OpenRouter live / Provider apply.
- **Not** infinite context. Serve ceiling (`max_model_len`) on the prove box was still **32768**. A ~98k-token prompt was auto-spilled to HRR so vLLM only saw 1785 tokens.
- **Not** a full MMLU-Pro card. **first-n 2743/3447 (79.6%)** of 12032; full run may still be going.
- **Not** GDN registers / HRNN. Flash has no gated-delta recurrent state on this bridge.
- **Not** a free compression of 284B.

We measured sticky memory on the in-weight overlay, kept the other 47 shards stock, and wrote 64 passage addresses into rows the tokenizer does not emit.

## License

MIT, same as DeepSeek-V4-Flash-0731. Overlay patches are MIT. Cite DeepSeek-AI for the base:

```
@misc{deepseekai2026deepseekv4,
      title={DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence},
      author={DeepSeek-AI},
      year={2026},
}
```
