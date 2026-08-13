## Live Status (2026-08-13)

- GPT-2 Small HRR (85M, WikiText-2): DONE — BPC 1.79 (old card). TinyShakespeare 85M overfit BPC 5.21.
- GPT-2 Medium ~303M FineWeb-2 deu_Latn HRR vs softmax: **started** on Vast 47601660 (1×3090). HRR arm loss 11.05 → 6.25 in 60 steps, GPU 100%, ~4.8k tok/s, 24414 steps planned, softmax arm after. **Box was destroyed** before the run finished. No 303M FineWeb checkpoint on this repo.
- GPT-2 Large 709M TinyShakespeare numbers on this card are **old TinyShakespeare**, not FineWeb.
- Qwen2.5-72B / DeepSeek-V4-Pro converting: **not live**. Do not treat those bullets as current.
- Frontier from-scratch (OLMo 2, original mix, HRR swap) is a **different** job on 8×A100 `47603357` and is **not** this repo.

This repo is the GPT-2 HRR attention code + small checkpoints. Product overlay for Flash is [`staccs/lecore-deepseek-v4-flash-hrr`](https://huggingface.co/staccs/lecore-deepseek-v4-flash-hrr).
