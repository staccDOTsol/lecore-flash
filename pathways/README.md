# Pathways

Obsidian plugin you can drop in a vault and sell.

**What it is:** the agent does not reread the vault. It remembers **pathways** — which notes connect, why, and the top-k pages to open. Same lesson as the RunPod sidecar: bind-time vectors, hydrate only winners. Loading 40 million words on every query 502'd the GPU box. This never does that.

**What it is not:** a 128M-token model. Not rewritten attention. Not OpenRouter. Not a hosted brain.

## Install (30 seconds)

```bash
# into an existing vault
./pathways/install.sh /path/to/YourVault
```

Then in Obsidian: Settings → Community plugins → turn on **Pathways**.

Or copy `manifest.json` `main.js` `styles.css` into:

`YourVault/.obsidian/plugins/stacc-pathways/`

## Use

1. Command palette → **Pathways: Reindex vault** (or the ribbon fork).
2. **Pathways: Open Pathways** → type a question → Query.
3. It opens **k notes**, not the vault. Copy the JSON pack into Cursor / Cline / any agent.

Drop Telegram / Facebook export markdown into the vault, reindex, query. You already have TG as md in `~/brain-ab/vault-a` and a Facebook unzip at `~/Downloads/facebook-100043130285010-2026-07-08-V4nfUGuD`. There is **no full official X `tweets.js` archive** on this Mac.

## Sell

| Who | Why they pay |
|---|---|
| Kapkey / vault people | Agent that remembers *where* to look, not every page |
| TG/FB dump hoarders | Same UI after you drop the export in as notes |
| Anyone burned by “just RAG the folder” | Query cost stays ~k file reads |

Free: plugin. Pro later: license key in settings if you want. No token rails. See `~/brain-ab/docs/MONETIZATION.md`.

## CLI (no Obsidian)

```bash
python3 pathways/cli.py index ~/brain-ab/vault-a/wiki/people
python3 pathways/cli.py query ~/brain-ab/vault-a/wiki/people "azoth" --k 5
```

`opened` in the pack **must be ≤ k**. If it equals the vault size, the product is broken.
