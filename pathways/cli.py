#!/usr/bin/env python3
"""Pathways CLI — same contract as the Obsidian plugin. No GPU. No RunPod.

  python3 pathways/cli.py index /path/to/vault
  python3 pathways/cli.py query /path/to/vault "azoth" --k 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

DIM = 128
LEAF_K = 32
INDEX_NAME = ".pathways-index.json"
STOP = {
    "the", "and", "for", "with", "this", "that", "from", "title", "type",
    "person", "messages", "chats", "trap", "hits", "risk", "low", "lens",
    "redteam", "wiki", "index", "overview", "none", "true", "false",
}


def fnv1a(s: str) -> int:
    h = 2166136261
    for ch in s.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def atom(tok: str):
    v = [0.0] * DIM
    s = fnv1a(tok)
    for i in range(DIM):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        v[i] = 1.0 if (s & 1) else -1.0
    return v


def tokenize(text: str):
    return [t for t in re.sub(r"[^a-z0-9_]+", " ", (text or "").lower()).split() if len(t) >= 3]


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    if not n:
        return v
    return [x / n for x in v]


def phrase(text: str, extra: str = ""):
    cnt: dict[str, int] = {}
    for t in tokenize(text):
        if t in STOP:
            continue
        cnt[t] = cnt.get(t, 0) + 1
    for t in tokenize(extra):
        if t in STOP:
            continue
        cnt[t] = cnt.get(t, 0) + 8
    scored = sorted(
        ((math.log1p(c) * (1.4 if len(t) >= 5 else 1.0), t) for t, c in cnt.items()),
        reverse=True,
    )[:LEAF_K]
    acc = [0.0] * DIM
    for w, t in scored:
        a = atom(t)
        for i in range(DIM):
            acc[i] += w * a[i]
    return unit(acc)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def parse_meta(text: str):
    tags = re.findall(r"(?:^|\s)#([A-Za-z0-9_/-]{2,})", text)
    links = re.findall(r"\[\[([^\]|#]+)", text)
    return [t.lower() for t in tags], [l.strip() for l in links]


def index_vault(vault: Path, force: bool = False) -> dict:
    ix_path = vault / INDEX_NAME
    prev = {"notes": {}, "edges": {}}
    if ix_path.exists() and not force:
        prev = json.loads(ix_path.read_text())
    notes = {} if force else dict(prev.get("notes") or {})
    wrote = skipped = 0
    opened = 0
    files = sorted(vault.rglob("*.md"))
    live = set()
    t0 = time.time()
    for p in files:
        rel = str(p.relative_to(vault))
        live.add(rel)
        text = p.read_text(encoding="utf-8", errors="replace")
        opened += 1
        h = sha16(text)
        old = notes.get(rel)
        if old and old.get("hash") == h and old.get("vec"):
            skipped += 1
            continue
        tags, links = parse_meta(text)
        notes[rel] = {
            "hash": h,
            "title": p.stem,
            "tags": tags,
            "links": links,
            "vec": phrase(text, extra=p.stem),
            "chars": len(text),
        }
        wrote += 1
    for rel in list(notes):
        if rel not in live:
            del notes[rel]
    edges = {}
    by_title = {n["title"].lower(): p for p, n in notes.items()}
    for p, n in notes.items():
        for l in n.get("links") or []:
            dest = by_title.get(l.lower())
            if not dest or dest == p:
                continue
            key = "||".join(sorted((p, dest)))
            edges[key] = {"why": f"wikilink [[{l}]]", "count": edges.get(key, {}).get("count", 0) + 1}
    ix = {"dim": DIM, "notes": notes, "edges": edges, "updated": time.time()}
    ix_path.write_text(json.dumps(ix))
    print(
        f"index wrote={wrote} skipped={skipped} notes={len(notes)} edges={len(edges)} "
        f"opened={opened} ms={int((time.time()-t0)*1000)} -> {ix_path}"
    )
    return ix


def query_vault(vault: Path, q: str, k: int = 5) -> dict:
    ix_path = vault / INDEX_NAME
    if not ix_path.exists():
        raise SystemExit("no index — run index first")
    ix = json.loads(ix_path.read_text())
    t0 = time.time()
    toks = tokenize(q)
    if not toks:
        return {"error": "empty query — fail closed", "hits": [], "opened": 0}
    qv = phrase(q)
    if not any(qv):
        return {"error": "zero query — fail closed", "hits": [], "opened": 0}
    scored = []
    for path, n in (ix.get("notes") or {}).items():
        v = n.get("vec")
        if not v:
            continue
        s = cosine(qv, v)
        if s <= 0:
            continue
        scored.append((s, path, n))
    scored.sort(reverse=True)
    top = scored[: max(1, k)]
    opened = 0
    hits = []
    for s, path, n in top:
        preview = ""
        fp = vault / path
        if fp.is_file():
            text = fp.read_text(encoding="utf-8", errors="replace")
            opened += 1
            needle = toks[0]
            i = text.lower().find(needle)
            if i < 0:
                i = 0
            preview = re.sub(r"\s+", " ", text[max(0, i - 160) : i + 200]).strip()
        hits.append(
            {
                "path": path,
                "score": round(s, 4),
                "tags": n.get("tags") or [],
                "links": n.get("links") or [],
                "preview": preview,
            }
        )
    want = {h["path"] for h in hits}
    pathways = []
    for key, e in (ix.get("edges") or {}).items():
        a, b = key.split("||", 1)
        if a in want or b in want:
            pathways.append({"from": a, "to": b, "why": e.get("why"), "count": e.get("count")})
    pack = {
        "query": q,
        "k": k,
        "hits": hits,
        "pathways": pathways[:12],
        "opened": opened,
        "ranked": len(scored),
        "ms": int((time.time() - t0) * 1000),
    }
    print(json.dumps(pack, indent=2)[:4000])
    print(f"# opened {opened} files of {len(ix.get('notes') or {})} (must be <= k)")
    return pack


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ix = sub.add_parser("index")
    ix.add_argument("vault")
    ix.add_argument("--force", action="store_true")
    qq = sub.add_parser("query")
    qq.add_argument("vault")
    qq.add_argument("q")
    qq.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    vault = Path(args.vault)
    if args.cmd == "index":
        index_vault(vault, force=args.force)
    else:
        query_vault(vault, args.q, k=args.k)


if __name__ == "__main__":
    main()
