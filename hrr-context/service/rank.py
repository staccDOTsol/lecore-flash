"""Holographic (VSA/HRR) ranker — leCore-style phrase vectors + cosine recall,
with idf term weighting so corpus-wide filler tokens don't drown the signal.

phrase(text) = Σ idf(tok)·count(tok)·atom(tok); atoms are deterministic (fnv1a),
so the geometry rebuilds from text on demand. numpy only.
"""
import math
import os
from collections import Counter

import numpy as np

DIM = int(os.environ.get("HRR_DIM") or "1024")
_PUNCT = ".,;:!?()[]{}'\"`~@#$%^&*_=+<>|/\\"
_TRANS = str.maketrans(_PUNCT, " " * len(_PUNCT))
_ATOMS: dict = {}


def _fnv1a(s: str) -> int:
    h = 0xCBF29CE484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def tokenize(text: str):
    return (text or "").lower().translate(_TRANS).split()


def _atom(tok: str) -> np.ndarray:
    a = _ATOMS.get(tok)
    if a is None:
        rng = np.random.default_rng(_fnv1a("atom:" + tok))
        v = rng.standard_normal(DIM).astype(np.float32)
        _ATOMS[tok] = a = v / np.linalg.norm(v)
    return a


def _phrase(cnt: Counter, idf: dict) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for tok, c in cnt.items():
        w = idf.get(tok, 0.0)
        if w > 0.0:
            v += (w * c) * _atom(tok)
    n = float(np.linalg.norm(v))
    return v if n == 0.0 else v / n


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (float(np.linalg.norm(a)) * float(np.linalg.norm(b)) + 1e-12))


def estimate_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4) if text else 0


def rank_items(query: str, items: list, top_k: int = 8):
    """Return (item, score) highest-first; score = idf-weighted cosine to query."""
    if not items:
        return []
    q_toks = tokenize(query)
    docs = [tokenize(it.get("text") or "") for it in items]
    df: Counter = Counter()
    for d in docs:
        df.update(set(d))
    N = len(docs)
    idf = {}
    for t in set(df):
        d = df[t]
        # corpus-wide filler (appears in ~all items) → zero weight
        idf[t] = 0.0 if (d / N) >= 0.9 else math.log((N + 1.0) / (d + 1.0))
    for t in set(q_toks):
        idf.setdefault(t, math.log((N + 1.0) / 1.0))

    q = _phrase(Counter(q_toks), idf)
    if float(np.linalg.norm(q)) == 0.0:
        return [(it, 0.0) for it in items[: max(0, top_k)]]

    scored = []
    for it, d in zip(items, docs):
        scored.append((_cos(q, _phrase(Counter(d), idf)), it))
    scored.sort(key=lambda x: (-x[0], x[1].get("id") or ""))
    return [(it, s) for s, it in scored[: max(0, top_k)]]
