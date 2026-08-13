"""Ranker on the real leCore kernel — not a lookalike.

Passage = bind(CONTENT, bundle(token atoms)). Query is the same. Recall is
holographic_ai.cosine. Atoms come from Vocabulary(derived=True) so they
regenerate from (seed, name). No hand-rolled fnv1a RNG, no homebrew bind.
"""
import math
import os
from collections import Counter

import numpy as np

from _lecore import import_kernel

_ROOT, Vocabulary, bind, bundle, cosine = import_kernel()

DIM = int(os.environ.get("HRR_DIM") or "1024")
_PUNCT = ".,;:!?()[]{}'\"`~@#$%^&*_=+<>|/\\"
_TRANS = str.maketrans(_PUNCT, " " * len(_PUNCT))
_TOKS = Vocabulary(DIM, seed=0, derived=True)
_ROLES = Vocabulary(DIM, seed=1, derived=True, unitary=True)
_CONTENT = _ROLES.get("CONTENT")


def tokenize(text: str):
    return (text or "").lower().translate(_TRANS).split()


def _phrase(text: str) -> np.ndarray:
    cnt = Counter(tokenize(text))
    if not cnt:
        return np.zeros(DIM, dtype=float)
    parts = [math.log1p(c) * _TOKS.get(tok) for tok, c in cnt.items()]
    return bundle(parts)


def _record(text: str) -> np.ndarray:
    return bind(_CONTENT, _phrase(text))


def estimate_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4) if text else 0


def item_vector(text: str) -> list:
    """Vector for ONE item, computed once at bind time.

    log(1+tf) weighting, no idf: idf needs corpus statistics that change as
    items are added, and recomputing it per query is what made recall O(whole
    corpus). Corpus-wide filler is removed at query time instead, by
    subtracting the centroid (see rank_stored) — same effect, and it survives
    incremental writes.
    """
    v = np.asarray(_record(text), dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n:
        v /= n
    return v.tolist()


def rank_stored(query: str, items: list, top_k: int = 8):
    """Rank items using vectors stored at bind time. One matmul, no re-read.

    The old path re-tokenised and re-vectorised every item's full text on every
    query, so a 99M-word context blew the gateway's 10s attach timeout and the
    request failed closed. Here the per-item work happened once at bind; a
    query costs one small matrix multiply regardless of corpus size.
    """
    vecs, keep = [], []
    for it in items:
        v = it.get("vec")
        if v:
            vecs.append(np.asarray(v, dtype=np.float32))
            keep.append(it)
    if not keep:
        return None  # nothing indexed — caller falls back to the legacy path

    M = np.vstack(vecs)
    # Centroid subtraction does idf's job: whatever is common to every item
    # carries no discriminating signal, so remove that shared direction.
    if len(M) > 1:
        M = M - M.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        M = M / np.where(norms == 0.0, 1.0, norms)

    q = np.asarray(_record(query), dtype=np.float32)
    qn = float(np.linalg.norm(q))
    if qn == 0.0:
        return [(it, 0.0) for it in keep[: max(0, top_k)]]
    q /= qn

    scores = M @ q
    order = np.argsort(-scores)[: max(0, top_k)]
    return [(keep[i], float(scores[i])) for i in order]


def rank_items(query: str, items: list, top_k: int = 8):
    """Legacy path for items bound before vectors were stored. Still leCore cosine."""
    if not items:
        return []
    q = _record(query)
    if float(np.linalg.norm(q)) == 0.0:
        return [(it, 0.0) for it in items[: max(0, top_k)]]
    scored = [(cosine(q, _record(it.get("text") or "")), it) for it in items]
    scored.sort(key=lambda x: (-x[0], x[1].get("id") or ""))
    return [(it, s) for s, it in scored[: max(0, top_k)]]
