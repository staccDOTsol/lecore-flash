"""Ranker on the CAPABILITIES.md memory homes — not a lookalike.

encode_record + bind(CONTENT, phrase) at write. Index.nearest at read.
pack/score_all is the superposition readout. unbind+decode_record recovers
the item id. Ties via argmax_tiebreak (ISA-1).
"""
import math
import os
from collections import Counter

import numpy as np

from _lecore import import_memory

_M = import_memory()
Vocabulary = _M["Vocabulary"]
bind = _M["bind"]
bundle = _M["bundle"]
cosine = _M["cosine"]
unbind = _M["unbind"]
Index = _M["Index"]
ShapeVocab = _M["ShapeVocab"]
encode_record = _M["encode_record"]
decode_record = _M["decode_record"]
pack = _M["pack"]
score_all = _M["score_all"]
argmax_tiebreak = _M["argmax_tiebreak"]

DIM = int(os.environ.get("HRR_DIM") or "1024")
_PUNCT = ".,;:!?()[]{}'\"`~@#$%^&*_=+<>|/\\"
_TRANS = str.maketrans(_PUNCT, " " * len(_PUNCT))
_TOKS = Vocabulary(DIM, seed=0, derived=True)
_SHAPE = ShapeVocab(DIM, seed=2)
_CONTENT = _SHAPE.role("CONTENT")


def tokenize(text: str):
    return (text or "").lower().translate(_TRANS).split()


def _phrase(text: str) -> np.ndarray:
    cnt = Counter(tokenize(text))
    if not cnt:
        return np.zeros(DIM, dtype=float)
    parts = [math.log1p(c) * _TOKS.get(tok) for tok, c in cnt.items()]
    return bundle(parts)


def _record(text: str, iid: str = "") -> np.ndarray:
    fields = {"kind": "passage"}
    if iid:
        fields["id"] = iid
    return bundle([encode_record(fields, _SHAPE), bind(_CONTENT, _phrase(text))])


def estimate_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4) if text else 0


def item_vector(text: str, iid: str = "") -> list:
    """Bind-time record: encode_record({kind, id}) bundled with bind(CONTENT, phrase)."""
    v = np.asarray(_record(text, iid), dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n:
        v /= n
    return v.tolist()


def rank_stored(query: str, items: list, top_k: int = 8):
    """Index.nearest (CAPABILITIES: Memory, search & recall). Superposition
    score_all is the packed readout; ISA-1 ties via argmax_tiebreak."""
    vecs, keep = [], []
    for it in items:
        v = it.get("vec")
        if v:
            vecs.append(np.asarray(v, dtype=np.float32))
            keep.append(it)
    if not keep:
        return None

    M = np.vstack(vecs)
    q = np.asarray(_record(query), dtype=np.float32)
    if float(np.linalg.norm(q)) == 0.0:
        return [(it, 0.0) for it in keep[: max(0, top_k)]]

    labels = [it.get("id") or str(i) for i, it in enumerate(keep)]
    if Index is not None:
        hits = Index(M, labels=labels).nearest(q, k=max(1, top_k))
        by_id = {it.get("id"): it for it in keep}
        out = []
        for lab, score in hits:
            it = by_id.get(lab)
            if it is not None:
                out.append((it, float(score)))
        return out

    keys = np.stack([_SHAPE.role("item:" + (it.get("id") or str(i))) for i, it in enumerate(keep)])
    S = pack(keys, M)
    scores = np.asarray(score_all(S, keys, q), dtype=float)
    order = []
    work = scores.copy()
    for _ in range(min(max(0, top_k), len(keep))):
        j = int(argmax_tiebreak(work))
        order.append(j)
        work[j] = -np.inf
    return [(keep[i], float(scores[i])) for i in order]


def rank_items(query: str, items: list, top_k: int = 8):
    """Unindexed items: still encode_record + Index, not a bag-of-words scan."""
    if not items:
        return []
    filled = []
    for it in items:
        rec = dict(it)
        if not rec.get("vec"):
            rec["vec"] = item_vector(rec.get("text") or "", rec.get("id") or "")
        filled.append(rec)
    return rank_stored(query, filled, top_k=top_k) or []
