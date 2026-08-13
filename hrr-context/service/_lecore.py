"""Resolve the real leCore kernel. Do not reimplement bind/bundle/cosine."""
from __future__ import annotations

import os
import sys


def lecore_root() -> str:
    candidates = [
        os.environ.get("LECORE_PATH"),
        os.path.expanduser("~/leCore"),
        "/app/lecore",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "leCore")),
    ]
    for p in candidates:
        if p and os.path.isfile(os.path.join(p, "holographic_ai.py")):
            return p
    raise RuntimeError(
        "leCore not found (holographic_ai.py). Set LECORE_PATH. "
        "Do not fall back to a hand-rolled VSA."
    )


def import_kernel():
    root = lecore_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    from holographic_ai import Vocabulary, bind, bundle, cosine  # noqa: E402

    return root, Vocabulary, bind, bundle, cosine
