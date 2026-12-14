"""Sentence embeddings (all-mpnet-base-v2) and cosine similarity, for description only.

No clustering or prediction: the sample is too small. The summary compares the average
similarity of responses within each group and between groups.
"""

from __future__ import annotations

import numpy as np

MODEL_ID = "sentence-transformers/all-mpnet-base-v2"


def encode(texts: list[str], model=None, model_id: str = MODEL_ID) -> np.ndarray:
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_id)
    return np.asarray(model.encode(list(texts), normalize_embeddings=True))


def cosine_matrix(emb: np.ndarray) -> np.ndarray:
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return emb @ emb.T


def similarity_summary(sim: np.ndarray, groups: list[str]) -> dict[str, float]:
    """Mean off-diagonal similarity within each group and between groups."""
    g = np.asarray(groups)
    out = {}
    levels = list(dict.fromkeys(groups))
    for a in levels:
        idx = np.where(g == a)[0]
        block = sim[np.ix_(idx, idx)]
        out[f"within_{a}"] = float(block[~np.eye(len(idx), dtype=bool)].mean()) if len(idx) > 1 else float("nan")
    if len(levels) == 2:
        i, j = (np.where(g == lv)[0] for lv in levels)
        out["between"] = float(sim[np.ix_(i, j)].mean())
    return out
