"""Top-K selection and diversity-aware re-ranking."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def top_k(scores: np.ndarray, k: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Indices of the ``k`` highest scores of a 1-D array, best first.

    ``exclude`` is a boolean mask (or index array) of items that must not be
    returned (already seen, filtered out, ...). Runs in ``O(n + k log k)``.
    """
    scores = np.asarray(scores, dtype=np.float64).copy()
    if exclude is not None:
        scores[exclude] = -np.inf
    candidates = int(np.isfinite(scores).sum())
    k = min(k, candidates)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k]
    # stable tie-break on index keeps results deterministic
    order = np.lexsort((part, -scores[part]))
    return part[order].astype(np.int64)


def top_k_batch(scores: np.ndarray, k: int) -> np.ndarray:
    """Row-wise top-``k`` indices for a 2-D score matrix (``-inf`` = excluded)."""
    k = min(k, scores.shape[1])
    if k <= 0:
        return np.empty((scores.shape[0], 0), dtype=np.int64)
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def mmr_rerank(
    candidates: np.ndarray,
    relevance: np.ndarray,
    similarity: Callable[[np.ndarray], np.ndarray],
    k: int,
    diversity: float,
) -> np.ndarray:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998).

    Greedily picks the candidate maximising::

        (1 - diversity) * relevance(i) - diversity * max_{j in selected} sim(i, j)

    Args:
        candidates: item indices ordered by relevance.
        relevance: relevance score of each candidate (same order), any scale.
        similarity: callable returning the dense pairwise similarity matrix of
            the given item indices.
        k: number of items to return.
        diversity: ``0`` keeps the relevance order, ``1`` maximises novelty.
    """
    if not 0.0 <= diversity <= 1.0:
        raise ValueError("diversity must be in [0, 1]")
    candidates = np.asarray(candidates)
    k = min(k, len(candidates))
    if k == 0 or diversity == 0.0:
        return candidates[:k]
    rel = np.asarray(relevance, dtype=np.float64)
    spread = rel.max() - rel.min()
    rel = (rel - rel.min()) / spread if spread > 0 else np.zeros_like(rel)
    sim = similarity(candidates)

    selected = [0]  # the most relevant item always comes first
    max_sim = sim[0].copy()
    remaining = np.ones(len(candidates), dtype=bool)
    remaining[0] = False
    while len(selected) < k:
        mmr = (1.0 - diversity) * rel - diversity * max_sim
        mmr[~remaining] = -np.inf
        best = int(np.argmax(mmr))
        selected.append(best)
        remaining[best] = False
        max_sim = np.maximum(max_sim, sim[best])
    return candidates[selected]
