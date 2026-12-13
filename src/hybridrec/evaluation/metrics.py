"""Top-N ranking metrics (binary relevance)."""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np


def _hits(recommended: Sequence[int], relevant: Collection[int], k: int) -> np.ndarray:
    return np.array([item in relevant for item in list(recommended)[:k]], dtype=np.float64)


def precision_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the top-``k`` recommendations that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive")
    return float(_hits(recommended, relevant, k).sum() / k)


def recall_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Share of the relevant items that appear in the top ``k``."""
    if not relevant:
        return 0.0
    return float(_hits(recommended, relevant, k).sum() / len(relevant))


def hit_rate_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """1 if at least one relevant item is in the top ``k``, else 0."""
    return float(_hits(recommended, relevant, k).any())


def average_precision_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """AP@k normalised by ``min(|relevant|, k)``."""
    if not relevant:
        return 0.0
    hits = _hits(recommended, relevant, k)
    if not hits.any():
        return 0.0
    precisions = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precisions * hits).sum() / min(len(relevant), k))


def ndcg_at_k(recommended: Sequence[int], relevant: Collection[int], k: int) -> float:
    """Normalised Discounted Cumulative Gain with binary gains."""
    if not relevant:
        return 0.0
    hits = _hits(recommended, relevant, k)
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float((hits * discounts).sum())
    ideal_len = min(len(relevant), k)
    idcg = float((1.0 / np.log2(np.arange(2, ideal_len + 2))).sum())
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage(recommendation_lists: Sequence[Sequence[int]], n_items: int) -> float:
    """Share of the catalogue that is recommended to at least one user."""
    if n_items <= 0:
        return 0.0
    unique = {item for rec in recommendation_lists for item in rec}
    return len(unique) / n_items


def intra_list_diversity(similarity: np.ndarray) -> float:
    """``1 - mean pairwise similarity`` of one recommendation list."""
    n = similarity.shape[0]
    if n < 2:
        return 0.0
    off_diagonal = similarity[~np.eye(n, dtype=bool)]
    return float(1.0 - off_diagonal.mean())
