"""Adaptive weighted hybrid recommender."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

import numpy as np
import scipy.sparse as sp

from hybridrec.data.dataset import Dataset
from hybridrec.models.base import Recommender, SignalType
from hybridrec.ranking.normalize import minmax_rows


class HybridRecommender(Recommender):
    """Blends several recommenders into one ranking.

    For every user the component scores are min-max normalised to ``[0, 1]``
    (so that cosine similarities, latent dot products and popularity counts
    become comparable) and combined with a weighted sum.

    **Adaptive weighting.** Collaborative signals are unreliable for users with
    few interactions, so their weight is multiplied by a confidence factor::

        alpha(u) = n_u / (n_u + confidence_shrinkage)

    where ``n_u`` is the number of distinct items the user interacted with.
    Light users therefore lean on content similarity, heavy users on
    collaborative filtering, and users without history fall back to
    popularity (all personalised components are zero for them).

    The final score is divided by the sum of effective weights, so it stays in
    ``[0, 1]`` and is comparable across users. Components that carry no signal
    for a user (e.g. content scores for an empty profile) are left out of that
    user's blend.
    """

    name = "hybrid"
    signal = SignalType.COLLABORATIVE

    def __init__(
        self,
        components: Mapping[str, Recommender],
        weights: Mapping[str, float],
        *,
        adaptive: bool = True,
        confidence_shrinkage: float = 5.0,
    ) -> None:
        super().__init__()
        if not components:
            raise ValueError("HybridRecommender needs at least one component")
        unknown = set(weights) - set(components)
        if unknown:
            raise ValueError(f"weights given for unknown components: {sorted(unknown)}")
        if any(w < 0 for w in weights.values()):
            raise ValueError("component weights must be non-negative")
        if sum(weights.get(name, 0.0) for name in components) <= 0:
            raise ValueError("at least one component weight must be positive")
        if confidence_shrinkage < 0:
            raise ValueError("confidence_shrinkage must be >= 0")
        self.components: dict[str, Recommender] = dict(components)
        self.weights: dict[str, float] = {n: float(weights.get(n, 0.0)) for n in components}
        self.adaptive = adaptive
        self.confidence_shrinkage = confidence_shrinkage

    def fit(self, dataset: Dataset) -> Self:
        for component in self.components.values():
            component.fit(dataset)
        self.n_items_ = dataset.n_items
        return self

    # -------------------------------------------------------------- weighting
    def confidence(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        """Per-user collaborative confidence ``alpha`` in ``[0, 1]``."""
        n_u = np.diff(user_vectors.indptr).astype(np.float32)
        if not self.adaptive:
            return np.ones_like(n_u)
        if self.confidence_shrinkage == 0:
            return (n_u > 0).astype(np.float32)
        return n_u / (n_u + self.confidence_shrinkage)

    def effective_weights(
        self,
        user_vectors: sp.csr_matrix,
        component_scores: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Per-user weight of every component.

        If ``component_scores`` is given, a component that produced no signal
        for a user (an all-zero row, e.g. content scores for an empty profile)
        gets weight 0 for that user so it does not dilute the final score.
        """
        alpha = self.confidence(user_vectors)
        result: dict[str, np.ndarray] = {}
        for name, component in self.components.items():
            base = np.full_like(alpha, self.weights[name])
            weight = base * alpha if component.signal is SignalType.COLLABORATIVE else base
            if component_scores is not None and name in component_scores:
                weight = weight * (component_scores[name].max(axis=1) > 0)
            result[name] = weight
        return result

    # ---------------------------------------------------------------- scoring
    def score_components(self, user_vectors: sp.spmatrix) -> dict[str, np.ndarray]:
        """Normalised ``(n_users, n_items)`` score matrix of every component."""
        self._check_fitted()
        vectors = sp.csr_matrix(user_vectors, dtype=np.float32)
        return {
            name: minmax_rows(component.score(vectors))
            for name, component in self.components.items()
            if self.weights[name] > 0
        }

    def combine(
        self,
        component_scores: Mapping[str, np.ndarray],
        effective_weights: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        """Weighted sum of normalised component scores, rescaled to ``[0, 1]``."""
        total = None
        weight_sum = None
        for name, scores in component_scores.items():
            w = effective_weights[name][:, None]
            total = scores * w if total is None else total + scores * w
            weight_sum = w if weight_sum is None else weight_sum + w
        assert total is not None and weight_sum is not None
        return total / np.maximum(weight_sum, 1e-12)

    def _score(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        components = self.score_components(user_vectors)
        return self.combine(components, self.effective_weights(user_vectors, components))

    def similar_items(self, item_idx: int) -> np.ndarray:
        self._check_fitted()
        total = np.zeros(self.n_items_ or 0, dtype=np.float32)
        weight_sum = 0.0
        for name, component in self.components.items():
            sims = component.similar_items(item_idx)
            if sims is None or self.weights[name] <= 0:
                continue
            sims = sims.astype(np.float32).copy()
            sims[item_idx] = 0.0
            total += self.weights[name] * minmax_rows(sims[None, :])[0]
            weight_sum += self.weights[name]
        if weight_sum > 0:
            total /= weight_sum
        total[item_idx] = 0.0
        return total

    def get_params(self) -> dict[str, object]:
        return {
            "weights": dict(self.weights),
            "adaptive": self.adaptive,
            "confidence_shrinkage": self.confidence_shrinkage,
            "components": {n: c.get_params() for n, c in self.components.items()},
        }
