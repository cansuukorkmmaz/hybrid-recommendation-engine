"""Popularity prior with optional exponential time decay."""

from __future__ import annotations

from typing import Self

import numpy as np
import scipy.sparse as sp

from hybridrec.data.dataset import Dataset
from hybridrec.models.base import Recommender, SignalType


class PopularityRecommender(Recommender):
    """Scores items by (time-decayed) number of distinct interacting users.

    It is the cold-start fallback of the hybrid model and a strong baseline
    that every personalised model must beat.

    Args:
        half_life_days: if set, an interaction that is ``half_life_days`` older
            than the newest interaction counts half as much.
    """

    name = "popularity"
    signal = SignalType.POPULARITY

    def __init__(self, half_life_days: float | None = None) -> None:
        super().__init__()
        if half_life_days is not None and half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        self.half_life_days = half_life_days
        self.scores_: np.ndarray | None = None

    def fit(self, dataset: Dataset) -> Self:
        df = dataset.interactions.drop_duplicates(["user_id", "item_id"], keep="last")
        cols = df["item_id"].map(dataset.item_index).to_numpy()
        if self.half_life_days is not None and len(df):
            age_days = (df["timestamp"].max() - df["timestamp"].to_numpy()) / 86_400.0
            weights = np.power(0.5, age_days / self.half_life_days)
        else:
            weights = np.ones(len(df))
        counts = np.bincount(cols, weights=weights, minlength=dataset.n_items)
        scores = np.log1p(counts)
        top = scores.max() if scores.size else 0.0
        self.scores_ = (scores / top if top > 0 else scores).astype(np.float32)
        self.n_items_ = dataset.n_items
        return self

    def _score(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        assert self.scores_ is not None
        return np.broadcast_to(self.scores_, (user_vectors.shape[0], self.scores_.size)).copy()

    def get_params(self) -> dict[str, object]:
        return {"half_life_days": self.half_life_days}
