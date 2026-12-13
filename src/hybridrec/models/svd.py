"""Matrix factorisation for top-N recommendation (PureSVD)."""

from __future__ import annotations

from typing import Self

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from hybridrec.data.dataset import Dataset
from hybridrec.models.base import Recommender, SignalType


class SVDRecommender(Recommender):
    """PureSVD latent-factor model (Cremonesi, Koren & Turrin, RecSys 2010).

    The user-item matrix ``R`` is approximated by a truncated SVD
    ``R ~ U S V^T``. Items live in a ``k``-dimensional latent space given by
    ``V``; a user (known or new) is *folded in* by projecting their interaction
    vector ``r`` onto that space, and scores are reconstructed as::

        score(r) = r V V^T

    Folding-in means no per-user parameters are stored, so the model handles
    users that were not seen during training.
    """

    name = "svd"
    signal = SignalType.COLLABORATIVE

    def __init__(self, n_factors: int = 64, n_iter: int = 7, random_state: int = 42) -> None:
        super().__init__()
        if n_factors < 1:
            raise ValueError("n_factors must be >= 1")
        self.n_factors = n_factors
        self.n_iter = n_iter
        self.random_state = random_state
        self.item_factors_: np.ndarray | None = None

    def fit(self, dataset: Dataset) -> Self:
        X = dataset.matrix.astype(np.float32)
        max_rank = min(X.shape) - 1
        if max_rank < 1:
            raise ValueError("SVD needs at least 2 users and 2 items")
        k = min(self.n_factors, max_rank)
        svd = TruncatedSVD(n_components=k, n_iter=self.n_iter, random_state=self.random_state)
        svd.fit(X)
        self.item_factors_ = svd.components_.T.astype(np.float32)  # (n_items, k)
        self.n_items_ = X.shape[1]
        return self

    def _score(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        assert self.item_factors_ is not None
        latent = np.asarray(user_vectors @ self.item_factors_)
        return latent @ self.item_factors_.T

    def similar_items(self, item_idx: int) -> np.ndarray:
        self._check_fitted()
        assert self.item_factors_ is not None
        factors = self.item_factors_
        norms = np.linalg.norm(factors, axis=1)
        norms[norms == 0] = 1.0
        sims = (factors @ factors[item_idx]) / (norms * norms[item_idx])
        sims[item_idx] = 0.0
        return sims.astype(np.float32)

    def get_params(self) -> dict[str, object]:
        return {
            "n_factors": self.n_factors,
            "n_iter": self.n_iter,
            "random_state": self.random_state,
        }
