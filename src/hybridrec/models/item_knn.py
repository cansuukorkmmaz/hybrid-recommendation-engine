"""Item-based collaborative filtering (item-kNN with cosine similarity)."""

from __future__ import annotations

from typing import Self

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from hybridrec.data.dataset import Dataset
from hybridrec.models.base import Recommender, SignalType


class ItemKNNRecommender(Recommender):
    """Classic item-to-item collaborative filtering.

    Two items are similar when the same users interacted with both. The
    similarity is cosine over item columns of the user-item matrix with a
    *shrinkage* term that damps similarities supported by few co-occurrences::

        sim(i, j) = cos(i, j) * n_ij / (n_ij + shrinkage)

    Only the ``n_neighbors`` most similar items are kept per item, which keeps
    the model sparse and the scoring fast. The similarity matrix is computed in
    blocks so memory stays bounded for large catalogues.

    A user's score for item ``i`` is ``sum_j r_uj * sim(j, i)``.
    """

    name = "item_knn"
    signal = SignalType.COLLABORATIVE

    def __init__(
        self, n_neighbors: int = 50, shrinkage: float = 10.0, block_size: int = 1024
    ) -> None:
        super().__init__()
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if shrinkage < 0:
            raise ValueError("shrinkage must be >= 0")
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.block_size = block_size
        self.similarity_: sp.csr_matrix | None = None

    def fit(self, dataset: Dataset) -> Self:
        X = dataset.matrix.astype(np.float32)
        n_items = X.shape[1]
        Xn = sp.csc_matrix(normalize(X, axis=0))
        binary = X.copy()
        binary.data[:] = 1.0
        binary_t = sp.csr_matrix(binary.T)
        k = min(self.n_neighbors, max(n_items - 1, 1))

        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        Xn_t = sp.csr_matrix(Xn.T)
        for start in range(0, n_items, self.block_size):
            stop = min(start + self.block_size, n_items)
            sims = (Xn_t[start:stop] @ Xn).toarray()
            if self.shrinkage > 0:
                co = (binary_t[start:stop] @ binary).toarray()
                sims *= co / (co + self.shrinkage)
            local = np.arange(stop - start)
            sims[local, local + start] = 0.0  # no self-similarity
            top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            top_vals = np.take_along_axis(sims, top, axis=1)
            keep = top_vals > 0
            rows.append(np.repeat(local + start, k)[keep.ravel()])
            cols.append(top[keep])
            vals.append(top_vals[keep])

        self.similarity_ = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_items, n_items),
            dtype=np.float32,
        )
        self.n_items_ = n_items
        return self

    def _score(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        assert self.similarity_ is not None
        return (user_vectors @ self.similarity_).toarray()

    def similar_items(self, item_idx: int) -> np.ndarray:
        self._check_fitted()
        assert self.similarity_ is not None
        return self.similarity_[item_idx].toarray().ravel()

    def get_params(self) -> dict[str, object]:
        return {"n_neighbors": self.n_neighbors, "shrinkage": self.shrinkage}
