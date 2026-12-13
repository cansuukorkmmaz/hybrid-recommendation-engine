"""Common recommender interface.

Every model scores items from *interaction vectors* rather than from stored
user IDs. This single design decision gives the whole engine three properties:

* **fold-in for free** - new interactions change recommendations instantly,
  without retraining;
* **anonymous / session users** - a list of items viewed in the current session
  is enough to personalise;
* **batch evaluation** - many users are scored with one sparse matrix product.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Self

import numpy as np
import scipy.sparse as sp

from hybridrec.data.dataset import Dataset


class SignalType(StrEnum):
    """Family a component belongs to; used by the adaptive hybrid weighting."""

    COLLABORATIVE = "collaborative"
    CONTENT = "content"
    POPULARITY = "popularity"


class NotFittedError(RuntimeError):
    """Raised when a model is used before :meth:`Recommender.fit`."""


class Recommender(ABC):
    """Abstract base class for all scoring models."""

    name: str = "base"
    signal: SignalType = SignalType.COLLABORATIVE

    def __init__(self) -> None:
        self.n_items_: int | None = None

    @abstractmethod
    def fit(self, dataset: Dataset) -> Self:
        """Learn model parameters from ``dataset``."""

    @abstractmethod
    def _score(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        """Return a dense ``(n_users, n_items)`` float32 score matrix."""

    def score(self, user_vectors: sp.spmatrix) -> np.ndarray:
        """Score every item for each row of ``user_vectors``."""
        self._check_fitted()
        vectors = sp.csr_matrix(user_vectors, dtype=np.float32)
        if vectors.shape[1] != self.n_items_:
            raise ValueError(
                f"user_vectors has {vectors.shape[1]} columns, model expects {self.n_items_}"
            )
        return np.asarray(self._score(vectors), dtype=np.float32)

    def similar_items(self, item_idx: int) -> np.ndarray | None:
        """Similarity of ``item_idx`` to every item, or ``None`` if unsupported."""
        return None

    def _check_fitted(self) -> None:
        if self.n_items_ is None:
            raise NotFittedError(f"{type(self).__name__} must be fitted before use")

    def get_params(self) -> dict[str, object]:
        return {}
