"""Content-based filtering with TF-IDF item profiles."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from hybridrec.data.dataset import Dataset, split_list
from hybridrec.models.base import Recommender, SignalType


def _list_tokens(value: str) -> list[str]:
    return [token.lower() for token in split_list(value)]


def _fit_tfidf(vectorizer: TfidfVectorizer, corpus: pd.Series) -> sp.csr_matrix:
    """Fit a vectorizer and L2-normalise rows; empty corpora give a 0-column matrix."""
    try:
        matrix = sp.csr_matrix(vectorizer.fit_transform(corpus))
    except ValueError:  # empty vocabulary (e.g. no tags at all)
        return sp.csr_matrix((len(corpus), 0), dtype=np.float32)
    return sp.csr_matrix(normalize(matrix))


class ContentRecommender(Recommender):
    """Represents each item as a weighted, L2-normalised feature vector.

    Item features are the concatenation of three TF-IDF blocks:

    * categories (exact tokens, e.g. ``Sci-Fi``),
    * tags (exact tokens),
    * free text (title + description, word uni/bi-grams).

    A user profile is the interaction-weighted sum of the vectors of the items
    the user interacted with; items are ranked by cosine similarity to it.
    This works from the very first interaction and for brand-new items, which
    is why it complements collaborative filtering.
    """

    name = "content"
    signal = SignalType.CONTENT

    def __init__(
        self,
        category_weight: float = 1.0,
        tag_weight: float = 0.7,
        text_weight: float = 0.4,
        max_text_features: int = 20_000,
    ) -> None:
        super().__init__()
        self.category_weight = category_weight
        self.tag_weight = tag_weight
        self.text_weight = text_weight
        self.max_text_features = max_text_features
        self.features_: sp.csr_matrix | None = None

    def fit(self, dataset: Dataset) -> Self:
        items = dataset.items
        blocks: list[sp.csr_matrix] = []
        list_vectorizer_kwargs = {
            "tokenizer": _list_tokens,
            "token_pattern": None,
            "lowercase": False,
            "sublinear_tf": True,
        }
        for column, weight in (("categories", self.category_weight), ("tags", self.tag_weight)):
            if weight > 0:
                block = _fit_tfidf(TfidfVectorizer(**list_vectorizer_kwargs), items[column])
                blocks.append(weight * block)
        if self.text_weight > 0:
            text = items["title"] + " " + items["description"]
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=self.max_text_features,
                sublinear_tf=True,
            )
            blocks.append(self.text_weight * _fit_tfidf(vectorizer, text))
        if not blocks:
            raise ValueError("At least one of the feature weights must be positive")
        features = sp.csr_matrix(sp.hstack(blocks, format="csr", dtype=np.float32))
        if features.shape[1] == 0:  # no metadata at all: every item is orthogonal
            features = sp.csr_matrix((dataset.n_items, 1), dtype=np.float32)
        self.features_ = sp.csr_matrix(normalize(features), dtype=np.float32)
        self.n_items_ = dataset.n_items
        return self

    def _score(self, user_vectors: sp.csr_matrix) -> np.ndarray:
        assert self.features_ is not None
        profiles = normalize(user_vectors @ self.features_)
        return (profiles @ self.features_.T).toarray()

    def similar_items(self, item_idx: int) -> np.ndarray:
        self._check_fitted()
        assert self.features_ is not None
        return (self.features_ @ self.features_[item_idx].T).toarray().ravel()

    def pairwise_similarity(self, item_indices: np.ndarray) -> np.ndarray:
        """Dense cosine-similarity matrix among ``item_indices`` (used by MMR)."""
        self._check_fitted()
        assert self.features_ is not None
        block = self.features_[item_indices]
        return (block @ block.T).toarray()

    def get_params(self) -> dict[str, object]:
        return {
            "category_weight": self.category_weight,
            "tag_weight": self.tag_weight,
            "text_weight": self.text_weight,
            "max_text_features": self.max_text_features,
        }
