"""High-level recommendation engine: the reusable component platforms embed.

:class:`RecommendationEngine` wraps a trained :class:`HybridRecommender`
together with the catalogue and the training interaction matrix, and exposes
an ID-based API (``user_id`` / ``item_id`` strings) with filtering, diversity
re-ranking, explanations, real-time feedback and persistence. The REST API is
a thin layer over this class, so the same engine can also be used directly
from Python (batch jobs, notebooks, other services).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from hybridrec import __version__
from hybridrec.data.dataset import Dataset, split_list
from hybridrec.models.base import SignalType
from hybridrec.models.content import ContentRecommender
from hybridrec.models.factory import ModelConfig, build_hybrid
from hybridrec.models.hybrid import HybridRecommender
from hybridrec.models.item_knn import ItemKNNRecommender
from hybridrec.ranking.ranker import mmr_rerank, top_k

logger = logging.getLogger(__name__)

ARTIFACT_FORMAT_VERSION = 1
SimilarityMethod = Literal["hybrid", "content", "collaborative"]
_GENERIC_MESSAGES = {
    SignalType.POPULARITY.value: "Popular with other users",
    SignalType.COLLABORATIVE.value: "Users with similar taste liked this",
    SignalType.CONTENT.value: "Matches your interests",
}


class UnknownItemError(KeyError):
    """Raised when an item ID is not part of the catalogue."""


@dataclass
class Explanation:
    dominant_signal: str
    message: str
    because_of_item_id: str | None = None
    because_of_title: str | None = None


@dataclass
class Recommendation:
    item_id: str
    title: str
    categories: list[str]
    score: float
    contributions: dict[str, float] = field(default_factory=dict)
    explanation: Explanation | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RecommendationResult:
    user_id: str | None
    strategy: Literal["personalized", "cold_start"]
    history_size: int
    items: list[Recommendation]


class RecommendationEngine:
    """Serving-time facade over a trained hybrid model."""

    def __init__(
        self,
        model: HybridRecommender,
        items: pd.DataFrame,
        user_ids: np.ndarray,
        user_matrix: sp.csr_matrix,
        config: ModelConfig,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if "content" not in model.components:
            raise ValueError("The hybrid model must contain a 'content' component")
        self.model = model
        self.items = items.reset_index(drop=True)
        self.item_ids = self.items["item_id"].to_numpy(dtype=object)
        self.item_index = {iid: i for i, iid in enumerate(self.item_ids)}
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.user_index = {uid: u for u, uid in enumerate(self.user_ids)}
        self.user_matrix = sp.csr_matrix(user_matrix, dtype=np.float32)
        self.config = config
        self.metadata = dict(metadata or {})
        self._categories = [
            frozenset(c.lower() for c in split_list(v)) for v in self.items["categories"]
        ]
        self._overlay: dict[str, dict[int, float]] = {}
        self._lock = threading.RLock()

    # ============================================================ lifecycle
    @classmethod
    def train(
        cls,
        dataset: Dataset,
        config: ModelConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> RecommendationEngine:
        config = config or ModelConfig()
        model = build_hybrid(config).fit(dataset)
        meta = {
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "hybridrec_version": __version__,
            "dataset": dataset.summary(),
            **(metadata or {}),
        }
        return cls(model, dataset.items, dataset.user_ids, dataset.matrix, config, meta)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "model": self.model,
            "items": self.items,
            "user_ids": self.user_ids,
            "user_matrix": self.user_matrix,
            "config": self.config.to_dict(),
            "metadata": self.metadata,
        }
        joblib.dump(state, path, compress=3)
        logger.info("Saved engine artifact to %s", path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> RecommendationEngine:
        """Load an artifact created by :meth:`save`.

        Artifacts are pickles: only load files you created yourself.
        """
        state = joblib.load(Path(path))
        if not isinstance(state, dict) or state.get("format_version") != ARTIFACT_FORMAT_VERSION:
            raise ValueError(f"{path} is not a compatible hybridrec artifact; retrain the model")
        return cls(
            state["model"],
            state["items"],
            state["user_ids"],
            state["user_matrix"],
            ModelConfig.from_dict(state["config"]),
            state["metadata"],
        )

    # ============================================================== helpers
    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def content_model(self) -> ContentRecommender:
        model = self.model.components["content"]
        assert isinstance(model, ContentRecommender)
        return model

    def _item_idx(self, item_id: str) -> int:
        try:
            return self.item_index[str(item_id)]
        except KeyError:
            raise UnknownItemError(item_id) from None

    def has_item(self, item_id: str) -> bool:
        return str(item_id) in self.item_index

    def is_known_user(self, user_id: str) -> bool:
        return user_id in self.user_index or user_id in self._overlay

    def user_vector(self, user_id: str) -> sp.csr_matrix:
        """Training history plus live feedback of ``user_id`` (may be empty)."""
        u = self.user_index.get(user_id)
        row = (
            self.user_matrix[u]
            if u is not None
            else sp.csr_matrix((1, self.n_items), dtype=np.float32)
        )
        with self._lock:
            extra = dict(self._overlay.get(user_id, {}))
        if extra:
            cols = np.fromiter(extra.keys(), dtype=np.int64)
            vals = np.fromiter(extra.values(), dtype=np.float32)
            row = row + sp.csr_matrix((vals, (np.zeros_like(cols), cols)), shape=(1, self.n_items))
        return sp.csr_matrix(row, dtype=np.float32)

    def session_vector(self, item_weights: Mapping[str, float] | Iterable[str]) -> sp.csr_matrix:
        if not isinstance(item_weights, Mapping):
            item_weights = dict.fromkeys(item_weights, 1.0)
        cols, vals = [], []
        for item_id, weight in item_weights.items():
            cols.append(self._item_idx(item_id))
            vals.append(float(weight))
        vec = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (np.zeros(len(cols), dtype=np.int64), cols)),
            shape=(1, self.n_items),
        )
        vec.sum_duplicates()
        return vec

    def item_record(self, item_id: str) -> dict[str, Any]:
        row = self.items.iloc[self._item_idx(item_id)]
        return {
            "item_id": str(row["item_id"]),
            "title": str(row["title"]),
            "categories": split_list(row["categories"]),
            "tags": split_list(row["tags"]),
            "description": str(row["description"]),
        }

    def _build_mask(
        self,
        vector: sp.csr_matrix,
        exclude_seen: bool,
        exclude_item_ids: Iterable[str] | None,
        categories: Iterable[str] | None,
    ) -> np.ndarray:
        mask = np.zeros(self.n_items, dtype=bool)
        if exclude_seen:
            mask[vector.indices] = True
        for item_id in exclude_item_ids or ():
            idx = self.item_index.get(str(item_id))
            if idx is not None:
                mask[idx] = True
        wanted = {c.lower() for c in categories or ()}
        if wanted:
            mask |= np.array([not (wanted & cats) for cats in self._categories])
        return mask

    # ============================================================ recommend
    def _recommend_vector(
        self,
        vector: sp.csr_matrix,
        *,
        k: int,
        exclude_seen: bool,
        diversity: float,
        categories: Iterable[str] | None,
        exclude_item_ids: Iterable[str] | None,
    ) -> list[Recommendation]:
        if k < 1:
            raise ValueError("k must be >= 1")
        components = self.model.score_components(vector)
        eff = self.model.effective_weights(vector, components)
        final = self.model.combine(components, eff)[0]
        mask = self._build_mask(vector, exclude_seen, exclude_item_ids, categories)

        pool = k if diversity == 0 else max(5 * k, 50)
        candidates = top_k(final, pool, exclude=mask)
        if diversity > 0 and len(candidates):
            candidates = mmr_rerank(
                candidates, final[candidates], self.content_model.pairwise_similarity, k, diversity
            )
        candidates = candidates[:k]

        weight_sum = sum(float(eff[n][0]) for n in components) or 1.0
        history = vector.indices
        results = []
        for idx in candidates:
            contributions = {
                n: round(float(eff[n][0]) * float(s[0, idx]) / weight_sum, 6)
                for n, s in components.items()
            }
            results.append(
                Recommendation(
                    item_id=str(self.item_ids[idx]),
                    title=str(self.items.at[int(idx), "title"]),
                    categories=split_list(self.items.at[int(idx), "categories"]),
                    score=round(float(final[idx]), 6),
                    contributions=contributions,
                    explanation=self._explain(int(idx), history, contributions),
                )
            )
        return results

    def _explain(
        self, idx: int, history: np.ndarray, contributions: Mapping[str, float]
    ) -> Explanation:
        signals: dict[str, float] = {}
        for name, value in contributions.items():
            signal = self.model.components[name].signal.value
            signals[signal] = signals.get(signal, 0.0) + value
        dominant = max(signals, key=signals.__getitem__) if signals else "popularity"

        anchor: int | None = None
        if len(history):
            knn = self.model.components.get("item_knn")
            sims: np.ndarray | None = None
            if dominant == SignalType.COLLABORATIVE and isinstance(knn, ItemKNNRecommender):
                assert knn.similarity_ is not None
                sims = knn.similarity_[history][:, idx].toarray().ravel()
            if sims is None or sims.max() <= 0:
                features = self.content_model.features_
                assert features is not None
                sims = (features[history] @ features[idx].T).toarray().ravel()
            if sims.max() > 0:
                anchor = int(history[int(np.argmax(sims))])

        if dominant == SignalType.POPULARITY or anchor is None:
            return Explanation(dominant, _GENERIC_MESSAGES[dominant])
        title = str(self.items.at[anchor, "title"])
        if dominant == SignalType.COLLABORATIVE:
            message = f"People who liked '{title}' also liked this"
        else:
            message = f"Similar to '{title}'"
        return Explanation(dominant, message, str(self.item_ids[anchor]), title)

    def recommend_for_user(
        self,
        user_id: str,
        k: int = 10,
        *,
        exclude_seen: bool = True,
        diversity: float = 0.0,
        categories: Iterable[str] | None = None,
        exclude_item_ids: Iterable[str] | None = None,
    ) -> RecommendationResult:
        vector = self.user_vector(user_id)
        items = self._recommend_vector(
            vector,
            k=k,
            exclude_seen=exclude_seen,
            diversity=diversity,
            categories=categories,
            exclude_item_ids=exclude_item_ids,
        )
        strategy: Literal["personalized", "cold_start"] = (
            "personalized" if vector.nnz else "cold_start"
        )
        return RecommendationResult(user_id, strategy, int(vector.nnz), items)

    def recommend_for_session(
        self,
        item_weights: Mapping[str, float] | Iterable[str],
        k: int = 10,
        *,
        exclude_seen: bool = True,
        diversity: float = 0.0,
        categories: Iterable[str] | None = None,
        exclude_item_ids: Iterable[str] | None = None,
    ) -> RecommendationResult:
        """Recommend for an anonymous visitor from the items of their session."""
        vector = self.session_vector(item_weights)
        items = self._recommend_vector(
            vector,
            k=k,
            exclude_seen=exclude_seen,
            diversity=diversity,
            categories=categories,
            exclude_item_ids=exclude_item_ids,
        )
        strategy: Literal["personalized", "cold_start"] = (
            "personalized" if vector.nnz else "cold_start"
        )
        return RecommendationResult(None, strategy, int(vector.nnz), items)

    def similar_items(
        self, item_id: str, k: int = 10, method: SimilarityMethod = "hybrid"
    ) -> list[Recommendation]:
        idx = self._item_idx(item_id)
        if method == "content":
            sims = self.content_model.similar_items(idx)
        elif method == "collaborative":
            component = self.model.components.get("item_knn") or self.model.components.get("svd")
            if component is None:
                raise ValueError("No collaborative component is configured")
            result = component.similar_items(idx)
            assert result is not None
            sims = result
        elif method == "hybrid":
            sims = self.model.similar_items(idx)
        else:
            raise ValueError(f"Unknown similarity method: {method}")
        exclude = np.zeros(self.n_items, dtype=bool)
        exclude[idx] = True
        exclude |= sims <= 0
        return [
            Recommendation(
                item_id=str(self.item_ids[j]),
                title=str(self.items.at[int(j), "title"]),
                categories=split_list(self.items.at[int(j), "categories"]),
                score=round(float(sims[j]), 6),
            )
            for j in top_k(sims, k, exclude=exclude)
        ]

    # ============================================================= feedback
    def add_interaction(self, user_id: str, item_id: str, weight: float = 1.0) -> int:
        """Record live feedback; it affects this user's next recommendations.

        Live feedback is kept in memory and is folded into the user's profile
        immediately (all models score from interaction vectors). Persist it in
        your platform's event store and retrain periodically to make it part of
        the learned model. Returns the user's new history size.
        """
        if weight <= 0:
            raise ValueError("weight must be positive")
        idx = self._item_idx(item_id)
        with self._lock:
            user = self._overlay.setdefault(user_id, {})
            user[idx] = user.get(idx, 0.0) + float(weight)
        return int(self.user_vector(user_id).nnz)

    def user_history(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        vector = self.user_vector(user_id)
        order = np.argsort(-vector.data, kind="stable")[:limit]
        return [
            {
                **self.item_record(str(self.item_ids[vector.indices[i]])),
                "weight": float(vector.data[i]),
            }
            for i in order
        ]

    def info(self) -> dict[str, Any]:
        with self._lock:
            live_users = len(self._overlay)
            live_events = sum(len(v) for v in self._overlay.values())
        return {
            **self.metadata,
            "n_items": self.n_items,
            "n_users": len(self.user_ids),
            "components": list(self.model.components),
            "weights": dict(self.model.weights),
            "adaptive": self.model.adaptive,
            "confidence_shrinkage": self.model.confidence_shrinkage,
            "live_feedback": {"users": live_users, "user_item_pairs": live_events},
        }
