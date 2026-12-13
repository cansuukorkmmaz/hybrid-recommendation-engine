"""Offline evaluation and hybrid-weight tuning."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hybridrec.data.dataset import Dataset
from hybridrec.evaluation import metrics
from hybridrec.models.content import ContentRecommender
from hybridrec.models.hybrid import HybridRecommender
from hybridrec.models.popularity import PopularityRecommender
from hybridrec.ranking.normalize import minmax_rows
from hybridrec.ranking.ranker import top_k_batch

logger = logging.getLogger(__name__)

ScoreFn = Callable[[sp.csr_matrix], np.ndarray]


@dataclass
class EvaluationResult:
    name: str
    k: int
    n_users: int
    metrics: dict[str, float]
    params: dict[str, object] = field(default_factory=dict)

    def as_row(self) -> dict[str, object]:
        return {"model": self.name, **{k: round(v, 4) for k, v in self.metrics.items()}}


class Evaluator:
    """Evaluates models on a fixed (train, test) split.

    Training interactions of each test user are excluded from their ranking, so
    the metrics measure the ability to predict *new* items.
    """

    def __init__(
        self,
        train: Dataset,
        test: pd.DataFrame,
        *,
        k: int = 10,
        batch_size: int = 512,
        content: ContentRecommender | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.train = train
        self.k = k
        self.batch_size = batch_size
        test = test.loc[
            test["user_id"].isin(train.user_index) & test["item_id"].isin(train.item_index)
        ]
        self.relevant: dict[int, set[int]] = {
            train.user_index[str(uid)]: {train.item_index[str(i)] for i in group}
            for uid, group in test.groupby("user_id")["item_id"]
        }
        self.users = np.array(sorted(self.relevant), dtype=np.int64)
        if len(self.users) == 0:
            raise ValueError("No evaluable users: the test set does not overlap the train set")
        self.content = content
        pop = PopularityRecommender().fit(train)
        assert pop.scores_ is not None
        self._popularity = pop.scores_

    # ------------------------------------------------------------- internals
    def _batches(self) -> Iterable[np.ndarray]:
        for start in range(0, len(self.users), self.batch_size):
            yield self.users[start : start + self.batch_size]

    def _rank(self, score_fn: ScoreFn) -> np.ndarray:
        matrix = self.train.matrix
        lists = []
        for users in self._batches():
            rows = matrix[users]
            scores = score_fn(rows).astype(np.float64)
            scores[rows.nonzero()] = -np.inf  # never re-recommend seen items
            lists.append(top_k_batch(scores, self.k))
        return np.vstack(lists)

    def compute_metrics(self, ranked: np.ndarray, *, diversity: bool = True) -> dict[str, float]:
        k = self.k
        per_user: dict[str, list[float]] = {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "map": [],
            "hit_rate": [],
        }
        for user, recs in zip(self.users, ranked, strict=True):
            relevant = self.relevant[int(user)]
            per_user["precision"].append(metrics.precision_at_k(recs, relevant, k))
            per_user["recall"].append(metrics.recall_at_k(recs, relevant, k))
            per_user["ndcg"].append(metrics.ndcg_at_k(recs, relevant, k))
            per_user["map"].append(metrics.average_precision_at_k(recs, relevant, k))
            per_user["hit_rate"].append(metrics.hit_rate_at_k(recs, relevant, k))
        result = {f"{name}@{k}": float(np.mean(v)) for name, v in per_user.items()}
        result["coverage"] = metrics.catalog_coverage(ranked.tolist(), self.train.n_items)
        # mean popularity of recommended items (lower = more long-tail / novel)
        result["avg_popularity"] = float(self._popularity[ranked].mean())
        if diversity and self.content is not None:
            ild = [
                metrics.intra_list_diversity(self.content.pairwise_similarity(r)) for r in ranked
            ]
            result["diversity"] = float(np.mean(ild))
        return result

    # ---------------------------------------------------------------- public
    def evaluate(
        self, name: str, score_fn: ScoreFn, params: Mapping[str, object] | None = None
    ) -> EvaluationResult:
        ranked = self._rank(score_fn)
        result = EvaluationResult(
            name, self.k, len(self.users), self.compute_metrics(ranked), dict(params or {})
        )
        logger.info("%-12s ndcg@%d=%.4f", name, self.k, result.metrics[f"ndcg@{self.k}"])
        return result


def weight_grid(names: list[str], step: float = 0.1) -> list[dict[str, float]]:
    """All weight vectors on a simplex grid (weights >= 0, summing to 1)."""
    if not 0 < step <= 1:
        raise ValueError("step must be in (0, 1]")
    units = round(1 / step)
    grid = []
    for combo in itertools.product(range(units + 1), repeat=len(names)):
        if sum(combo) == units:
            grid.append({n: round(c * step, 6) for n, c in zip(names, combo, strict=True)})
    return grid


def tune_hybrid_weights(
    model: HybridRecommender,
    evaluator: Evaluator,
    *,
    step: float = 0.1,
    shrinkages: Iterable[float] = (0.0, 5.0, 10.0),
    metric: str | None = None,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    """Grid-search hybrid weights and the confidence shrinkage.

    Component scores are computed **once** and cached; each configuration then
    only costs a weighted sum and a top-K selection, so hundreds of
    configurations can be tried in seconds. ``model`` must already be fitted
    on ``evaluator.train``; its settings are restored afterwards.

    Returns ``(best_params, best_score, trials)`` where ``best_params`` has the
    keys ``weights``, ``adaptive`` and ``confidence_shrinkage``.
    """
    metric = metric or f"ndcg@{evaluator.k}"
    names = list(model.components)
    matrix = evaluator.train.matrix
    cached = []
    for users in evaluator._batches():
        rows = matrix[users]
        comps = {n: minmax_rows(model.components[n].score(rows)) for n in names}
        cached.append((rows, comps))

    trials: list[dict[str, Any]] = []
    best: dict[str, Any] = {}
    best_score = -np.inf
    original = (dict(model.weights), model.adaptive, model.confidence_shrinkage)
    try:
        for shrinkage in shrinkages:
            model.adaptive = shrinkage > 0
            model.confidence_shrinkage = float(shrinkage)
            for weights in weight_grid(names, step):
                model.weights = weights
                ranked_parts = []
                for rows, comps in cached:
                    active = {n: s for n, s in comps.items() if weights[n] > 0}
                    scores = model.combine(active, model.effective_weights(rows, active))
                    scores = scores.astype(np.float64)
                    scores[rows.nonzero()] = -np.inf
                    ranked_parts.append(top_k_batch(scores, evaluator.k))
                ranked = np.vstack(ranked_parts)
                score = evaluator.compute_metrics(ranked, diversity=False)[metric]
                params = {
                    "weights": weights,
                    "adaptive": shrinkage > 0,
                    "confidence_shrinkage": float(shrinkage),
                }
                trials.append({**params, metric: score})
                if score > best_score + 1e-9:
                    best_score, best = score, params
    finally:
        model.weights, model.adaptive, model.confidence_shrinkage = original
    return best, float(best_score), trials
