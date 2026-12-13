from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hybridrec.data import Dataset
from hybridrec.evaluation import Evaluator, holdout_split, tune_hybrid_weights, weight_grid
from hybridrec.evaluation.split import aggregate_interactions
from hybridrec.models import ModelConfig, PopularityRecommender, build_hybrid
from hybridrec.pipeline import make_cold_start_split, run_benchmark


class TestSplit:
    def test_temporal_holdout(self, tiny_interactions: pd.DataFrame) -> None:
        train, test = holdout_split(tiny_interactions, test_fraction=0.34, min_user_interactions=3)
        # only u3 has >= 3 items; its most recent item (a, t=7) is held out
        assert test[["user_id", "item_id"]].values.tolist() == [["u3", "a"]]
        assert len(train) == 6

    def test_properties(self, dataset: Dataset) -> None:
        train, test = holdout_split(dataset.interactions, test_fraction=0.25)
        assert len(train) + len(test) == len(aggregate_interactions(dataset.interactions))
        assert set(test["user_id"]) <= set(train["user_id"])
        merged = train.merge(test, on=["user_id", "item_id"])
        assert merged.empty  # a user's test items never appear in their training data
        last_train = train.groupby("user_id")["timestamp"].max()
        first_test = test.groupby("user_id")["timestamp"].min()
        assert (first_test >= last_train.loc[first_test.index]).all()

    def test_random_split_is_seeded(self, dataset: Dataset) -> None:
        a = holdout_split(dataset.interactions, strategy="random", seed=1)[1]
        b = holdout_split(dataset.interactions, strategy="random", seed=1)[1]
        pd.testing.assert_frame_equal(a, b)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"test_fraction": 0},
            {"test_fraction": 1},
            {"min_user_interactions": 1},
            {"strategy": "magic"},
        ],
    )
    def test_invalid_arguments(
        self, tiny_interactions: pd.DataFrame, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            holdout_split(tiny_interactions, **kwargs)  # type: ignore[arg-type]


class TestEvaluator:
    def test_seen_items_never_recommended(self, dataset: Dataset) -> None:
        train_df, test_df = holdout_split(dataset.interactions)
        train = dataset.with_interactions(train_df)
        evaluator = Evaluator(train, test_df, k=10)
        model = PopularityRecommender().fit(train)
        ranked = evaluator._rank(model.score)
        for user, recs in zip(evaluator.users, ranked, strict=True):
            assert not set(recs) & set(train.matrix[user].indices)

    def test_metrics_keys(self, dataset: Dataset) -> None:
        train_df, test_df = holdout_split(dataset.interactions)
        train = dataset.with_interactions(train_df)
        result = Evaluator(train, test_df, k=5).evaluate(
            "pop", PopularityRecommender().fit(train).score
        )
        assert {
            "precision@5",
            "recall@5",
            "ndcg@5",
            "map@5",
            "hit_rate@5",
            "coverage",
            "avg_popularity",
        } <= set(result.metrics)
        assert all(0.0 <= v <= 1.0 for v in result.metrics.values())
        assert result.as_row()["model"] == "pop"

    def test_no_overlap_raises(self, dataset: Dataset) -> None:
        test = pd.DataFrame({"user_id": ["ghost"], "item_id": ["i00001"]})
        with pytest.raises(ValueError, match="No evaluable users"):
            Evaluator(dataset, test)


class TestTuning:
    def test_weight_grid(self) -> None:
        grid = weight_grid(["a", "b", "c"], step=0.5)
        assert len(grid) == 6
        assert all(sum(w.values()) == pytest.approx(1.0) for w in grid)
        with pytest.raises(ValueError):
            weight_grid(["a"], step=0)

    def test_tuning_finds_valid_configuration(
        self, dataset: Dataset, small_config: ModelConfig
    ) -> None:
        train_df, valid_df = holdout_split(dataset.interactions)
        train = dataset.with_interactions(train_df)
        evaluator = Evaluator(train, valid_df, k=10)
        model = build_hybrid(small_config).fit(train)
        before = dict(model.weights)
        best, score, trials = tune_hybrid_weights(model, evaluator, step=0.5, shrinkages=(0.0, 5.0))
        assert model.weights == before  # settings restored
        assert len(trials) == 2 * len(weight_grid(list(model.components), 0.5))
        assert score == max(t["ndcg@10"] for t in trials)
        assert set(best) == {"weights", "adaptive", "confidence_shrinkage"}


def test_cold_start_split(dataset: Dataset) -> None:
    train_df, test_df = holdout_split(dataset.interactions)
    cold_train, cold_test = make_cold_start_split(
        train_df, test_df, fraction=0.3, history=2, seed=0
    )
    cold_users = set(cold_test["user_id"])
    assert cold_users
    assert (cold_train[cold_train["user_id"].isin(cold_users)].groupby("user_id").size() <= 2).all()
    with pytest.raises(ValueError):
        make_cold_start_split(train_df, test_df, fraction=0, history=2, seed=0)


def test_benchmark_end_to_end(dataset: Dataset, small_config: ModelConfig, tmp_path: Path) -> None:
    report = run_benchmark(dataset, small_config, k=10, tune=True, tune_step=0.5)
    names = [r.name for r in report.results]
    assert names == ["popularity", "content", "item_knn", "svd", "hybrid", "hybrid_tuned"]
    ndcg = {r.name: r.metrics["ndcg@10"] for r in report.results}
    # personalised models must clearly beat the non-personalised baseline
    assert ndcg["hybrid"] > ndcg["popularity"]
    assert ndcg["svd"] > ndcg["popularity"]
    assert report.cold_start_results and report.tuned is not None

    json_path, md_path = report.save(tmp_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["tuned"]["weights"] and len(data["cold_start"]["results"]) == 6
    assert "| hybrid |" in md_path.read_text(encoding="utf-8")


def test_benchmark_without_tuning_or_cold_start(
    dataset: Dataset, small_config: ModelConfig
) -> None:
    report = run_benchmark(dataset, small_config, tune=False, cold_start_fraction=0)
    assert [r.name for r in report.results][-1] == "hybrid"
    assert not report.cold_start_results and report.tuned is None
    assert "Cold-start" not in report.to_markdown()
    assert np.isfinite([r.metrics["ndcg@10"] for r in report.results]).all()
