"""End-to-end offline workflows: benchmark (with tuning) and cold-start analysis."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hybridrec.data.dataset import Dataset
from hybridrec.evaluation.evaluator import EvaluationResult, Evaluator, tune_hybrid_weights
from hybridrec.evaluation.split import SplitStrategy, holdout_split
from hybridrec.models.content import ContentRecommender
from hybridrec.models.factory import COMPONENT_CLASSES, ModelConfig, build_component, build_hybrid

logger = logging.getLogger(__name__)


def _markdown_table(results: Sequence[EvaluationResult]) -> str:
    rows = [r.as_row() for r in results]
    headers = list(rows[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    for row in rows:
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


@dataclass
class BenchmarkReport:
    k: int
    split: dict[str, Any]
    results: list[EvaluationResult]
    cold_start_results: list[EvaluationResult] = field(default_factory=list)
    cold_start: dict[str, Any] = field(default_factory=dict)
    tuned: dict[str, Any] | None = None
    tuning: dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        parts = [
            f"## Warm users (temporal hold-out, k={self.k})",
            "",
            _markdown_table(self.results),
        ]
        if self.cold_start_results:
            parts += [
                "",
                f"## Cold-start users (only {self.cold_start['history']} known interactions)",
                "",
                _markdown_table(self.cold_start_results),
            ]
        if self.tuned:
            parts += [
                "",
                "## Tuned hybrid configuration",
                "",
                "```json",
                json.dumps(self.tuned, indent=2),
                "```",
            ]
        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        def dump(results: Sequence[EvaluationResult]) -> list[dict[str, Any]]:
            return [
                {"model": r.name, "n_users": r.n_users, "metrics": r.metrics, "params": r.params}
                for r in results
            ]

        return {
            "k": self.k,
            "split": self.split,
            "results": dump(self.results),
            "cold_start": {**self.cold_start, "results": dump(self.cold_start_results)},
            "tuned": self.tuned,
            "tuning": self.tuning,
        }

    def save(self, directory: str | Path) -> tuple[Path, Path]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / "benchmark.json"
        md_path = directory / "benchmark.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown() + "\n", encoding="utf-8")
        return json_path, md_path


def config_with(config: ModelConfig, **hybrid_overrides: Any) -> ModelConfig:
    """Copy of ``config`` with some ``[hybrid]`` settings replaced."""
    data = config.to_dict()
    data["hybrid"].update(hybrid_overrides)
    return ModelConfig.from_dict(data)


def _evaluate_all(
    train: Dataset,
    test: pd.DataFrame,
    hybrids: dict[str, ModelConfig],
    base_config: ModelConfig,
    k: int,
) -> list[EvaluationResult]:
    content = ContentRecommender(**base_config.components.get("content", {})).fit(train)
    evaluator = Evaluator(train, test, k=k, content=content)
    results = []
    for name in COMPONENT_CLASSES:
        model = build_component(name, base_config).fit(train)
        results.append(evaluator.evaluate(name, model.score, model.get_params()))
    for name, cfg in hybrids.items():
        hybrid = build_hybrid(cfg).fit(train)
        results.append(evaluator.evaluate(name, hybrid.score, hybrid.get_params()))
    return results


def make_cold_start_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    fraction: float,
    history: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn a random share of test users into cold-start users.

    Their training history is truncated to their ``history`` most recent
    interactions and the models are retrained on that reduced data, so the
    scenario is free of leakage.
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if history < 1:
        raise ValueError("history must be >= 1")
    rng = np.random.default_rng(seed)
    users = np.sort(test_df["user_id"].unique())
    n_cold = max(1, round(len(users) * fraction))
    cold = set(rng.choice(users, size=n_cold, replace=False))
    is_cold = train_df["user_id"].isin(cold)
    truncated = (
        train_df.loc[is_cold]
        .sort_values(["timestamp", "item_id"], kind="stable")
        .groupby("user_id")
        .tail(history)
    )
    cold_train = pd.concat([train_df.loc[~is_cold], truncated], ignore_index=True)
    return cold_train, test_df.loc[test_df["user_id"].isin(cold)].reset_index(drop=True)


def run_benchmark(
    dataset: Dataset,
    config: ModelConfig | None = None,
    *,
    k: int = 10,
    test_fraction: float = 0.2,
    strategy: SplitStrategy = "temporal",
    tune: bool = True,
    tune_step: float = 0.1,
    cold_start_fraction: float = 0.2,
    cold_start_history: int = 3,
    seed: int = 42,
) -> BenchmarkReport:
    """Compare every component and the hybrid on held-out data.

    * **Warm scenario** - per-user temporal hold-out.
    * **Cold-start scenario** - a share of test users keeps only
      ``cold_start_history`` interactions (``cold_start_fraction=0`` skips it).
    * **Tuning** - hybrid weights and shrinkage are grid-searched on a
      *validation* split carved from the training data only; the test set
      never influences tuning.
    """
    config = config or ModelConfig()
    train_df, test_df = holdout_split(
        dataset.interactions, test_fraction=test_fraction, strategy=strategy, seed=seed
    )
    train = dataset.with_interactions(train_df)

    hybrids: dict[str, ModelConfig] = {"hybrid": config}
    tuned_params: dict[str, Any] | None = None
    tuning: dict[str, Any] = {}
    if tune:
        inner_train_df, valid_df = holdout_split(
            train_df, test_fraction=test_fraction, strategy=strategy, seed=seed
        )
        inner_train = dataset.with_interactions(inner_train_df)
        validator = Evaluator(inner_train, valid_df, k=k)
        all_weights = {name: config.weights.get(name, 0.0) or 0.1 for name in COMPONENT_CLASSES}
        tuning_model = build_hybrid(config_with(config, weights=all_weights)).fit(inner_train)
        tuned_params, best_score, trials = tune_hybrid_weights(
            tuning_model, validator, step=tune_step
        )
        hybrids["hybrid_tuned"] = config_with(config, **tuned_params)
        tuning = {
            "metric": f"ndcg@{k}",
            "validation_score": round(best_score, 6),
            "n_trials": len(trials),
            "step": tune_step,
        }
        logger.info("Tuned hybrid: %s (validation ndcg@%d=%.4f)", tuned_params, k, best_score)

    results = _evaluate_all(train, test_df, hybrids, config, k)
    report = BenchmarkReport(
        k=k,
        split={
            "strategy": strategy,
            "test_fraction": test_fraction,
            "train_interactions": len(train_df),
            "test_interactions": len(test_df),
            "test_users": results[0].n_users,
        },
        results=results,
        tuned=tuned_params,
        tuning=tuning,
    )
    if cold_start_fraction > 0:
        cold_train_df, cold_test_df = make_cold_start_split(
            train_df, test_df, fraction=cold_start_fraction, history=cold_start_history, seed=seed
        )
        cold_train = dataset.with_interactions(cold_train_df)
        report.cold_start_results = _evaluate_all(cold_train, cold_test_df, hybrids, config, k)
        report.cold_start = {
            "fraction": cold_start_fraction,
            "history": cold_start_history,
            "users": report.cold_start_results[0].n_users,
        }
    return report
