"""Train/test splitting strategies for offline evaluation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

SplitStrategy = Literal["temporal", "random"]


def aggregate_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    """Collapse repeated events to one row per (user, item)."""
    return interactions.groupby(["user_id", "item_id"], as_index=False, sort=False).agg(
        weight=("weight", "sum"), timestamp=("timestamp", "max")
    )


def holdout_split(
    interactions: pd.DataFrame,
    *,
    test_fraction: float = 0.2,
    min_user_interactions: int = 5,
    strategy: SplitStrategy = "temporal",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user holdout split.

    For every user with at least ``min_user_interactions`` distinct items, a
    ``test_fraction`` share (at least one item) is moved to the test set:

    * ``temporal`` - the most recent interactions (simulates predicting the
      future from the past, avoiding look-ahead leakage);
    * ``random`` - a random subset.

    Users below the threshold stay entirely in the training set. Every test
    user therefore also appears in training, and a user's test items never
    appear in that user's training history.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    if min_user_interactions < 2:
        raise ValueError("min_user_interactions must be >= 2")

    df = aggregate_interactions(interactions)
    rng = np.random.default_rng(seed)
    if strategy == "temporal":
        df = df.sort_values(["user_id", "timestamp", "item_id"], kind="stable")
    elif strategy == "random":
        df = df.assign(_r=rng.random(len(df))).sort_values(["user_id", "_r"]).drop(columns="_r")
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    counts = df.groupby("user_id")["item_id"].transform("size")
    position = df.groupby("user_id").cumcount()
    n_test = np.maximum(1, np.floor(counts * test_fraction)).astype(int)
    is_test = (counts >= min_user_interactions) & (position >= counts - n_test)

    train = df.loc[~is_test].reset_index(drop=True)
    test = df.loc[is_test].reset_index(drop=True)
    return train, test
