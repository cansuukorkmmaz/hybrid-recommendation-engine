"""In-memory representation of a recommendation dataset.

A :class:`Dataset` couples two tables:

* ``items`` - the catalogue, one row per item with descriptive metadata
  (``item_id``, ``title``, ``categories``, ``tags``, ``description``).
* ``interactions`` - implicit or explicit feedback
  (``user_id``, ``item_id``, ``weight``, ``timestamp``).

It also builds the integer index mappings and the sparse user-item matrix that
all models consume. Identifiers are always handled as strings so the engine is
agnostic to the ID scheme of the host platform.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from functools import cached_property

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

ITEM_COLUMNS: tuple[str, ...] = ("item_id", "title", "categories", "tags", "description")
INTERACTION_COLUMNS: tuple[str, ...] = ("user_id", "item_id", "weight", "timestamp")
LIST_SEPARATOR = "|"


class DataValidationError(ValueError):
    """Raised when input tables do not satisfy the expected schema."""


def split_list(value: object) -> list[str]:
    """Split a ``|``-separated cell into a clean list of tokens."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [token.strip() for token in str(value).split(LIST_SEPARATOR) if token.strip()]


def _normalise_items(items: pd.DataFrame) -> pd.DataFrame:
    if "item_id" not in items.columns:
        raise DataValidationError("items table must contain an 'item_id' column")
    items = items.copy()
    for column in ITEM_COLUMNS:
        if column not in items.columns:
            items[column] = ""
    items = items.loc[:, list(ITEM_COLUMNS)]
    items["item_id"] = items["item_id"].astype(str).str.strip()
    for column in ITEM_COLUMNS[1:]:
        items[column] = items[column].fillna("").astype(str)
    if (items["item_id"] == "").any():
        raise DataValidationError("items table contains empty item_id values")
    duplicated = items["item_id"].duplicated()
    if duplicated.any():
        raise DataValidationError(
            f"items table contains {int(duplicated.sum())} duplicated item_id values"
        )
    return items.reset_index(drop=True)


def _normalise_interactions(interactions: pd.DataFrame, known_items: set[str]) -> pd.DataFrame:
    missing = {"user_id", "item_id"} - set(interactions.columns)
    if missing:
        raise DataValidationError(f"interactions table is missing columns: {sorted(missing)}")
    interactions = interactions.copy()
    if "weight" not in interactions.columns:
        interactions["weight"] = 1.0
    if "timestamp" not in interactions.columns:
        interactions["timestamp"] = 0
    interactions = interactions.loc[:, list(INTERACTION_COLUMNS)]
    interactions["user_id"] = interactions["user_id"].astype(str).str.strip()
    interactions["item_id"] = interactions["item_id"].astype(str).str.strip()
    interactions["weight"] = pd.to_numeric(interactions["weight"], errors="coerce")
    interactions["timestamp"] = (
        pd.to_numeric(interactions["timestamp"], errors="coerce").fillna(0).astype("int64")
    )

    invalid_weight = interactions["weight"].isna() | (interactions["weight"] <= 0)
    if invalid_weight.any():
        logger.warning(
            "Dropping %d interactions with missing/non-positive weight", int(invalid_weight.sum())
        )
        interactions = interactions.loc[~invalid_weight]

    unknown = ~interactions["item_id"].isin(known_items)
    if unknown.any():
        logger.warning("Dropping %d interactions that reference unknown items", int(unknown.sum()))
        interactions = interactions.loc[~unknown]

    return interactions.reset_index(drop=True)


class Dataset:
    """Validated catalogue + interaction log with index mappings."""

    def __init__(self, items: pd.DataFrame, interactions: pd.DataFrame) -> None:
        self.items = _normalise_items(items)
        self.item_ids: np.ndarray = self.items["item_id"].to_numpy(dtype=object)
        self.item_index: dict[str, int] = {iid: i for i, iid in enumerate(self.item_ids)}

        self.interactions = _normalise_interactions(interactions, set(self.item_index))
        self.user_ids: np.ndarray = np.array(
            sorted(self.interactions["user_id"].unique()), dtype=object
        )
        self.user_index: dict[str, int] = {uid: u for u, uid in enumerate(self.user_ids)}

    # ------------------------------------------------------------------ sizes
    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_interactions(self) -> int:
        return len(self.interactions)

    # ----------------------------------------------------------------- matrix
    @cached_property
    def matrix(self) -> sp.csr_matrix:
        """Sparse ``n_users x n_items`` matrix; duplicate events are summed."""
        rows = self.interactions["user_id"].map(self.user_index).to_numpy()
        cols = self.interactions["item_id"].map(self.item_index).to_numpy()
        data = self.interactions["weight"].to_numpy(dtype=np.float32)
        matrix = sp.csr_matrix(
            (data, (rows, cols)), shape=(self.n_users, self.n_items), dtype=np.float32
        )
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    def density(self) -> float:
        cells = self.n_users * self.n_items
        return float(self.matrix.nnz / cells) if cells else 0.0

    # ---------------------------------------------------------------- helpers
    def items_to_vector(
        self,
        item_weights: Mapping[str, float] | Iterable[str],
        *,
        strict: bool = False,
    ) -> sp.csr_matrix:
        """Build a ``1 x n_items`` interaction vector for an ad-hoc profile.

        Unknown item IDs are ignored unless ``strict`` is true.
        """
        if not isinstance(item_weights, Mapping):
            item_weights = dict.fromkeys(item_weights, 1.0)
        cols: list[int] = []
        data: list[float] = []
        for item_id, weight in item_weights.items():
            idx = self.item_index.get(str(item_id))
            if idx is None:
                if strict:
                    raise KeyError(item_id)
                continue
            cols.append(idx)
            data.append(float(weight))
        vector = sp.csr_matrix(
            (np.asarray(data, dtype=np.float32), (np.zeros(len(cols), dtype=int), cols)),
            shape=(1, self.n_items),
            dtype=np.float32,
        )
        vector.sum_duplicates()
        return vector

    def item_record(self, item_id: str) -> dict[str, object]:
        idx = self.item_index[item_id]
        row = self.items.iloc[idx]
        return {
            "item_id": row["item_id"],
            "title": row["title"],
            "categories": split_list(row["categories"]),
            "tags": split_list(row["tags"]),
            "description": row["description"],
        }

    def summary(self) -> dict[str, float | int]:
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_interactions": self.n_interactions,
            "density": round(self.density(), 6),
        }

    def with_interactions(self, interactions: pd.DataFrame) -> Dataset:
        """Return a new dataset sharing this catalogue but with other interactions."""
        return Dataset(self.items, interactions)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"Dataset(n_users={self.n_users}, n_items={self.n_items}, "
            f"n_interactions={self.n_interactions})"
        )
