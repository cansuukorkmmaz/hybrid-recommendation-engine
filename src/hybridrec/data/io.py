"""Reading and writing datasets in the engine's canonical CSV layout.

A dataset directory contains two UTF-8 CSV files::

    <dir>/items.csv          item_id,title,categories,tags,description
    <dir>/interactions.csv   user_id,item_id,weight,timestamp

``categories`` and ``tags`` are ``|``-separated lists. Any platform can export
its data into this layout to plug into the engine.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hybridrec.data.dataset import Dataset, DataValidationError

ITEMS_FILE = "items.csv"
INTERACTIONS_FILE = "interactions.csv"


def load_dataset(directory: str | Path) -> Dataset:
    directory = Path(directory)
    items_path = directory / ITEMS_FILE
    interactions_path = directory / INTERACTIONS_FILE
    for path in (items_path, interactions_path):
        if not path.is_file():
            raise DataValidationError(
                f"Expected file not found: {path}. "
                "Run 'hybridrec generate-data' or 'hybridrec download-movielens' first."
            )
    items = pd.read_csv(items_path, dtype={"item_id": str}, keep_default_na=False, encoding="utf-8")
    interactions = pd.read_csv(
        interactions_path, dtype={"user_id": str, "item_id": str}, encoding="utf-8"
    )
    return Dataset(items, interactions)


def save_dataset(items: pd.DataFrame, interactions: pd.DataFrame, directory: str | Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    items.to_csv(directory / ITEMS_FILE, index=False, encoding="utf-8", lineterminator="\n")
    interactions.to_csv(
        directory / INTERACTIONS_FILE, index=False, encoding="utf-8", lineterminator="\n"
    )
    return directory
