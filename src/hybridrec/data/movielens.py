"""MovieLens importer.

Downloads the public *MovieLens latest-small* dataset (GroupLens Research,
University of Minnesota) and converts it into the engine's canonical layout.
The raw data is **not** redistributed with this repository; it is fetched on
demand and is subject to the GroupLens usage licence:
https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from hybridrec.data.io import save_dataset

logger = logging.getLogger(__name__)

MOVIELENS_SMALL_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def download_movielens(raw_dir: str | Path, url: str = MOVIELENS_SMALL_URL) -> Path:
    """Download and extract the archive; return the folder containing the CSVs."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "movielens.zip"
        logger.info("Downloading %s", url)
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as fh:
            shutil.copyfileobj(response, fh)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                target = (raw_dir / member).resolve()
                if not target.is_relative_to(raw_dir.resolve()):
                    raise ValueError(f"Unsafe path in archive: {member}")
            zf.extractall(raw_dir)
    candidates = [p.parent for p in raw_dir.rglob("ratings.csv")]
    if not candidates:
        raise FileNotFoundError("ratings.csv not found in the downloaded archive")
    return candidates[0]


def convert_movielens(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    min_rating: float = 3.5,
) -> Path:
    """Convert raw MovieLens CSVs into ``items.csv`` / ``interactions.csv``.

    Ratings below ``min_rating`` are dropped so that the interaction log only
    contains positive feedback (the standard top-N recommendation setting).
    """
    source_dir = Path(source_dir)
    movies = pd.read_csv(source_dir / "movies.csv", encoding="utf-8")
    ratings = pd.read_csv(source_dir / "ratings.csv", encoding="utf-8")

    tags_path = source_dir / "tags.csv"
    if tags_path.is_file():
        tags = pd.read_csv(tags_path, encoding="utf-8")
        tags["tag"] = tags["tag"].astype(str).str.strip().str.lower().str.replace("|", " ")
        tag_lists = (
            tags.groupby("movieId")["tag"]
            .agg(lambda s: "|".join(s.value_counts().index[:15]))
            .rename("tags")
        )
        movies = movies.merge(tag_lists, left_on="movieId", right_index=True, how="left")
    else:
        movies["tags"] = ""

    genres = movies["genres"].fillna("").replace("(no genres listed)", "")
    years = movies["title"].str.extract(_YEAR_RE, expand=False)
    items = pd.DataFrame(
        {
            "item_id": movies["movieId"].astype(str),
            "title": movies["title"].astype(str),
            "categories": genres,
            "tags": movies["tags"].fillna(""),
            "description": [
                f"{g.replace('|', ', ')} film".strip().capitalize()
                + (f" released in {y}" if isinstance(y, str) else "")
                for g, y in zip(genres, years, strict=True)
            ],
        }
    )

    positive = ratings.loc[ratings["rating"] >= min_rating]
    interactions = pd.DataFrame(
        {
            "user_id": positive["userId"].astype(str),
            "item_id": positive["movieId"].astype(str),
            "weight": positive["rating"].astype(float),
            "timestamp": positive["timestamp"].astype("int64"),
        }
    )
    logger.info("MovieLens: %d items, %d positive interactions", len(items), len(interactions))
    return save_dataset(items, interactions, out_dir)
