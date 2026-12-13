from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hybridrec.data import Dataset, DataValidationError, load_dataset, save_dataset
from hybridrec.data.dataset import split_list
from hybridrec.data.movielens import convert_movielens, download_movielens
from hybridrec.data.synthetic import SyntheticConfig, generate_synthetic


class TestDataset:
    def test_indices_and_matrix(self, tiny_dataset: Dataset) -> None:
        assert tiny_dataset.n_items == 4
        assert tiny_dataset.n_users == 3
        matrix = tiny_dataset.matrix
        assert matrix.shape == (3, 4)
        u1 = tiny_dataset.user_index["u1"]
        assert matrix[u1, tiny_dataset.item_index["a"]] == 5
        assert tiny_dataset.summary()["n_interactions"] == 7

    def test_duplicate_events_are_summed(self, tiny_items: pd.DataFrame) -> None:
        interactions = pd.DataFrame(
            {"user_id": ["u", "u"], "item_id": ["a", "a"], "weight": [1.0, 2.0]}
        )
        ds = Dataset(tiny_items, interactions)
        assert ds.matrix[0, 0] == pytest.approx(3.0)
        assert ds.matrix.nnz == 1

    def test_missing_optional_columns_get_defaults(self, tiny_items: pd.DataFrame) -> None:
        ds = Dataset(tiny_items[["item_id"]], pd.DataFrame({"user_id": [1], "item_id": ["a"]}))
        assert ds.items["title"].tolist() == ["", "", "", ""]
        assert ds.interactions["weight"].tolist() == [1.0]
        assert ds.user_ids.tolist() == ["1"]  # IDs are normalised to strings

    def test_unknown_items_and_bad_weights_dropped(self, tiny_items: pd.DataFrame) -> None:
        interactions = pd.DataFrame(
            {"user_id": ["u"] * 4, "item_id": ["a", "zzz", "b", "c"], "weight": [1, 1, 0, "oops"]}
        )
        ds = Dataset(tiny_items, interactions)
        assert ds.interactions["item_id"].tolist() == ["a"]

    @pytest.mark.parametrize(
        ("items", "interactions", "message"),
        [
            (
                pd.DataFrame({"title": ["x"]}),
                pd.DataFrame({"user_id": [], "item_id": []}),
                "item_id",
            ),
            (
                pd.DataFrame({"item_id": ["a", "a"]}),
                pd.DataFrame({"user_id": [], "item_id": []}),
                "duplicated",
            ),
            (
                pd.DataFrame({"item_id": ["a", " "]}),
                pd.DataFrame({"user_id": [], "item_id": []}),
                "empty",
            ),
            (pd.DataFrame({"item_id": ["a"]}), pd.DataFrame({"item_id": ["a"]}), "missing"),
        ],
    )
    def test_validation_errors(
        self, items: pd.DataFrame, interactions: pd.DataFrame, message: str
    ) -> None:
        with pytest.raises(DataValidationError, match=message):
            Dataset(items, interactions)

    def test_items_to_vector(self, tiny_dataset: Dataset) -> None:
        vec = tiny_dataset.items_to_vector({"a": 2.0, "unknown": 1.0, "c": 1.0})
        assert vec.shape == (1, 4)
        assert vec.toarray().tolist() == [[2.0, 0.0, 1.0, 0.0]]
        assert tiny_dataset.items_to_vector(["b"]).nnz == 1
        with pytest.raises(KeyError):
            tiny_dataset.items_to_vector(["unknown"], strict=True)

    def test_item_record(self, tiny_dataset: Dataset) -> None:
        record = tiny_dataset.item_record("a")
        assert record["categories"] == ["Action", "Sci-Fi"]
        assert record["tags"] == ["space", "robot"]

    def test_split_list(self) -> None:
        assert split_list(" a | b ||c ") == ["a", "b", "c"]
        assert split_list(float("nan")) == []
        assert split_list(None) == []


class TestIO:
    def test_roundtrip(
        self, tmp_path: Path, tiny_items: pd.DataFrame, tiny_interactions: pd.DataFrame
    ) -> None:
        save_dataset(tiny_items, tiny_interactions, tmp_path / "ds")
        ds = load_dataset(tmp_path / "ds")
        assert ds.n_items == 4 and ds.n_interactions == 7

    def test_missing_files_have_helpful_error(self, tmp_path: Path) -> None:
        with pytest.raises(DataValidationError, match="generate-data"):
            load_dataset(tmp_path)

    def test_numeric_like_ids_preserved(self, tmp_path: Path) -> None:
        items = pd.DataFrame({"item_id": ["007", "010"], "title": ["x", "y"]})
        inter = pd.DataFrame({"user_id": ["001"], "item_id": ["007"], "weight": [1]})
        save_dataset(items, inter, tmp_path)
        ds = load_dataset(tmp_path)
        assert ds.item_ids.tolist() == ["007", "010"]
        assert ds.user_ids.tolist() == ["001"]


class TestSynthetic:
    def test_deterministic(self) -> None:
        cfg = SyntheticConfig(n_users=30, n_items=40, seed=1)
        a_items, a_inter = generate_synthetic(cfg)
        b_items, b_inter = generate_synthetic(cfg)
        pd.testing.assert_frame_equal(a_items, b_items)
        pd.testing.assert_frame_equal(a_inter, b_inter)

    def test_schema_and_ranges(self, tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
        items, inter = tables
        assert list(items.columns) == ["item_id", "title", "categories", "tags", "description"]
        assert items["item_id"].is_unique and items["title"].is_unique
        assert inter["weight"].between(1, 5).all()
        assert not inter.duplicated(["user_id", "item_id"]).any()
        per_user = inter.groupby("user_id").size()
        assert per_user.min() >= 5

    def test_large_catalogue_titles_unique(self) -> None:
        items, _ = generate_synthetic(SyntheticConfig(n_users=2, n_items=1000, seed=3))
        assert items["title"].is_unique

    def test_invalid_config(self) -> None:
        with pytest.raises(ValueError):
            generate_synthetic(SyntheticConfig(n_users=0))


def _write_raw_movielens(directory: Path, with_tags: bool = True) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["Toy Story (1995)", "Heat (1995)", "Untitled"],
            "genres": ["Adventure|Animation", "Action|Crime", "(no genres listed)"],
        }
    ).to_csv(directory / "movies.csv", index=False)
    pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [1, 2, 1, 3],
            "rating": [5.0, 2.0, 4.0, 3.5],
            "timestamp": [10, 20, 30, 40],
        }
    ).to_csv(directory / "ratings.csv", index=False)
    if with_tags:
        pd.DataFrame(
            {"userId": [1, 2], "movieId": [1, 1], "tag": ["Pixar", "pixar"], "timestamp": [1, 2]}
        ).to_csv(directory / "tags.csv", index=False)


class TestMovieLens:
    @pytest.mark.parametrize("with_tags", [True, False])
    def test_convert(self, tmp_path: Path, with_tags: bool) -> None:
        raw = tmp_path / "raw"
        _write_raw_movielens(raw, with_tags)
        ds = load_dataset(convert_movielens(raw, tmp_path / "out", min_rating=3.5))
        assert ds.n_items == 3
        assert ds.n_interactions == 3  # the 2.0 rating is filtered out
        toy = ds.item_record("1")
        assert toy["categories"] == ["Adventure", "Animation"]
        assert toy["tags"] == (["pixar"] if with_tags else [])
        assert "1995" in str(toy["description"])
        assert ds.item_record("3")["categories"] == []

    def test_download_from_local_archive(self, tmp_path: Path) -> None:
        raw = tmp_path / "src" / "ml-latest-small"
        _write_raw_movielens(raw)
        archive = tmp_path / "ml.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            for f in raw.iterdir():
                zf.write(f, f"ml-latest-small/{f.name}")
        folder = download_movielens(tmp_path / "dl", url=archive.resolve().as_uri())
        assert (folder / "ratings.csv").is_file()

    def test_download_rejects_path_traversal(self, tmp_path: Path) -> None:
        archive = tmp_path / "evil.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("../escape.txt", "x")
        with pytest.raises(ValueError, match="Unsafe"):
            download_movielens(tmp_path / "dl", url=archive.resolve().as_uri())
        assert not (tmp_path / "escape.txt").exists()


def test_density(tiny_dataset: Dataset) -> None:
    assert tiny_dataset.density() == pytest.approx(7 / 12)
    assert np.isclose(tiny_dataset.matrix.sum(), 28)
