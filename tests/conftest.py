from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hybridrec.api import create_app
from hybridrec.config import Settings
from hybridrec.data import Dataset
from hybridrec.data.synthetic import SyntheticConfig, generate_synthetic
from hybridrec.engine import RecommendationEngine
from hybridrec.models import ModelConfig

SMALL = SyntheticConfig(n_users=150, n_items=90, mean_interactions=15, max_interactions=50, seed=7)


@pytest.fixture(scope="session")
def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_synthetic(SMALL)


@pytest.fixture(scope="session")
def dataset(tables: tuple[pd.DataFrame, pd.DataFrame]) -> Dataset:
    return Dataset(*tables)


@pytest.fixture(scope="session")
def small_config() -> ModelConfig:
    return ModelConfig(components={"svd": {"n_factors": 16}, "item_knn": {"n_neighbors": 20}})


@pytest.fixture
def engine(dataset: Dataset, small_config: ModelConfig) -> RecommendationEngine:
    # function-scoped: tests may add live feedback to the engine
    return RecommendationEngine.train(dataset, small_config)


@pytest.fixture
def tiny_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["a", "b", "c", "d"],
            "title": ["Alpha", "Beta", "Gamma", "Delta"],
            "categories": ["Action|Sci-Fi", "Action", "Drama", "Drama|Romance"],
            "tags": ["space|robot", "chase", "family", "love"],
            "description": ["robots in space", "car chase", "family drama", "a love story"],
        }
    )


@pytest.fixture
def tiny_interactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3", "u3", "u3"],
            "item_id": ["a", "b", "a", "b", "c", "d", "a"],
            "weight": [5, 4, 4, 5, 5, 4, 1],
            "timestamp": [1, 2, 3, 4, 5, 6, 7],
        }
    )


@pytest.fixture
def tiny_dataset(tiny_items: pd.DataFrame, tiny_interactions: pd.DataFrame) -> Dataset:
    return Dataset(tiny_items, tiny_interactions)


@pytest.fixture
def client(engine: RecommendationEngine) -> Iterator[TestClient]:
    app = create_app(engine=engine, settings=Settings(max_k=50))
    with TestClient(app) as test_client:
        yield test_client
