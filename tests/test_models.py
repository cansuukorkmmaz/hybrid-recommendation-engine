from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from hybridrec.data import Dataset
from hybridrec.models import (
    ContentRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    ModelConfig,
    NotFittedError,
    PopularityRecommender,
    Recommender,
    SVDRecommender,
    build_component,
    build_hybrid,
)
from hybridrec.ranking import minmax_rows

ALL_MODELS = [
    PopularityRecommender,
    ContentRecommender,
    lambda: ItemKNNRecommender(n_neighbors=20),
    lambda: SVDRecommender(n_factors=8),
]


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_scores_have_expected_shape(factory, dataset: Dataset) -> None:  # type: ignore[no-untyped-def]
    model: Recommender = factory().fit(dataset)
    scores = model.score(dataset.matrix[:7])
    assert scores.shape == (7, dataset.n_items)
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("factory", ALL_MODELS)
def test_unfitted_model_raises(factory, dataset: Dataset) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(NotFittedError):
        factory().score(dataset.matrix[:1])


def test_wrong_vector_width(dataset: Dataset) -> None:
    model = PopularityRecommender().fit(dataset)
    with pytest.raises(ValueError, match="columns"):
        model.score(sp.csr_matrix((1, dataset.n_items + 1)))


class TestPopularity:
    def test_most_popular_item_scores_one(self, tiny_dataset: Dataset) -> None:
        model = PopularityRecommender().fit(tiny_dataset)
        scores = model.score(sp.csr_matrix((1, 4)))[0]
        assert scores[tiny_dataset.item_index["a"]] == pytest.approx(1.0)  # 3 users
        assert scores.argmax() == tiny_dataset.item_index["a"]

    def test_time_decay_favours_recent_items(self, tiny_items: pd.DataFrame) -> None:
        day = 86_400
        interactions = pd.DataFrame(
            {
                "user_id": ["u1", "u2", "u3"],
                "item_id": ["a", "a", "b"],
                "timestamp": [0, 0, 100 * day],
            }
        )
        ds = Dataset(tiny_items, interactions)
        plain = PopularityRecommender().fit(ds).score(sp.csr_matrix((1, 4)))[0]
        decayed = PopularityRecommender(half_life_days=7).fit(ds).score(sp.csr_matrix((1, 4)))[0]
        assert plain[0] > plain[1]
        assert decayed[1] > decayed[0]

    def test_invalid_half_life(self) -> None:
        with pytest.raises(ValueError):
            PopularityRecommender(half_life_days=0)


class TestContent:
    def test_similar_items_share_metadata(self, tiny_dataset: Dataset) -> None:
        model = ContentRecommender().fit(tiny_dataset)
        sims = model.similar_items(tiny_dataset.item_index["a"])
        # 'b' shares the Action category with 'a'; 'c' and 'd' share nothing
        assert sims[1] > sims[2] and sims[1] > sims[3]
        assert sims[0] == pytest.approx(1.0, abs=1e-5)

    def test_user_profile_prefers_matching_items(self, tiny_dataset: Dataset) -> None:
        model = ContentRecommender().fit(tiny_dataset)
        scores = model.score(tiny_dataset.items_to_vector(["c"]))[0]
        assert scores[3] > scores[0]  # drama lover -> 'd' (Drama) over 'a' (Action)

    def test_empty_profile_scores_zero(self, tiny_dataset: Dataset) -> None:
        model = ContentRecommender().fit(tiny_dataset)
        assert not model.score(sp.csr_matrix((1, 4))).any()

    def test_works_without_tags_or_text(self, tiny_dataset: Dataset) -> None:
        items = tiny_dataset.items.assign(tags="", description="", title="")
        ds = Dataset(items, tiny_dataset.interactions)
        model = ContentRecommender().fit(ds)
        assert model.pairwise_similarity(np.array([0, 1])).shape == (2, 2)

    def test_all_weights_zero_rejected(self, tiny_dataset: Dataset) -> None:
        with pytest.raises(ValueError):
            ContentRecommender(category_weight=0, tag_weight=0, text_weight=0).fit(tiny_dataset)


class TestItemKNN:
    def test_co_consumed_items_are_neighbours(self, tiny_dataset: Dataset) -> None:
        model = ItemKNNRecommender(shrinkage=0).fit(tiny_dataset)
        sims = model.similar_items(tiny_dataset.item_index["a"])
        assert sims[0] == 0.0  # no self-similarity
        assert sims[1] > sims[3]  # a & b co-occur twice, a & d once

    def test_scores_from_history(self, tiny_dataset: Dataset) -> None:
        model = ItemKNNRecommender(shrinkage=0).fit(tiny_dataset)
        scores = model.score(tiny_dataset.items_to_vector(["c"]))[0]
        assert scores[3] > 0 and scores[1] == 0  # d co-occurs with c, b never does

    def test_blocked_computation_matches_single_block(self, dataset: Dataset) -> None:
        a = ItemKNNRecommender(n_neighbors=15, block_size=7).fit(dataset)
        b = ItemKNNRecommender(n_neighbors=15, block_size=10_000).fit(dataset)
        assert a.similarity_ is not None and b.similarity_ is not None
        np.testing.assert_allclose(a.similarity_.toarray(), b.similarity_.toarray(), atol=1e-6)

    def test_neighbour_limit(self, dataset: Dataset) -> None:
        model = ItemKNNRecommender(n_neighbors=5).fit(dataset)
        assert model.similarity_ is not None
        assert np.diff(model.similarity_.indptr).max() <= 5

    @pytest.mark.parametrize("kwargs", [{"n_neighbors": 0}, {"shrinkage": -1}])
    def test_invalid_params(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            ItemKNNRecommender(**kwargs)  # type: ignore[arg-type]


class TestSVD:
    def test_reconstruction_ranks_training_items_high(self, dataset: Dataset) -> None:
        model = SVDRecommender(n_factors=30).fit(dataset)
        row = dataset.matrix[:1]
        scores = model.score(row)[0]
        seen = row.indices
        unseen = np.setdiff1d(np.arange(dataset.n_items), seen)
        assert scores[seen].mean() > scores[unseen].mean()

    def test_factor_count_is_capped(self, tiny_dataset: Dataset) -> None:
        model = SVDRecommender(n_factors=100).fit(tiny_dataset)
        assert model.item_factors_ is not None
        assert model.item_factors_.shape == (4, 2)  # min(3 users, 4 items) - 1

    def test_similar_items_excludes_self(self, dataset: Dataset) -> None:
        sims = SVDRecommender(n_factors=8).fit(dataset).similar_items(0)
        assert sims[0] == 0.0 and sims.max() <= 1.0 + 1e-6

    def test_too_small_dataset(self, tiny_items: pd.DataFrame) -> None:
        ds = Dataset(tiny_items, pd.DataFrame({"user_id": ["u"], "item_id": ["a"]}))
        with pytest.raises(ValueError, match="at least 2"):
            SVDRecommender().fit(ds)


class TestHybrid:
    def test_scores_bounded(self, dataset: Dataset, small_config: ModelConfig) -> None:
        model = build_hybrid(small_config).fit(dataset)
        scores = model.score(dataset.matrix[:20])
        assert scores.min() >= 0.0 and scores.max() <= 1.0 + 1e-6

    def test_empty_history_falls_back_to_popularity(
        self, dataset: Dataset, small_config: ModelConfig
    ) -> None:
        model = build_hybrid(small_config).fit(dataset)
        empty = sp.csr_matrix((1, dataset.n_items), dtype=np.float32)
        hybrid = model.score(empty)[0]
        popularity = model.components["popularity"].score(empty)[0]
        assert np.argmax(hybrid) == np.argmax(popularity)
        np.testing.assert_allclose(hybrid, minmax_rows(popularity[None, :])[0], atol=1e-5)

    def test_adaptive_confidence(self, dataset: Dataset, small_config: ModelConfig) -> None:
        model = build_hybrid(small_config)
        light = dataset.items_to_vector(["i00001"])
        heavy = dataset.items_to_vector([f"i{i:05d}" for i in range(1, 41)])
        weights_light = model.effective_weights(light)
        weights_heavy = model.effective_weights(heavy)
        assert weights_light["svd"][0] < weights_heavy["svd"][0]
        assert weights_light["content"][0] == weights_heavy["content"][0]
        model.adaptive = False
        assert model.confidence(light)[0] == 1.0
        model.adaptive, model.confidence_shrinkage = True, 0.0
        assert model.confidence(light)[0] == 1.0

    def test_similar_items(self, dataset: Dataset, small_config: ModelConfig) -> None:
        model = build_hybrid(small_config).fit(dataset)
        sims = model.similar_items(3)
        assert sims.shape == (dataset.n_items,) and sims[3] == 0.0

    @pytest.mark.parametrize(
        ("weights", "message"),
        [
            ({"nope": 1.0}, "unknown"),
            ({"content": -1.0}, "non-negative"),
            ({"content": 0.0}, "positive"),
        ],
    )
    def test_invalid_weights(self, weights: dict[str, float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            HybridRecommender({"content": ContentRecommender()}, weights)

    def test_requires_components(self) -> None:
        with pytest.raises(ValueError):
            HybridRecommender({}, {})

    def test_get_params(self, small_config: ModelConfig) -> None:
        params = build_hybrid(small_config).get_params()
        assert params["components"]["svd"]["n_factors"] == 16  # type: ignore[index]


class TestFactory:
    def test_content_always_present(self) -> None:
        model = build_hybrid(ModelConfig(weights={"svd": 1.0, "content": 0.0}))
        assert set(model.components) == {"svd", "content"}
        assert model.weights["content"] == 0.0

    def test_unknown_component(self) -> None:
        with pytest.raises(ValueError):
            build_component("deep_learning")

    def test_toml_roundtrip(self, tmp_path: Path) -> None:
        path = tmp_path / "cfg.toml"
        path.write_text(
            "[hybrid]\nweights = { svd = 0.7, content = 0.3 }\nadaptive = false\n"
            "[components.svd]\nn_factors = 12\n",
            encoding="utf-8",
        )
        cfg = ModelConfig.from_toml(path)
        assert cfg.weights == {"svd": 0.7, "content": 0.3}
        assert cfg.adaptive is False
        assert ModelConfig.from_dict(cfg.to_dict()) == cfg
        model = build_hybrid(cfg)
        assert isinstance(model.components["svd"], SVDRecommender)
        assert model.components["svd"].n_factors == 12

    def test_shipped_default_config_is_valid(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = ModelConfig.from_toml(root / "configs" / "default.toml")
        assert sum(cfg.weights.values()) == pytest.approx(1.0)
        build_hybrid(cfg)

    @pytest.mark.parametrize(
        "data", [{"components": {"bogus": {}}}, {"hybrid": {"weights": {"bogus": 1}}}]
    )
    def test_invalid_config(self, data: dict[str, object]) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            ModelConfig.from_dict(data)  # type: ignore[arg-type]
