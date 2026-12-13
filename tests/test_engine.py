from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from hybridrec.data import Dataset
from hybridrec.engine import RecommendationEngine, UnknownItemError
from hybridrec.models import ContentRecommender, HybridRecommender, ModelConfig


def test_recommendations_exclude_history(engine: RecommendationEngine) -> None:
    user = str(engine.user_ids[0])
    seen = {str(engine.item_ids[i]) for i in engine.user_vector(user).indices}
    result = engine.recommend_for_user(user, k=15)
    assert result.strategy == "personalized"
    assert result.history_size == len(seen)
    assert len(result.items) == 15
    assert not {r.item_id for r in result.items} & seen
    scores = [r.score for r in result.items]
    assert scores == sorted(scores, reverse=True)


def test_include_seen(engine: RecommendationEngine) -> None:
    user = str(engine.user_ids[0])
    seen = {str(engine.item_ids[i]) for i in engine.user_vector(user).indices}
    recs = engine.recommend_for_user(user, k=engine.n_items, exclude_seen=False)
    assert seen <= {r.item_id for r in recs.items}


def test_contributions_and_explanations(engine: RecommendationEngine) -> None:
    result = engine.recommend_for_user(str(engine.user_ids[3]), k=5)
    for rec in result.items:
        assert sum(rec.contributions.values()) == pytest.approx(rec.score, abs=1e-4)
        assert rec.explanation is not None and rec.explanation.message
        if rec.explanation.because_of_item_id:
            assert rec.explanation.because_of_title in rec.explanation.message


def test_cold_start_user(engine: RecommendationEngine) -> None:
    result = engine.recommend_for_user("never-seen", k=5)
    assert result.strategy == "cold_start" and result.history_size == 0
    assert all(
        r.explanation and r.explanation.dominant_signal == "popularity" for r in result.items
    )


def test_filters(engine: RecommendationEngine) -> None:
    user = str(engine.user_ids[1])
    result = engine.recommend_for_user(user, k=5, categories=["horror"])
    assert result.items and all("Horror" in r.categories for r in result.items)
    first = engine.recommend_for_user(user, k=3).items[0].item_id
    hidden = engine.recommend_for_user(user, k=3, exclude_item_ids=[first, "unknown"])
    assert first not in {r.item_id for r in hidden.items}
    assert engine.recommend_for_user(user, k=3, categories=["no-such-genre"]).items == []


def test_diversity_reranking_changes_list(engine: RecommendationEngine) -> None:
    user = str(engine.user_ids[5])
    plain = engine.recommend_for_user(user, k=10)
    diverse = engine.recommend_for_user(user, k=10, diversity=0.8)
    assert len(diverse.items) == 10
    assert plain.items[0].item_id == diverse.items[0].item_id

    def n_categories(items: list) -> int:  # type: ignore[type-arg]
        return len({c for r in items for c in r.categories})

    assert n_categories(diverse.items) >= n_categories(plain.items)


def test_live_feedback_updates_recommendations(engine: RecommendationEngine) -> None:
    before = engine.recommend_for_user("visitor", k=5)
    assert before.strategy == "cold_start"
    size = engine.add_interaction("visitor", "i00010", 5.0)
    assert size == 1 and engine.is_known_user("visitor")
    after = engine.recommend_for_user("visitor", k=5)
    assert after.strategy == "personalized"
    assert "i00010" not in {r.item_id for r in after.items}
    assert [r.item_id for r in before.items] != [r.item_id for r in after.items]
    assert engine.user_history("visitor")[0]["item_id"] == "i00010"
    assert engine.info()["live_feedback"] == {"users": 1, "user_item_pairs": 1}


def test_feedback_validation(engine: RecommendationEngine) -> None:
    with pytest.raises(UnknownItemError):
        engine.add_interaction("u", "missing")
    with pytest.raises(ValueError):
        engine.add_interaction("u", "i00001", 0)
    with pytest.raises(ValueError):
        engine.recommend_for_user("u", k=0)


def test_session_recommendations(engine: RecommendationEngine) -> None:
    result = engine.recommend_for_session({"i00001": 5, "i00002": 3}, k=5)
    assert result.user_id is None and result.history_size == 2
    assert not {"i00001", "i00002"} & {r.item_id for r in result.items}
    assert engine.recommend_for_session([], k=3).strategy == "cold_start"
    with pytest.raises(UnknownItemError):
        engine.recommend_for_session(["nope"])


@pytest.mark.parametrize("method", ["hybrid", "content", "collaborative"])
def test_similar_items(engine: RecommendationEngine, method: str) -> None:
    sims = engine.similar_items("i00001", k=5, method=method)  # type: ignore[arg-type]
    assert 0 < len(sims) <= 5
    assert "i00001" not in {s.item_id for s in sims}
    assert all(s.score > 0 for s in sims)


def test_similar_items_errors(engine: RecommendationEngine) -> None:
    with pytest.raises(UnknownItemError):
        engine.similar_items("nope")
    with pytest.raises(ValueError):
        engine.similar_items("i00001", method="magic")  # type: ignore[arg-type]


def test_collaborative_similarity_requires_component(dataset: Dataset) -> None:
    engine = RecommendationEngine.train(dataset, ModelConfig(weights={"content": 1.0}))
    with pytest.raises(ValueError, match="collaborative"):
        engine.similar_items("i00001", method="collaborative")


def test_engine_requires_content_component(dataset: Dataset) -> None:
    model = HybridRecommender({"c2": ContentRecommender()}, {"c2": 1.0}).fit(dataset)
    with pytest.raises(ValueError, match="content"):
        RecommendationEngine(model, dataset.items, dataset.user_ids, dataset.matrix, ModelConfig())


def test_save_and_load_roundtrip(engine: RecommendationEngine, tmp_path: Path) -> None:
    path = engine.save(tmp_path / "nested" / "model.joblib")
    loaded = RecommendationEngine.load(path)
    user = str(engine.user_ids[2])
    original = [(r.item_id, r.score) for r in engine.recommend_for_user(user, k=10).items]
    restored = [(r.item_id, r.score) for r in loaded.recommend_for_user(user, k=10).items]
    assert original == restored
    assert loaded.info()["n_items"] == engine.n_items
    assert loaded.config == engine.config


def test_load_rejects_foreign_artifacts(tmp_path: Path) -> None:
    path = tmp_path / "other.joblib"
    joblib.dump({"something": "else"}, path)
    with pytest.raises(ValueError, match="compatible"):
        RecommendationEngine.load(path)


def test_item_record_and_info(engine: RecommendationEngine) -> None:
    record = engine.item_record("i00001")
    assert set(record) == {"item_id", "title", "categories", "tags", "description"}
    info = engine.info()
    assert info["components"] and info["dataset"]["n_items"] == engine.n_items
    assert engine.has_item("i00001") and not engine.has_item("zzz")
