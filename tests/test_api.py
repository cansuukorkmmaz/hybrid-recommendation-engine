from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from hybridrec.api import create_app
from hybridrec.config import Settings
from hybridrec.engine import RecommendationEngine


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "X-Process-Time-Ms" in response.headers


def test_model_info(client: TestClient) -> None:
    data = client.get("/api/v1/model").json()
    assert set(data["components"]) == {"svd", "item_knn", "content", "popularity"}
    assert data["n_items"] == 90


def test_user_recommendations(client: TestClient) -> None:
    user = client.get("/api/v1/users?limit=3").json()["users"][0]
    response = client.get(
        f"/api/v1/users/{user}/recommendations", params={"k": 7, "diversity": 0.3}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == user and body["k"] == 7 and len(body["items"]) == 7
    item = body["items"][0]
    assert {"item_id", "title", "categories", "score", "contributions", "explanation"} <= set(item)


def test_default_k_and_filters(client: TestClient) -> None:
    body = client.get(
        "/api/v1/users/u00001/recommendations",
        params=[("categories", "Drama"), ("exclude", "i00001")],
    ).json()
    assert body["k"] == 10
    assert all("Drama" in i["categories"] for i in body["items"])
    assert "i00001" not in {i["item_id"] for i in body["items"]}


def test_validation_errors(client: TestClient) -> None:
    assert client.get("/api/v1/users/u1/recommendations?k=0").status_code == 422
    assert client.get("/api/v1/users/u1/recommendations?k=51").status_code == 422
    assert client.get("/api/v1/users/u1/recommendations?diversity=2").status_code == 422
    assert client.get("/api/v1/users/bad%20id/recommendations").status_code == 422


def test_session_recommendations(client: TestClient) -> None:
    response = client.post(
        "/api/v1/recommendations", json={"items": [{"item_id": "i00003", "weight": 4}], "k": 4}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] is None and body["history_size"] == 1 and len(body["items"]) == 4
    unknown = client.post("/api/v1/recommendations", json={"items": [{"item_id": "zzz"}]})
    assert unknown.status_code == 404
    bad = client.post("/api/v1/recommendations", json={"items": [{"item_id": "i1", "weight": -1}]})
    assert bad.status_code == 422


def test_interaction_flow(client: TestClient) -> None:
    cold = client.get("/api/v1/users/new_user/recommendations?k=3").json()
    assert cold["strategy"] == "cold_start"
    assert client.get("/api/v1/users/new_user/history").status_code == 404

    created = client.post(
        "/api/v1/users/new_user/interactions",
        json={"item_id": "i00005", "weight": 5, "event_type": "rating"},
    )
    assert created.status_code == 201
    assert created.json() == {"user_id": "new_user", "item_id": "i00005", "history_size": 1}

    warm = client.get("/api/v1/users/new_user/recommendations?k=3").json()
    assert warm["strategy"] == "personalized"
    history = client.get("/api/v1/users/new_user/history").json()
    assert history[0]["item_id"] == "i00005" and history[0]["weight"] == 5

    missing = client.post("/api/v1/users/new_user/interactions", json={"item_id": "nope"})
    assert missing.status_code == 404


def test_items(client: TestClient) -> None:
    page = client.get("/api/v1/items", params={"limit": 5, "offset": 2}).json()
    assert page["total"] == 90 and len(page["items"]) == 5 and page["offset"] == 2
    item = client.get("/api/v1/items/i00001").json()
    assert item["item_id"] == "i00001"
    title_word = item["title"].split()[-1]
    found = client.get("/api/v1/items", params={"q": title_word.lower()}).json()
    assert any(i["item_id"] == "i00001" for i in found["items"]) or found["total"] > 20
    category = item["categories"][0]
    by_cat = client.get("/api/v1/items", params={"category": category, "limit": 100}).json()
    assert all(category in i["categories"] for i in by_cat["items"])
    assert client.get("/api/v1/items/unknown").status_code == 404


def test_similar_items(client: TestClient) -> None:
    for method in ("hybrid", "content", "collaborative"):
        body = client.get("/api/v1/items/i00002/similar", params={"k": 3, "method": method}).json()
        assert body["method"] == method and len(body["items"]) == 3
    assert client.get("/api/v1/items/i00002/similar?method=nope").status_code == 422


def test_demo_ui_and_docs(client: TestClient) -> None:
    ui = client.get("/")
    assert ui.status_code == 200 and "Hybrid Recommendation Engine" in ui.text
    assert client.get("/openapi.json").status_code == 200


def test_demo_ui_can_be_disabled(engine: RecommendationEngine) -> None:
    app = create_app(engine=engine, settings=Settings(enable_demo_ui=False))
    with TestClient(app) as c:
        assert c.get("/").status_code == 404


def test_degraded_mode_without_model(tmp_path: Path) -> None:
    app = create_app(settings=Settings(model_path=tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        assert c.get("/health").json() == {
            "status": "degraded",
            "model_loaded": False,
            "version": c.get("/health").json()["version"],
        }
        response = c.get("/api/v1/users/u1/recommendations")
        assert response.status_code == 503
        assert "hybridrec train" in response.json()["detail"]


def test_model_loaded_from_disk(engine: RecommendationEngine, tmp_path: Path) -> None:
    path = engine.save(tmp_path / "model.joblib")
    with TestClient(create_app(settings=Settings(model_path=path))) as c:
        assert c.get("/health").json()["model_loaded"] is True
        assert c.get("/api/v1/users/u00001/recommendations?k=2").status_code == 200


def test_api_key(engine: RecommendationEngine) -> None:
    app = create_app(engine=engine, settings=Settings(api_key="s3cret"))  # type: ignore[arg-type]
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200  # health stays public
        assert c.get("/api/v1/model").status_code == 401
        assert c.get("/api/v1/model", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/api/v1/model", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_cors(engine: RecommendationEngine) -> None:
    app = create_app(engine=engine, settings=Settings(cors_origins=["http://localhost:3000"]))
    with TestClient(app) as c:
        response = c.get("/health", headers={"Origin": "http://localhost:3000"})
        assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
