# Hybrid Recommendation Engine

[![CI](https://github.com/cansuukorkmmaz/hybrid-recommendation-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/cansuukorkmmaz/hybrid-recommendation-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Code style](https://img.shields.io/badge/code%20style-ruff-261230)

A reusable recommendation **service** that produces personalised recommendations from user
behaviour *and* item metadata. It blends **collaborative filtering** (item-kNN + matrix
factorisation), **content-based filtering** (TF-IDF item profiles) and a **popularity prior**
into one adaptive hybrid ranker, and exposes it through a documented **REST API** that any
platform (web shop, streaming app, news site, mobile app) can call.

> Türkçe açıklama için: [README.tr.md](README.tr.md)

![Demo UI](docs/demo.png)

## Highlights

| Area | What is implemented |
|---|---|
| Collaborative filtering | Item-kNN (cosine + shrinkage, top-k pruning, blocked computation) and PureSVD matrix factorisation with *fold-in* |
| Content-based filtering | TF-IDF over categories, tags and free text; user profiles as weighted item-vector sums |
| Hybrid ranking | Per-user min-max normalisation, weighted blend, **adaptive weights** by history length, popularity fallback |
| Ranking quality | MMR **diversity re-ranking**, category filters, exclusion lists, "seen" filtering |
| Explainability | Per-item score breakdown by component + human-readable reason ("People who liked X also liked this") |
| Real-time | New interactions change recommendations **immediately** without retraining |
| Cold start | Anonymous / session-based recommendations, popularity fallback for brand-new users |
| Evaluation | Temporal hold-out, Precision/Recall/NDCG/MAP/HitRate@K, coverage, diversity, popularity bias, **cold-start scenario**, leakage-free weight tuning |
| Engineering | FastAPI + Pydantic v2, OpenAPI docs, API-key auth, CORS, config via TOML/env vars, Docker, CI on Linux + Windows, 98 % test coverage, ruff + mypy |

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (CLI)"]
        D[(items.csv<br/>interactions.csv)] --> DS[Dataset<br/>validation + sparse matrix]
        DS --> T[Train components]
        DS --> B[Benchmark & tune<br/>temporal split]
        T --> A[(model.joblib)]
    end
    subgraph Online["Online (FastAPI)"]
        A --> E[RecommendationEngine]
        E --> C1[Item-kNN]
        E --> C2[PureSVD]
        E --> C3[Content TF-IDF]
        E --> C4[Popularity]
        C1 & C2 & C3 & C4 --> H[Adaptive hybrid blend]
        H --> R[Filters + MMR re-rank<br/>+ explanations]
    end
    Client([Web / mobile / backend]) -- REST --> R
    Client -- feedback --> E
```

More detail: [docs/architecture.md](docs/architecture.md).

### The key design decision

Every model scores items **from an interaction vector**, not from a stored user ID:

```
score(user) = f( r_user )      where r_user is the (sparse) vector of items the user interacted with
```

That single interface gives the engine three properties for free:

1. **Fold-in / real-time updates** - a new click changes `r_user`, so recommendations change
   instantly; no retraining is required.
2. **Anonymous sessions** - a visitor who viewed three items gets personalised results.
3. **Fast batch evaluation** - thousands of users are scored with one sparse matrix product.

## How it works

| Component | Idea | Score for user *u* and item *i* |
|---|---|---|
| `item_knn` | Items consumed by the same users are similar. Cosine similarity with shrinkage `n_ij / (n_ij + λ)`, top-50 neighbours kept. | `Σ_j r_uj · sim(j, i)` |
| `svd` | PureSVD (Cremonesi et al., 2010): truncated SVD `R ≈ U Σ Vᵀ`; users are folded in, so no per-user parameters. | `r_u V Vᵀ` |
| `content` | TF-IDF features from categories, tags and text, L2-normalised. Works from the first interaction and for brand-new items. | `cos(profile_u, x_i)` |
| `popularity` | Log of distinct users (optional time decay). Baseline and cold-start fallback. | `log(1 + n_i)` |

**Hybrid blend.** Component scores are min-max normalised per user so that cosine values,
latent dot products and counts become comparable, then combined:

```
score(u, i) = Σ_c  w_c(u) · ŝ_c(u, i)  /  Σ_c w_c(u)
w_c(u)     = w_c · α(u)   for collaborative components,   α(u) = n_u / (n_u + β)
```

Users with little history therefore lean on content and popularity; heavy users on
collaborative signals. Components without any signal for a user (e.g. content for an empty
profile) are dropped from that user's blend, so new users fall back to popularity.

**Diversity.** Optional Maximal Marginal Relevance re-ranking trades relevance for variety:
`(1 - λ)·rel(i) - λ·max_{j ∈ selected} sim(i, j)`, with `λ` set per request (`diversity=0..1`).

## Results

Reproduce with `hybridrec benchmark` (synthetic dataset: 800 users, 500 items, 32.6k
interactions; per-user temporal hold-out of the latest 20 %; K = 10).

**Warm users**

| model | precision@10 | recall@10 | ndcg@10 | map@10 | hit_rate@10 | coverage |
|---|---:|---:|---:|---:|---:|---:|
| popularity | 0.037 | 0.054 | 0.050 | 0.021 | 0.289 | 0.046 |
| content | 0.237 | 0.359 | 0.346 | 0.234 | 0.783 | 1.000 |
| item_knn | 0.294 | 0.447 | 0.470 | 0.343 | 0.873 | 0.892 |
| svd | 0.321 | 0.489 | 0.518 | 0.383 | 0.911 | 0.956 |
| **hybrid** (default) | 0.320 | 0.490 | **0.521** | **0.391** | 0.909 | 0.906 |
| hybrid_tuned | 0.327 | 0.500 | **0.530** | **0.397** | 0.918 | 0.888 |

**Cold-start users** (160 test users that keep only their 3 most recent interactions; models retrained)

| model | precision@10 | recall@10 | ndcg@10 | hit_rate@10 |
|---|---:|---:|---:|---:|
| popularity | 0.027 | 0.046 | 0.043 | 0.244 |
| content | 0.088 | 0.166 | 0.127 | 0.531 |
| item_knn | 0.101 | 0.205 | 0.160 | 0.613 |
| svd | 0.087 | 0.180 | 0.147 | 0.644 |
| **hybrid** (default) | **0.111** | **0.222** | **0.175** | **0.688** |
| hybrid_tuned | 0.100 | 0.214 | 0.168 | 0.688 |

What the numbers say:

- Every personalised model beats the popularity baseline by an order of magnitude.
- The hybrid is the best model in both scenarios. The gain is small for warm users
  (+0.5 % NDCG over SVD) but large for cold-start users (**+9.5 % NDCG over the best single
  model, +19 % over SVD**): with three interactions, content similarity fills the gap left
  by sparse collaborative signals.
- Weights tuned on a validation split (built from training data only, so the test set
  never leaks into tuning) are best for warm users but give part of the cold-start gain away.
  That is why the shipped default keeps a larger content weight: it is the more robust choice
  when many users are new.

> The synthetic data deliberately contains both a metadata-visible taste signal and a hidden
> latent signal, so absolute values are higher than on real data. Run the same benchmark on
> MovieLens (below) for real-world numbers.

## Quick start

Requirements: Python 3.11+ and Git.

**Windows (PowerShell)**

```powershell
git clone https://github.com/cansuukorkmmaz/hybrid-recommendation-engine.git
cd hybrid-recommendation-engine
py -3.12 -m venv .venv            # or: python -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -e ".[dev]"
```

**macOS / Linux**

```bash
git clone https://github.com/cansuukorkmmaz/hybrid-recommendation-engine.git
cd hybrid-recommendation-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

**Then (any OS)**

```bash
hybridrec generate-data            # writes data/synthetic/{items,interactions}.csv
hybridrec benchmark                # compares all models, writes reports/benchmark.md
hybridrec train                    # trains on all data -> artifacts/model.joblib
hybridrec recommend --user u00042 -k 5
hybridrec serve                    # http://127.0.0.1:8000  (demo UI)  /docs (Swagger)
```

### Docker

```bash
docker compose up --build          # image ships with a demo model; open http://localhost:8000
```

## REST API

Interactive documentation is served at `/docs` (Swagger UI) and `/redoc`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness + whether a model is loaded |
| GET | `/api/v1/model` | Model metadata, weights, training data summary |
| GET | `/api/v1/users/{user_id}/recommendations` | Personalised top-K (`k`, `diversity`, `categories`, `exclude`, `exclude_seen`) |
| POST | `/api/v1/recommendations` | Recommendations for an anonymous session (list of items) |
| POST | `/api/v1/users/{user_id}/interactions` | Record feedback; affects the next request immediately |
| GET | `/api/v1/users/{user_id}/history` | A user's interaction history |
| GET | `/api/v1/items` | Browse / search the catalogue (`q`, `category`, paging) |
| GET | `/api/v1/items/{item_id}` | Item details |
| GET | `/api/v1/items/{item_id}/similar` | "More like this" (`method` = `hybrid` / `content` / `collaborative`) |

Example (on Windows use `curl.exe`, or `Invoke-RestMethod`):

```bash
curl "http://127.0.0.1:8000/api/v1/users/u00042/recommendations?k=2&diversity=0.3"
```

```json
{
  "user_id": "u00042",
  "strategy": "personalized",
  "history_size": 24,
  "k": 2,
  "items": [
    {
      "item_id": "i00408",
      "title": "The Restless Signal",
      "categories": ["Drama"],
      "score": 0.725104,
      "contributions": {"svd": 0.236, "item_knn": 0.178, "content": 0.221, "popularity": 0.090},
      "explanation": {
        "dominant_signal": "collaborative",
        "message": "People who liked 'The Iron Circuit' also liked this",
        "because_of_item_id": "i00207",
        "because_of_title": "The Iron Circuit"
      }
    }
  ]
}
```

```bash
# real-time feedback
curl -X POST http://127.0.0.1:8000/api/v1/users/new-visitor/interactions \
     -H "Content-Type: application/json" -d '{"item_id": "i00010", "weight": 5}'
```

## Using your own data

The engine is domain-agnostic. Export two UTF-8 CSV files into a folder:

| File | Columns |
|---|---|
| `items.csv` | `item_id`, `title`, `categories` (pipe-separated, e.g. `Action\|Sci-Fi`), `tags` (pipe-separated), `description` |
| `interactions.csv` | `user_id`, `item_id`, `weight` (rating, or e.g. view=1 / cart=3 / purchase=5), `timestamp` (unix seconds) |

Only `item_id` (items) and `user_id` + `item_id` (interactions) are mandatory; missing columns get defaults. Invalid
rows (unknown items, non-positive weights) are dropped with a log message. Then:

```bash
hybridrec benchmark --data path/to/folder
hybridrec train --data path/to/folder --out artifacts/model.joblib
```

### MovieLens

```bash
hybridrec download-movielens       # GroupLens ml-latest-small -> data/movielens
hybridrec benchmark --data data/movielens
```

The dataset is downloaded on demand and is not redistributed in this repository
(F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 2015;
see the [GroupLens licence](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)).

## Configuration

* **Model** - `configs/default.toml` (weights, adaptive weighting, component hyper-parameters).
  Pass another file with `--config`. The `benchmark` command prints tuned weights you can paste in.
* **Service** - environment variables or a `.env` file (see `.env.example`):
  `HYBRIDREC_MODEL_PATH`, `HYBRIDREC_DEFAULT_K`, `HYBRIDREC_MAX_K`, `HYBRIDREC_API_KEY`,
  `HYBRIDREC_CORS_ORIGINS`, `HYBRIDREC_ENABLE_DEMO_UI`.

## Use as a Python library

```python
from hybridrec.data import load_dataset
from hybridrec.engine import RecommendationEngine
from hybridrec.models import ModelConfig

engine = RecommendationEngine.train(
    load_dataset("data/synthetic"), ModelConfig.from_toml("configs/default.toml")
)
result = engine.recommend_for_user("u00042", k=5, diversity=0.2)
for rec in result.items:
    print(rec.title, rec.score, rec.explanation.message)

engine.recommend_for_session(["i00001", "i00042"], k=5)  # anonymous visitor
engine.similar_items("i00001", k=5, method="content")
engine.save("artifacts/model.joblib")
```

## Project structure

```
src/hybridrec/
├── data/          dataset validation, CSV I/O, synthetic generator, MovieLens importer
├── models/        popularity, content, item_knn, svd, hybrid, config-driven factory
├── ranking/       normalisation, top-K, MMR diversity re-ranking
├── evaluation/    splits, ranking metrics, evaluator, weight tuning
├── engine.py      serving facade: filters, explanations, live feedback, persistence
├── pipeline.py    benchmark workflow (warm + cold-start + tuning)
├── api/           FastAPI app, Pydantic schemas, demo UI
├── config.py      runtime settings (env vars)
└── cli.py         `hybridrec` command
tests/             134 tests (unit, integration, API, CLI)
configs/           model configuration
```

## Development

```bash
pytest --cov              # tests + coverage
ruff check . && ruff format --check .
mypy
```

CI runs linting, type checks and the test suite on Ubuntu **and Windows** for Python 3.11–3.13,
then builds the Docker image and smoke-tests the running container.

## Used by

[ShopSense](https://github.com/cansuukorkmmaz/shopsense) is a Java 21 / Spring Boot e-commerce
backend that runs this engine as a microservice. It sends views, add-to-cart events and purchases
to `POST /api/v1/users/{user_id}/interactions` (weights 1 / 3 / 5), shows personalised products
from `GET /api/v1/users/{user_id}/recommendations` and "customers also liked" lists from
`GET /api/v1/items/{item_id}/similar`. Calls go through timeouts, a retry and a Resilience4j
circuit breaker; when the engine is unavailable, ShopSense falls back to popular products. Its
Docker Compose setup builds this repository directly, so the whole system starts with one command.

## Limitations and next steps

- Live feedback is kept in memory per process; a production deployment would write events to a
  store (e.g. Redis/Kafka) and retrain on a schedule.
- Item-kNN and SVD are trained in batch; very large catalogues would use approximate nearest
  neighbour search (e.g. FAISS) for candidate generation.
- Model artifacts are pickles (`joblib`): load only artifacts you created.
- Possible extensions: implicit-feedback ALS / BPR, a learned re-ranker (LightGBM LambdaMART)
  on top of the component scores, A/B testing hooks.

## Authorship and AI disclosure

This repository was **developed by Claude (Anthropic's AI model)** in an AI-assisted
development session requested by **Cansu Korkmaz** (Fatih Sultan Mehmet Vakıf University,
Artificial Intelligence and Data Engineering). Cansu defined the project's goals and scope and
maintains the repository; the code, tests and documentation were written by Claude.

## License

[MIT](LICENSE)
