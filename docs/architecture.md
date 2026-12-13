# Architecture

## Layers

```mermaid
flowchart TB
    API["api/ - FastAPI app, schemas, auth, demo UI"] --> ENGINE["engine.py - RecommendationEngine"]
    CLI["cli.py - hybridrec command"] --> PIPE["pipeline.py - benchmark / tuning"]
    CLI --> ENGINE
    PIPE --> EVAL["evaluation/ - split, metrics, evaluator, tuner"]
    ENGINE --> MODELS["models/ - popularity, content, item_knn, svd, hybrid"]
    EVAL --> MODELS
    ENGINE --> RANK["ranking/ - normalise, top-K, MMR"]
    MODELS --> RANK
    MODELS --> DATA["data/ - Dataset, I/O, generators"]
```

Dependencies only point downwards: the API knows the engine, the engine knows models and
ranking, models know the data layer. Nothing in `models/` imports FastAPI, so the core can be
reused in batch jobs, notebooks or another web framework.

## Request flow: `GET /api/v1/users/{id}/recommendations`

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant E as Engine
    participant H as Hybrid model
    C->>A: GET ...?k=10&diversity=0.3
    A->>A: validate params, API key
    A->>E: recommend_for_user(id, k, ...)
    E->>E: build interaction vector<br/>(training history + live feedback)
    E->>H: score_components(vector)
    H-->>E: normalised scores per component
    E->>H: effective_weights + combine
    E->>E: mask seen / filtered items, top-K candidates
    E->>E: MMR re-rank (if diversity > 0)
    E->>E: contributions + explanation per item
    E-->>A: RecommendationResult
    A-->>C: JSON (+ X-Process-Time-Ms header)
```

## Model interface

```python
class Recommender:
    signal: SignalType                     # collaborative | content | popularity
    def fit(self, dataset) -> Self
    def score(self, user_vectors) -> np.ndarray      # (n_users, n_items)
    def similar_items(self, item_idx) -> np.ndarray | None
```

Adding a new algorithm (e.g. ALS or a neural model) means implementing this interface and
registering the class in `models/factory.py::COMPONENT_CLASSES`; it then automatically takes
part in the hybrid, the benchmark, the tuner, the configuration file and the API.

## Offline evaluation protocol

1. Aggregate repeated events to one row per (user, item).
2. **Temporal hold-out**: for each user with at least 5 items, the latest 20 % go to the test
   set. Users below the threshold stay in training (they still help collaborative models).
3. Items a user saw in training are never recommended to them during evaluation.
4. **Tuning** uses a second hold-out *inside* the training data (validation set). The grid
   search caches normalised component scores once, so ~850 configurations
   (weights on a 0.1 simplex grid × 3 shrinkage values) run in seconds.
5. **Cold-start scenario**: 20 % of test users keep only their 3 most recent training
   interactions; all models are retrained on this reduced data, then evaluated on those users.

Metrics: Precision, Recall, NDCG, MAP and Hit-Rate at K; catalogue coverage; intra-list
diversity (1 − mean pairwise content similarity); mean popularity of recommended items
(popularity bias).

## Complexity (n users, m items, z interactions)

| Step | Cost |
|---|---|
| Item-kNN fit | sparse `XᵀX` in blocks of 1024 items, memory `O(block · m)` |
| Item-kNN score | `O(nnz(r_u) · k)` per user |
| PureSVD fit | randomised truncated SVD, `O(z · f)` per iteration |
| PureSVD score | `O(nnz(r_u) · f + m · f)` per user |
| Content score | sparse profile × feature matrix |
| Top-K | `argpartition`, `O(m + K log K)` |
| MMR | `O(K · P)` for a candidate pool of `P = max(5K, 50)` |

## Persistence

`RecommendationEngine.save()` writes one compressed `joblib` artifact containing the fitted
model, the catalogue, the training user-item matrix, the configuration and metadata (training
time, package version, dataset summary). A `format_version` field guards against loading
incompatible artifacts.
