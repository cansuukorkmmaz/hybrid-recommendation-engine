"""FastAPI application exposing the recommendation engine over HTTP."""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from importlib import resources
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from hybridrec import __version__
from hybridrec.api.schemas import (
    ErrorResponse,
    HealthResponse,
    HistoryItemOut,
    InteractionIn,
    InteractionOut,
    ItemOut,
    ItemPage,
    ModelInfo,
    RecommendationOut,
    RecommendationResponse,
    SampleUsers,
    SessionRecommendationRequest,
    SimilarItemsResponse,
)
from hybridrec.config import Settings, get_settings
from hybridrec.engine import RecommendationEngine, RecommendationResult, UnknownItemError

logger = logging.getLogger(__name__)

ID_PATTERN = r"^[A-Za-z0-9_.:\-]{1,128}$"
UserId = Annotated[str, Path(pattern=ID_PATTERN, examples=["u00001"])]
ItemId = Annotated[str, Path(pattern=ID_PATTERN, examples=["i00001"])]
_ERRORS: dict[int | str, dict[str, object]] = {
    404: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def get_engine(request: Request) -> RecommendationEngine:
    """Dependency returning the loaded engine, or ``503`` if none is loaded."""
    engine = request.app.state.engine
    if engine is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Model not loaded. Train one with 'hybridrec train'.",
        )
    return engine


def check_api_key(request: Request) -> None:
    """Dependency enforcing ``X-API-Key`` when ``HYBRIDREC_API_KEY`` is set."""
    expected = request.app.state.settings.api_key
    if expected is None:
        return
    supplied = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(supplied.encode(), expected.get_secret_value().encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")


EngineDep = Annotated[RecommendationEngine, Depends(get_engine)]


def _to_response(result: RecommendationResult, k: int) -> RecommendationResponse:
    return RecommendationResponse(
        user_id=result.user_id,
        strategy=result.strategy,
        history_size=result.history_size,
        k=k,
        items=[RecommendationOut.model_validate(r.to_dict()) for r in result.items],
    )


def create_app(
    engine: RecommendationEngine | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Application factory.

    Args:
        engine: an already-loaded engine (used by tests and embedding code).
            When omitted, the engine is loaded from ``settings.model_path`` at
            startup; if the file is missing the API starts in *degraded* mode
            and recommendation endpoints return ``503``.
        settings: runtime settings; defaults to environment variables.
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if app.state.engine is None:
            path = settings.model_path
            if path.is_file():
                app.state.engine = RecommendationEngine.load(path)
                logger.info("Loaded model from %s", path)
            else:
                logger.warning(
                    "Model file %s not found - starting in degraded mode. "
                    "Run 'hybridrec train' first.",
                    path,
                )
        yield

    app = FastAPI(
        title="Hybrid Recommendation Engine",
        version=__version__,
        description=(
            "Personalised recommendations that blend collaborative filtering "
            "(item-kNN + PureSVD), content-based filtering (TF-IDF) and a popularity prior, "
            "with explanations, diversity re-ranking and real-time feedback."
        ),
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.settings = settings

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def timing(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
        return response

    @app.exception_handler(UnknownItemError)
    async def unknown_item(_: Request, exc: UnknownItemError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"Unknown item: {exc.args[0]}"})

    @app.exception_handler(ValueError)
    async def invalid_value(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    def resolve_k(k: int | None) -> int:
        k = settings.default_k if k is None else k
        if k > settings.max_k:
            raise HTTPException(422, f"k must be <= {settings.max_k}")
        return k

    # ------------------------------------------------------------------ routes
    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        loaded = request.app.state.engine is not None
        return HealthResponse(
            status="ok" if loaded else "degraded", model_loaded=loaded, version=__version__
        )

    api = APIRouter(prefix="/api/v1", dependencies=[Depends(check_api_key)], responses=_ERRORS)

    @api.get("/model", response_model=ModelInfo, tags=["system"])
    def model_info(engine: EngineDep) -> dict[str, object]:
        return engine.info()

    @api.get(
        "/users",
        response_model=SampleUsers,
        tags=["users"],
        summary="List a sample of known user IDs",
    )
    def list_users(
        engine: EngineDep, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> SampleUsers:
        return SampleUsers(users=[str(u) for u in engine.user_ids[:limit]])

    @api.get(
        "/users/{user_id}/recommendations",
        response_model=RecommendationResponse,
        tags=["recommendations"],
        summary="Personalised recommendations for a user",
    )
    def recommend_user(
        engine: EngineDep,
        user_id: UserId,
        k: Annotated[int | None, Query(ge=1)] = None,
        diversity: Annotated[
            float, Query(ge=0.0, le=1.0, description="0 = pure relevance, 1 = max novelty")
        ] = 0.0,
        exclude_seen: bool = True,
        categories: Annotated[list[str] | None, Query(description="Keep only these")] = None,
        exclude: Annotated[list[str] | None, Query(description="Item IDs to hide")] = None,
    ) -> RecommendationResponse:
        k = resolve_k(k)
        result = engine.recommend_for_user(
            user_id,
            k,
            exclude_seen=exclude_seen,
            diversity=diversity,
            categories=categories,
            exclude_item_ids=exclude,
        )
        return _to_response(result, k)

    @api.post(
        "/recommendations",
        response_model=RecommendationResponse,
        tags=["recommendations"],
        summary="Recommendations for an anonymous session",
    )
    def recommend_session(
        engine: EngineDep, body: SessionRecommendationRequest
    ) -> RecommendationResponse:
        k = resolve_k(body.k)
        result = engine.recommend_for_session(
            {i.item_id: i.weight for i in body.items},
            k,
            exclude_seen=body.exclude_seen,
            diversity=body.diversity,
            categories=body.categories,
            exclude_item_ids=body.exclude_item_ids,
        )
        return _to_response(result, k)

    @api.get("/users/{user_id}/history", response_model=list[HistoryItemOut], tags=["users"])
    def user_history(
        engine: EngineDep, user_id: UserId, limit: Annotated[int, Query(ge=1, le=500)] = 20
    ) -> list[dict[str, object]]:
        if not engine.is_known_user(user_id):
            raise HTTPException(404, f"Unknown user: {user_id}")
        return engine.user_history(user_id, limit)

    @api.post(
        "/users/{user_id}/interactions",
        response_model=InteractionOut,
        status_code=status.HTTP_201_CREATED,
        tags=["users"],
        summary="Record feedback; it is used immediately for this user",
    )
    def add_interaction(engine: EngineDep, user_id: UserId, body: InteractionIn) -> InteractionOut:
        size = engine.add_interaction(user_id, body.item_id, body.weight)
        return InteractionOut(user_id=user_id, item_id=body.item_id, history_size=size)

    @api.get("/items", response_model=ItemPage, tags=["items"], summary="Browse the catalogue")
    def list_items(
        engine: EngineDep,
        q: Annotated[str | None, Query(max_length=100, description="Title search")] = None,
        category: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> ItemPage:
        items = engine.items
        if q:
            items = items[items["title"].str.contains(q, case=False, regex=False)]
        if category:
            wanted = category.lower()
            items = items[
                items["categories"].str.lower().str.split("|").apply(lambda cats: wanted in cats)
            ]
        page = items.iloc[offset : offset + limit]
        return ItemPage(
            total=len(items),
            offset=offset,
            limit=limit,
            items=[ItemOut.model_validate(engine.item_record(i)) for i in page["item_id"]],
        )

    @api.get("/items/{item_id}", response_model=ItemOut, tags=["items"])
    def get_item(engine: EngineDep, item_id: ItemId) -> dict[str, object]:
        return engine.item_record(item_id)

    @api.get(
        "/items/{item_id}/similar",
        response_model=SimilarItemsResponse,
        tags=["items"],
        summary="Items similar to a given item ('more like this')",
    )
    def similar_items(
        engine: EngineDep,
        item_id: ItemId,
        k: Annotated[int | None, Query(ge=1)] = None,
        method: Literal["hybrid", "content", "collaborative"] = "hybrid",
    ) -> SimilarItemsResponse:
        k = resolve_k(k)
        recs = engine.similar_items(item_id, k, method)
        return SimilarItemsResponse(
            item_id=item_id,
            method=method,
            items=[RecommendationOut.model_validate(r.to_dict()) for r in recs],
        )

    app.include_router(api)

    if settings.enable_demo_ui:

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def demo_ui() -> str:
            return (
                resources.files("hybridrec.api")
                .joinpath("static/index.html")
                .read_text(encoding="utf-8")
            )

    return app
