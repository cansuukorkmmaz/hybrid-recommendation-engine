"""Request and response models of the REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ExplanationOut(BaseModel):
    dominant_signal: str = Field(examples=["collaborative"])
    message: str = Field(examples=["People who liked 'The Silent Harbor' also liked this"])
    because_of_item_id: str | None = None
    because_of_title: str | None = None


class RecommendationOut(BaseModel):
    item_id: str
    title: str
    categories: list[str]
    score: float = Field(description="Hybrid relevance score in [0, 1]")
    contributions: dict[str, float] = Field(
        default_factory=dict, description="Share of the score contributed by each component"
    )
    explanation: ExplanationOut | None = None


class RecommendationResponse(BaseModel):
    user_id: str | None
    strategy: Literal["personalized", "cold_start"]
    history_size: int
    k: int
    items: list[RecommendationOut]


class SessionItem(BaseModel):
    item_id: str
    weight: float = Field(default=1.0, gt=0)


class SessionRecommendationRequest(BaseModel):
    """Recommendations for an anonymous visitor from the items in their session."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "items": [{"item_id": "i00001", "weight": 5}, {"item_id": "i00042"}],
                "k": 10,
                "diversity": 0.2,
            }
        }
    )

    items: list[SessionItem] = Field(default_factory=list, max_length=1000)
    k: int | None = Field(default=None, ge=1)
    diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    exclude_seen: bool = True
    categories: list[str] = Field(default_factory=list)
    exclude_item_ids: list[str] = Field(default_factory=list)


class InteractionIn(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"example": {"item_id": "i00042", "weight": 4.0, "event_type": "rating"}}
    )

    item_id: str
    weight: float = Field(default=1.0, gt=0, le=1000)
    event_type: str | None = Field(
        default=None, max_length=50, description="Free-form label, e.g. view/click/purchase"
    )


class InteractionOut(BaseModel):
    user_id: str
    item_id: str
    history_size: int


class ItemOut(BaseModel):
    item_id: str
    title: str
    categories: list[str]
    tags: list[str]
    description: str


class HistoryItemOut(ItemOut):
    weight: float


class ItemPage(BaseModel):
    total: int
    offset: int
    limit: int
    items: list[ItemOut]


class SimilarItemsResponse(BaseModel):
    item_id: str
    method: Literal["hybrid", "content", "collaborative"]
    items: list[RecommendationOut]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    version: str


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    n_items: int
    n_users: int
    components: list[str]
    weights: dict[str, float]
    adaptive: bool
    confidence_shrinkage: float
    live_feedback: dict[str, int]


class ErrorResponse(BaseModel):
    detail: str


class SampleUsers(BaseModel):
    users: list[str]
