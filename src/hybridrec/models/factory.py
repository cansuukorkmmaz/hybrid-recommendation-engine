"""Build models from a declarative (TOML) configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hybridrec.models.base import Recommender
from hybridrec.models.content import ContentRecommender
from hybridrec.models.hybrid import HybridRecommender
from hybridrec.models.item_knn import ItemKNNRecommender
from hybridrec.models.popularity import PopularityRecommender
from hybridrec.models.svd import SVDRecommender

COMPONENT_CLASSES: dict[str, type[Recommender]] = {
    "popularity": PopularityRecommender,
    "content": ContentRecommender,
    "item_knn": ItemKNNRecommender,
    "svd": SVDRecommender,
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "svd": 0.5,
    "item_knn": 0.2,
    "content": 0.2,
    "popularity": 0.1,
}


@dataclass
class ModelConfig:
    """Hyper-parameters of the hybrid model and of each component."""

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    adaptive: bool = True
    confidence_shrinkage: float = 5.0
    components: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        hybrid = data.get("hybrid", {})
        components = {k: dict(v) for k, v in data.get("components", {}).items()}
        unknown = set(components) - set(COMPONENT_CLASSES)
        if unknown:
            raise ValueError(f"Unknown components in config: {sorted(unknown)}")
        weights = {k: float(v) for k, v in hybrid.get("weights", DEFAULT_WEIGHTS).items()}
        unknown = set(weights) - set(COMPONENT_CLASSES)
        if unknown:
            raise ValueError(f"Unknown components in weights: {sorted(unknown)}")
        return cls(
            weights=weights,
            adaptive=bool(hybrid.get("adaptive", True)),
            confidence_shrinkage=float(hybrid.get("confidence_shrinkage", 5.0)),
            components=components,
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> ModelConfig:
        with Path(path).open("rb") as fh:
            return cls.from_dict(tomllib.load(fh))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hybrid": {
                "weights": dict(self.weights),
                "adaptive": self.adaptive,
                "confidence_shrinkage": self.confidence_shrinkage,
            },
            "components": {k: dict(v) for k, v in self.components.items()},
        }


def build_component(name: str, config: ModelConfig | None = None) -> Recommender:
    if name not in COMPONENT_CLASSES:
        raise ValueError(f"Unknown component '{name}'. Choose from {sorted(COMPONENT_CLASSES)}")
    params = config.components.get(name, {}) if config else {}
    return COMPONENT_CLASSES[name](**params)


def build_hybrid(config: ModelConfig | None = None) -> HybridRecommender:
    """Instantiate an (unfitted) hybrid model; only weighted components are built."""
    config = config or ModelConfig()
    names = [name for name, w in config.weights.items() if w > 0]
    # The content model is always included: it powers explanations and MMR diversity.
    if "content" not in names:
        names.append("content")
    components = {name: build_component(name, config) for name in names}
    return HybridRecommender(
        components,
        {name: config.weights.get(name, 0.0) for name in names},
        adaptive=config.adaptive,
        confidence_shrinkage=config.confidence_shrinkage,
    )
