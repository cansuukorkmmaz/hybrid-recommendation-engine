"""Deterministic synthetic dataset generator.

The generator simulates a small content platform (a fictional film catalogue)
with structure that real recommendation data has:

* **observable taste** - users prefer certain categories, which content-based
  filtering can pick up from item metadata;
* **hidden taste** - latent factors that are *not* in the metadata and can only
  be learned from co-interaction patterns (collaborative filtering);
* **popularity bias** - a long-tailed item popularity distribution;
* **activity skew** - a few heavy users and many light users (cold start).

Because both signals exist, a hybrid model is expected to beat each component,
which makes the dataset useful for demos, tests and CI without any download.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CATEGORIES: dict[str, list[str]] = {
    "Action": ["explosive", "chase", "heist", "martial-arts", "mercenary", "rescue"],
    "Comedy": ["witty", "slapstick", "satire", "feel-good", "awkward", "road-trip"],
    "Drama": ["family", "grief", "courtroom", "coming-of-age", "redemption", "betrayal"],
    "Sci-Fi": ["space", "time-travel", "android", "dystopia", "first-contact", "cyberpunk"],
    "Horror": ["haunted", "slasher", "possession", "isolation", "creature", "cursed"],
    "Romance": ["love-triangle", "second-chance", "wedding", "long-distance", "summer", "letters"],
    "Thriller": ["conspiracy", "spy", "kidnapping", "psychological", "detective", "twist"],
    "Animation": ["talking-animals", "musical", "fairy-tale", "adventure", "friendship", "magic"],
    "Documentary": ["nature", "history", "science", "biography", "investigative", "music"],
    "Fantasy": ["dragons", "quest", "wizard", "kingdom", "prophecy", "mythology"],
    "Crime": ["mafia", "undercover", "prison", "smuggling", "noir", "revenge"],
    "Adventure": ["jungle", "treasure", "expedition", "pirates", "survival", "island"],
}

_ADJECTIVES = [
    "Silent",
    "Crimson",
    "Hidden",
    "Last",
    "Broken",
    "Golden",
    "Midnight",
    "Frozen",
    "Lost",
    "Electric",
    "Distant",
    "Wild",
    "Hollow",
    "Burning",
    "Secret",
    "Iron",
    "Velvet",
    "Shattered",
    "Endless",
    "Northern",
    "Scarlet",
    "Quiet",
    "Restless",
    "Glass",
    "Paper",
    "Neon",
    "Ancient",
    "Fading",
    "Bright",
    "Bitter",
]
_NOUNS = [
    "Harbor",
    "Empire",
    "Garden",
    "Signal",
    "Horizon",
    "Witness",
    "Kingdom",
    "River",
    "Machine",
    "Promise",
    "Shadow",
    "Voyage",
    "Letter",
    "Tower",
    "Orbit",
    "Mirror",
    "Desert",
    "Frontier",
    "Echo",
    "Lantern",
    "Island",
    "Circuit",
    "Storm",
    "Archive",
    "Station",
    "Compass",
    "Melody",
    "Fortress",
    "Canyon",
    "Summer",
]


@dataclass(frozen=True)
class SyntheticConfig:
    n_users: int = 800
    n_items: int = 500
    latent_dim: int = 8
    min_interactions: int = 5
    max_interactions: int = 150
    mean_interactions: float = 30.0
    category_strength: float = 4.0
    latent_strength: float = 2.5
    popularity_strength: float = 0.8
    seed: int = 42


def _titles(n: int, rng: np.random.Generator) -> list[str]:
    combos = [f"The {a} {b}" for a in _ADJECTIVES for b in _NOUNS]
    rng.shuffle(combos)
    titles = combos[:n]
    sequel = 2
    while len(titles) < n:  # very large catalogues get numbered sequels
        titles.extend(f"{t} {sequel}" for t in combos[: n - len(titles)])
        sequel += 1
    return titles


def generate_synthetic(config: SyntheticConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(items, interactions)`` tables in the canonical layout."""
    cfg = config or SyntheticConfig()
    if cfg.n_users < 1 or cfg.n_items < 2:
        raise ValueError("n_users must be >= 1 and n_items must be >= 2")
    rng = np.random.default_rng(cfg.seed)
    cat_names = list(CATEGORIES)
    n_cat = len(cat_names)

    # ----------------------------------------------------------------- items
    cat_popularity = rng.dirichlet(np.full(n_cat, 2.0))
    item_cats = np.zeros((cfg.n_items, n_cat), dtype=np.float64)
    item_rows = []
    titles = _titles(cfg.n_items, rng)
    for i in range(cfg.n_items):
        primary = int(rng.choice(n_cat, p=cat_popularity))
        n_secondary = int(rng.choice([0, 1, 2], p=[0.45, 0.4, 0.15]))
        others = [c for c in range(n_cat) if c != primary]
        secondary = list(rng.choice(others, size=n_secondary, replace=False))
        cats = [primary, *[int(c) for c in secondary]]
        item_cats[i, cats] = [1.0] + [0.5] * len(secondary)

        tags: list[str] = []
        for c in cats:
            pool = CATEGORIES[cat_names[c]]
            tags.extend(rng.choice(pool, size=2 if c == primary else 1, replace=False))
        tags = list(dict.fromkeys(tags))
        genre = cat_names[primary].lower()
        article = "An" if genre[0] in "aeiou" else "A"
        description = (
            f"{article} {genre} story featuring "
            + ", ".join(t.replace("-", " ") for t in tags[:-1])
            + (f" and {tags[-1].replace('-', ' ')}" if len(tags) > 1 else tags[0])
            + "."
        )
        item_rows.append(
            {
                "item_id": f"i{i + 1:05d}",
                "title": titles[i],
                "categories": "|".join(cat_names[c] for c in cats),
                "tags": "|".join(tags),
                "description": description,
            }
        )
    items = pd.DataFrame(item_rows)
    item_cats /= item_cats.sum(axis=1, keepdims=True)
    item_latent = rng.normal(size=(cfg.n_items, cfg.latent_dim))
    log_pop = rng.normal(0.0, 1.0, size=cfg.n_items)

    # ----------------------------------------------------------------- users
    user_pref = rng.dirichlet(np.full(n_cat, 0.3), size=cfg.n_users)
    user_latent = rng.normal(size=(cfg.n_users, cfg.latent_dim))
    activity = rng.lognormal(np.log(cfg.mean_interactions), 0.8, size=cfg.n_users)
    # never let a user consume more than 60% of the catalogue, so that there is
    # always something left to recommend even for tiny demo catalogues
    upper = max(1, min(cfg.max_interactions, int(0.6 * cfg.n_items)))
    lower = min(cfg.min_interactions, upper)
    n_inter = np.clip(activity.round().astype(int), lower, upper)

    utility = (
        cfg.category_strength * (user_pref @ item_cats.T) * n_cat / 2.0
        + cfg.latent_strength * (user_latent @ item_latent.T) / np.sqrt(cfg.latent_dim)
        + cfg.popularity_strength * log_pop[None, :]
    )

    start = 1_640_995_200  # 2022-01-01T00:00:00Z
    span = 730 * 24 * 3600
    rows = []
    for u in range(cfg.n_users):
        # Gumbel-top-k == sampling without replacement from softmax(utility)
        noisy = utility[u] + rng.gumbel(size=cfg.n_items)
        chosen = np.argpartition(-noisy, n_inter[u] - 1)[: n_inter[u]]
        chosen_util = utility[u, chosen]
        z = (chosen_util - chosen_util.mean()) / (chosen_util.std() + 1e-9)
        ratings = np.clip(np.round(3.4 + 1.1 * z + rng.normal(0, 0.6, len(chosen))), 1, 5)
        times = np.sort(rng.integers(start, start + span, size=len(chosen)))
        order = rng.permutation(len(chosen))
        for idx, rating, ts in zip(chosen[order], ratings[order], times, strict=True):
            rows.append((f"u{u + 1:05d}", f"i{idx + 1:05d}", float(rating), int(ts)))
    interactions = pd.DataFrame(rows, columns=["user_id", "item_id", "weight", "timestamp"])
    return items, interactions
