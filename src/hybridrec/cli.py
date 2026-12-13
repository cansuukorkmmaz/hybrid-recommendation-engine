"""Command-line interface: ``hybridrec <command> [options]``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from hybridrec import __version__

if TYPE_CHECKING:
    from hybridrec.models.factory import ModelConfig

logger = logging.getLogger("hybridrec")

DEFAULT_DATA = Path("data/synthetic")
DEFAULT_MODEL = Path("artifacts/model.joblib")
DEFAULT_CONFIG = Path("configs/default.toml")


def _load_config(path: Path | None) -> ModelConfig:
    from hybridrec.models.factory import ModelConfig

    if path is None:
        return ModelConfig.from_toml(DEFAULT_CONFIG) if DEFAULT_CONFIG.is_file() else ModelConfig()
    return ModelConfig.from_toml(path)


# ----------------------------------------------------------------- commands
def cmd_generate_data(args: argparse.Namespace) -> int:
    from hybridrec.data.io import save_dataset
    from hybridrec.data.synthetic import SyntheticConfig, generate_synthetic

    items, interactions = generate_synthetic(
        SyntheticConfig(n_users=args.users, n_items=args.items, seed=args.seed)
    )
    out = save_dataset(items, interactions, args.out)
    print(f"Wrote {len(items)} items and {len(interactions)} interactions to {out}")
    return 0


def cmd_download_movielens(args: argparse.Namespace) -> int:
    from hybridrec.data.movielens import convert_movielens, download_movielens

    raw = download_movielens(args.raw)
    out = convert_movielens(raw, args.out, min_rating=args.min_rating)
    print(f"MovieLens dataset ready in {out}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from hybridrec.data.io import load_dataset
    from hybridrec.pipeline import run_benchmark

    dataset = load_dataset(args.data)
    print(f"Dataset: {dataset.summary()}")
    report = run_benchmark(
        dataset,
        _load_config(args.config),
        k=args.k,
        test_fraction=args.test_fraction,
        strategy=args.strategy,
        tune=not args.no_tune,
        cold_start_fraction=args.cold_start_fraction,
        cold_start_history=args.cold_start_history,
        seed=args.seed,
    )
    json_path, md_path = report.save(args.out)
    print(report.to_markdown())
    print(f"\nReport saved to {md_path} and {json_path}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from hybridrec.data.io import load_dataset
    from hybridrec.engine import RecommendationEngine

    dataset = load_dataset(args.data)
    config = _load_config(args.config)
    engine = RecommendationEngine.train(
        dataset, config, metadata={"data_source": Path(args.data).name}
    )
    path = engine.save(args.out)
    print(f"Trained on {dataset.summary()}")
    print(f"Model saved to {path}")
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    from hybridrec.engine import RecommendationEngine

    engine = RecommendationEngine.load(args.model)
    result = engine.recommend_for_user(args.user, k=args.k, diversity=args.diversity)
    print(f"User {result.user_id} | strategy={result.strategy} | history={result.history_size}")
    for rank, rec in enumerate(result.items, start=1):
        reason = rec.explanation.message if rec.explanation else ""
        print(
            f"{rank:>2}. {rec.title:<32} score={rec.score:.3f}  "
            f"[{', '.join(rec.categories)}]  - {reason}"
        )
    if args.json:
        print(json.dumps([r.to_dict() for r in result.items], indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    os.environ["HYBRIDREC_MODEL_PATH"] = str(args.model)
    uvicorn.run(
        "hybridrec.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level.lower(),
    )
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybridrec",
        description="Hybrid recommendation engine: data, benchmark, train and serve.",
    )
    parser.add_argument("--version", action="version", version=f"hybridrec {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, parents=[common], help=help_text, description=help_text)

    p = sub.add_parser(
        "generate-data", parents=[common], help="Generate the synthetic demo dataset"
    )
    p.add_argument("--out", type=Path, default=DEFAULT_DATA)
    p.add_argument("--users", type=int, default=800)
    p.add_argument("--items", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_generate_data)

    p = sub.add_parser(
        "download-movielens", parents=[common], help="Download and convert MovieLens (small)"
    )
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/movielens"))
    p.add_argument("--min-rating", type=float, default=3.5)
    p.set_defaults(func=cmd_download_movielens)

    p = sub.add_parser(
        "benchmark", parents=[common], help="Evaluate all models and tune the hybrid"
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--strategy", choices=["temporal", "random"], default="temporal")
    p.add_argument("--cold-start-fraction", type=float, default=0.2)
    p.add_argument("--cold-start-history", type=int, default=3)
    p.add_argument("--no-tune", action="store_true", help="Skip hybrid weight tuning")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser(
        "train", parents=[common], help="Train the hybrid model on all data and save it"
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    p.set_defaults(func=cmd_train)

    p = command("recommend", "Print recommendations for a user")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--user", required=True)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--diversity", type=float, default=0.0)
    p.add_argument("--json", action="store_true", help="Also print the raw JSON")
    p.set_defaults(func=cmd_recommend)

    p = command("serve", "Start the REST API")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    )
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
