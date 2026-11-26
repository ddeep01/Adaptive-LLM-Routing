"""CLI runner for Step 4: Baseline Routing evaluation (Always-Small, Always-Large, Random)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_router.baselines import evaluate_baselines
from adaptive_router.config import DataConfig, ProjectPaths, RoutingConfig
from adaptive_router.data import load_comparison_dataset, load_splits
from adaptive_router.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 4: Evaluate Always-Small, Always-Large, and Random baseline routers."
    )
    parser.add_argument(
        "--split",
        choices=("val", "train", "full_train"),
        default="val",
        help=(
            "Dataset split to evaluate baselines on (default: val). "
            "Held-out test evaluation is reserved for Step 6."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for Random Routing baseline (default: 42).",
    )
    parser.add_argument(
        "--small-prob",
        type=float,
        default=0.5,
        help="Probability of selecting Qwen3-4B in Random Routing (default: 0.5).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.20,
        help="Validation split fraction from training dataset (default: 0.20).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(name="step4_baselines")

    paths = ProjectPaths()
    paths.ensure_output_dirs()
    data_config = DataConfig(val_size=args.val_size, random_seed=args.seed)
    routing_config = RoutingConfig(
        random_seed=args.seed,
        random_small_probability=args.small_prob,
    )

    if args.split == "full_train":
        eval_df = load_comparison_dataset(paths.train_results_csv)
    else:
        splits = load_splits(paths=paths, data_config=data_config, include_test=False)
        eval_df = splits.val if args.split == "val" else splits.train

    logger.info("Running Step 4 baselines on split='%s' (%d rows)", args.split, len(eval_df))
    summary_df, metrics_list = evaluate_baselines(df=eval_df, routing_config=routing_config)

    csv_out = paths.results_dir / f"step4_baselines_{args.split}.csv"
    json_out = paths.results_dir / f"step4_baselines_{args.split}.json"
    summary_df.to_csv(csv_out, index=False)
    json_out.write_text(
        json.dumps([m.to_dict() for m in metrics_list], indent=2),
        encoding="utf-8",
    )

    display_cols = [
        "policy_name",
        "total_questions",
        "accuracy",
        "small_model_usage_pct",
        "large_model_usage_pct",
        "mean_latency_seconds",
        "mean_estimated_decode_flops",
        "mean_generated_tokens",
        "latency_reduction_pct_vs_large",
        "flops_reduction_pct_vs_large",
    ]
    print("\n=== Step 4 Baseline Routing Summary ===")
    print(summary_df[display_cols].to_string(index=False))
    logger.info("Saved baseline summary CSV to %s", csv_out)
    logger.info("Saved baseline summary JSON to %s", json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
