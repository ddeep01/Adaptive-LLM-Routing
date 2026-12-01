"""Reproducible CLI runner executing Experiments 0-11, freezing improved artifacts, and generating all outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_router.config import DataConfig, ProjectPaths, RoutingConfig
from adaptive_router.experiments import run_all_experiments
from adaptive_router.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete Adaptive LLM Routing improvement pipeline (Experiments 0-11)."
    )
    parser.add_argument(
        "--allowed-accuracy-loss",
        type=float,
        default=0.01,
        help="Validation accuracy-loss tolerance relative to Always-Large (default: 0.01 = 1pp).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(name="improved_pipeline")

    summary = run_all_experiments(
        paths=ProjectPaths(),
        data_config=DataConfig(val_size=0.20, random_seed=args.seed),
        routing_config=RoutingConfig(random_seed=args.seed),
        allowed_accuracy_loss=args.allowed_accuracy_loss,
    )

    print("\n=== Original vs Improved Router ===")
    print(summary["orig_vs_imp"].to_string(index=False))

    print("\n=== Final Policy Comparison (300-Row Benchmark) ===")
    cols = [
        "policy_name",
        "accuracy",
        "small_model_usage_pct",
        "mean_latency_seconds",
        "latency_reduction_pct_vs_large",
        "flops_reduction_pct_vs_large",
        "accuracy_delta_vs_large",
    ]
    print(summary["policy_df"][cols].to_string(index=False))

    print("\n=== Outcome Breakdown ===")
    print(summary["outcome_df"].to_string(index=False))
    print(f"\nGenerated {len(summary['plot_paths'])} plots in results_improved/plots/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
