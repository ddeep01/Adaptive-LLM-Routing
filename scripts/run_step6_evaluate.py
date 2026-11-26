"""CLI runner for Step 6: Final held-out test evaluation and Pareto analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_router.config import DataConfig, ProjectPaths, RoutingConfig
from adaptive_router.evaluate import evaluate_held_out_test
from adaptive_router.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Step 6: Evaluate baselines and trained IntelligentRouter on the held-out GSM8K test set."
        )
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional routing confidence threshold override (defaults to router_metadata.json).",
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
        help="Validation split fraction used during training (default: 0.20).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the Pareto tradeoff PNG plot.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(name="step6_evaluate")

    result = evaluate_held_out_test(
        paths=ProjectPaths(),
        data_config=DataConfig(val_size=args.val_size, random_seed=args.seed),
        routing_config=RoutingConfig(
            random_seed=args.seed,
            random_small_probability=args.small_prob,
        ),
        threshold=args.threshold,
        generate_plot=not args.no_plot,
    )

    clf = result.test_classifier_metrics
    print("\n=== Step 6 Held-Out Test Classifier Metrics ===")
    print(
        f"Test Size: {result.test_size} | Positive Rate (Qwen3-4B correct): {clf['positive_rate']:.4f}"
    )
    print(
        f"ROC-AUC: {clf['roc_auc']:.4f} | PR-AUC: {clf['pr_auc']:.4f} | "
        f"Brier: {clf['brier_score']:.4f} | LogLoss: {clf['log_loss']:.4f}"
    )
    print(
        f"Predicted P(small_correct) min={clf['prob_min']:.4f}, "
        f"median={clf['prob_median']:.4f}, max={clf['prob_max']:.4f}"
    )

    comparison_df = pd.DataFrame(result.policy_metrics)
    display_cols = [
        "policy_name",
        "accuracy",
        "small_model_usage_pct",
        "large_model_usage_pct",
        "mean_latency_seconds",
        "mean_estimated_decode_flops",
        "mean_generated_tokens",
        "latency_reduction_pct_vs_large",
        "flops_reduction_pct_vs_large",
        "accuracy_delta_vs_large",
    ]
    print(f"\n=== Step 6 Held-Out Test Policy Comparison (threshold={result.threshold:.2f}) ===")
    print(comparison_df[display_cols].to_string(index=False))

    outcome_df = pd.DataFrame(result.outcome_breakdown)
    print("\n=== Step 6 Routing Breakdown by Outcome Category ===")
    print(outcome_df.to_string(index=False))

    print("\n=== Saved Step 6 Outputs ===")
    print(f"Comparison CSV   : {result.comparison_csv_path}")
    print(f"Evaluation JSON  : {result.evaluation_json_path}")
    print(f"Outcome CSV      : {result.outcome_breakdown_csv_path}")
    print(f"Predictions CSV  : {result.predictions_csv_path}")
    print(f"Threshold Sweep  : {result.threshold_sweep_csv_path}")
    if result.pareto_plot_path is not None:
        print(f"Pareto Plot PNG  : {result.pareto_plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
