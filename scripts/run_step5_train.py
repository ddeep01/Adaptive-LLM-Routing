"""CLI runner for Step 5: Train and save the intelligent router."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_router.config import (
    DataConfig,
    FeatureConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.logging_utils import setup_logging
from adaptive_router.train_router import train_intelligent_router


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 5: Train lightweight TF-IDF + structural Logistic Regression router."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Default confidence threshold for routing to Qwen3-4B (default: 0.60).",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=0.05,
        help="Inverse regularization strength C for LogisticRegression (default: 0.05).",
    )
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="balanced",
        help="Class weighting for LogisticRegression (default: balanced).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.20,
        help="Validation split fraction from training dataset (default: 0.20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified splits and classifier training (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(name="step5_train")

    paths = ProjectPaths()
    data_config = DataConfig(val_size=args.val_size, random_seed=args.seed)
    routing_config = RoutingConfig(random_seed=args.seed)
    feature_config = FeatureConfig()
    training_config = RouterTrainingConfig(
        classifier_c=args.c,
        class_weight=None if args.class_weight == "none" else "balanced",
        random_seed=args.seed,
        default_threshold=args.threshold,
    )

    result = train_intelligent_router(
        paths=paths,
        data_config=data_config,
        routing_config=routing_config,
        feature_config=feature_config,
        training_config=training_config,
        threshold=args.threshold,
    )

    summary = {
        "model_path": str(result.model_path),
        "metadata_path": str(result.metadata_path),
        "threshold_sweep_path": str(result.threshold_sweep_path),
        "selected_threshold": result.selected_threshold,
        "train_size": result.train_size,
        "val_size": result.val_size,
        "train_cv_roc_auc": round(result.train_cv_roc_auc, 4),
        "train_cv_brier": round(result.train_cv_brier, 4),
        "val_roc_auc": round(result.val_roc_auc, 4),
        "val_pr_auc": round(result.val_pr_auc, 4),
        "val_brier": round(result.val_brier, 4),
        "val_routing_metrics": result.val_routing_metrics,
    }
    print("\n=== Step 5 Intelligent Router Training Summary ===")
    print(json.dumps(summary, indent=2))
    logger.info("Step 5 training complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
