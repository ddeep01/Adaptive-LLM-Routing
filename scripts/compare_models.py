"""Compare LogisticRegression, RandomForestClassifier, and GradientBoostingClassifier on train CV and val."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_router.config import DataConfig, FeatureConfig, ProjectPaths, RoutingConfig
from adaptive_router.data import generate_routing_labels, load_splits
from adaptive_router.features import build_feature_pipeline
from adaptive_router.metrics import compute_routing_metrics


def main() -> int:
    paths = ProjectPaths()
    paths.ensure_output_dirs()
    data_config = DataConfig(val_size=0.20, random_seed=42)
    feature_config = FeatureConfig()
    routing_config = RoutingConfig(random_seed=42)

    # Keep held-out test untouched during model comparison.
    splits = load_splits(paths=paths, data_config=data_config, include_test=False)
    X_train = splits.train[data_config.question_col].astype(str).tolist()
    y_train = generate_routing_labels(splits.train, small_correct_col=data_config.small_correct_col)
    X_val = splits.val[data_config.question_col].astype(str).tolist()
    y_val = generate_routing_labels(splits.val, small_correct_col=data_config.small_correct_col)

    candidates = [
        (
            "LogisticRegression (C=0.05, balanced)",
            LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42),
            0.60,
        ),
        (
            "RandomForestClassifier (n=150, balanced)",
            RandomForestClassifier(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            ),
            0.60,
        ),
        (
            "GradientBoostingClassifier (n=100, lr=0.05)",
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                max_features="sqrt",
                subsample=0.8,
                random_state=42,
            ),
            0.90,
        ),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows: list[dict[str, object]] = []

    for name, clf, default_th in candidates:
        print(f"Evaluating {name}...", flush=True)
        cv_pipe = Pipeline([("features", build_feature_pipeline(feature_config)), ("classifier", clf)])
        oof_probs = cross_val_predict(cv_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

        fitted_pipe = Pipeline([("features", build_feature_pipeline(feature_config)), ("classifier", clf)])
        fitted_pipe.fit(X_train, y_train)
        val_probs = fitted_pipe.predict_proba(X_val)[:, 1]

        val_route = compute_routing_metrics(
            df=splits.val,
            route_to_small=val_probs >= default_th,
            policy_name=name,
            small_suffix=routing_config.small_suffix,
            large_suffix=routing_config.large_suffix,
        )

        rows.append(
            {
                "model": name,
                "cv_roc_auc": float(roc_auc_score(y_train, oof_probs)),
                "cv_pr_auc": float(average_precision_score(y_train, oof_probs)),
                "cv_brier": float(brier_score_loss(y_train, oof_probs)),
                "val_roc_auc": float(roc_auc_score(y_val, val_probs)),
                "val_pr_auc": float(average_precision_score(y_val, val_probs)),
                "val_brier": float(brier_score_loss(y_val, val_probs)),
                "val_log_loss": float(log_loss(y_val, val_probs, labels=[0, 1])),
                "val_prob_min": float(val_probs.min()),
                "val_prob_median": float(np.median(val_probs)),
                "val_prob_max": float(val_probs.max()),
                "eval_threshold": default_th,
                "val_routing_acc": val_route.accuracy,
                "val_small_pct": val_route.small_model_usage_pct,
                "val_flops_saved_pct": val_route.flops_reduction_pct_vs_large,
            }
        )

    df = pd.DataFrame(rows)
    out_csv = paths.results_dir / "step5_model_comparison.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== Step 5 Classifier Comparison (Train 5-Fold CV & Validation) ===")
    cols = [
        "model",
        "cv_roc_auc",
        "cv_brier",
        "val_roc_auc",
        "val_pr_auc",
        "val_brier",
        "val_log_loss",
        "val_routing_acc",
        "val_small_pct",
        "val_flops_saved_pct",
    ]
    print(df[cols].to_string(index=False))
    print(f"\nSaved comparison CSV to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
