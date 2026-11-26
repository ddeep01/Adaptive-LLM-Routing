"""Step 5: Train and persist the intelligent routing classifier without data leakage."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from adaptive_router.config import (
    ALLOWED_INFERENCE_FEATURE_COLUMNS,
    LARGE_MODEL_NAME,
    SMALL_MODEL_NAME,
    DataConfig,
    FeatureConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.data import generate_routing_labels, load_splits
from adaptive_router.features import build_feature_pipeline, validate_no_leakage_columns
from adaptive_router.metrics import compute_routing_metrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Summary of Step 5 router training, validation calibration, and saved artifacts."""

    model_path: Path
    metadata_path: Path
    threshold_sweep_path: Path
    selected_threshold: float
    train_size: int
    val_size: int
    train_cv_roc_auc: float
    train_cv_brier: float
    val_roc_auc: float
    val_pr_auc: float
    val_brier: float
    val_log_loss: float
    val_routing_metrics: dict[str, object]


def _build_router_pipeline(
    feature_config: FeatureConfig,
    training_config: RouterTrainingConfig,
) -> Pipeline:
    """Create an end-to-end scikit-learn Pipeline from question text to confidence."""
    features = build_feature_pipeline(feature_config=feature_config)
    classifier = LogisticRegression(
        C=training_config.classifier_c,
        class_weight=training_config.class_weight,
        max_iter=training_config.max_iter,
        random_state=training_config.random_seed,
    )
    return Pipeline(
        steps=[
            ("features", features),
            ("classifier", classifier),
        ]
    )


def evaluate_threshold_sweep(
    val_df: pd.DataFrame,
    val_small_probs: np.ndarray,
    thresholds: np.ndarray,
    routing_config: RoutingConfig = RoutingConfig(),
) -> pd.DataFrame:
    """Evaluate routing metrics on the validation split across candidate thresholds."""
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        mask = val_small_probs >= float(threshold)
        metrics = compute_routing_metrics(
            df=val_df,
            route_to_small=mask,
            policy_name=f"intelligent_th_{threshold:.3f}",
            small_suffix=routing_config.small_suffix,
            large_suffix=routing_config.large_suffix,
        )
        row = metrics.to_dict()
        row["threshold"] = float(threshold)
        rows.append(row)
    return pd.DataFrame(rows)


def _select_candidate_thresholds(
    val_probs: np.ndarray,
    training_config: RouterTrainingConfig,
) -> np.ndarray:
    """Build a clean set of candidate thresholds spanning validation confidence scores."""
    low = max(0.05, float(np.floor(val_probs.min() * 20.0) / 20.0))
    high = min(0.99, float(np.ceil(val_probs.max() * 20.0) / 20.0))
    grid = np.linspace(low, high, training_config.threshold_grid_points)
    combined = np.unique(np.round(np.append(grid, training_config.default_threshold), 4))
    return combined


def train_intelligent_router(
    paths: ProjectPaths = ProjectPaths(),
    data_config: DataConfig = DataConfig(),
    routing_config: RoutingConfig = RoutingConfig(),
    feature_config: FeatureConfig = FeatureConfig(),
    training_config: RouterTrainingConfig = RouterTrainingConfig(),
    threshold: Optional[float] = None,
) -> TrainingResult:
    """Train the Step 5 intelligent router strictly on train/val splits and persist artifacts.

    Held-out test data is never loaded or inspected during training or validation.
    """
    paths.ensure_output_dirs()

    # Load ONLY train and validation splits; held-out test stays untouched.
    splits = load_splits(paths=paths, data_config=data_config, include_test=False)
    train_df, val_df = splits.train, splits.val

    # Enforce leakage-free input column selection.
    input_cols = list(ALLOWED_INFERENCE_FEATURE_COLUMNS)
    validate_no_leakage_columns(input_cols)

    X_train = train_df[data_config.question_col].astype(str).tolist()
    X_val = val_df[data_config.question_col].astype(str).tolist()
    y_train = generate_routing_labels(train_df, small_correct_col=data_config.small_correct_col)
    y_val = generate_routing_labels(val_df, small_correct_col=data_config.small_correct_col)

    # Cross-validation check on train split only.
    cv = StratifiedKFold(
        n_splits=training_config.cv_folds,
        shuffle=True,
        random_state=training_config.random_seed,
    )
    cv_pipeline = _build_router_pipeline(feature_config=feature_config, training_config=training_config)
    oof_probs = cross_val_predict(cv_pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cv_roc_auc = float(roc_auc_score(y_train, oof_probs))
    cv_brier = float(brier_score_loss(y_train, oof_probs))
    logger.info(
        "Train %d-fold CV | ROC-AUC=%.4f | Brier=%.4f",
        training_config.cv_folds,
        cv_roc_auc,
        cv_brier,
    )

    # Fit final pipeline on the training split.
    pipeline = _build_router_pipeline(feature_config=feature_config, training_config=training_config)
    pipeline.fit(X_train, y_train)

    val_probs = pipeline.predict_proba(X_val)[:, 1]
    val_roc_auc = float(roc_auc_score(y_val, val_probs))
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    val_brier = float(brier_score_loss(y_val, val_probs))
    val_logloss = float(log_loss(y_val, val_probs, labels=[0, 1]))
    logger.info(
        "Validation Classifier | ROC-AUC=%.4f | PR-AUC=%.4f | Brier=%.4f | LogLoss=%.4f",
        val_roc_auc,
        val_pr_auc,
        val_brier,
        val_logloss,
    )

    # Evaluate validation routing tradeoffs across candidate thresholds.
    candidate_thresholds = _select_candidate_thresholds(val_probs, training_config)
    sweep_df = evaluate_threshold_sweep(
        val_df=val_df,
        val_small_probs=val_probs,
        thresholds=candidate_thresholds,
        routing_config=routing_config,
    )
    threshold_sweep_path = paths.results_dir / "step5_val_threshold_sweep.csv"
    sweep_df.to_csv(threshold_sweep_path, index=False)
    logger.info("Saved validation threshold sweep to %s", threshold_sweep_path)

    chosen_threshold = (
        float(threshold) if threshold is not None else float(training_config.default_threshold)
    )
    if not (0.0 <= chosen_threshold <= 1.0):
        raise ValueError(f"threshold must be between 0.0 and 1.0, got {chosen_threshold}.")

    val_route_mask = val_probs >= chosen_threshold
    val_routing_metrics = compute_routing_metrics(
        df=val_df,
        route_to_small=val_route_mask,
        policy_name=f"intelligent_router_th_{chosen_threshold:.2f}",
        small_suffix=routing_config.small_suffix,
        large_suffix=routing_config.large_suffix,
    )
    logger.info(
        "Validation Routing (threshold=%.2f) | acc=%.4f | small_pct=%.1f%% | mean_lat=%.2fs | flops_saved=%.1f%%",
        chosen_threshold,
        val_routing_metrics.accuracy,
        val_routing_metrics.small_model_usage_pct,
        val_routing_metrics.mean_latency_seconds,
        val_routing_metrics.flops_reduction_pct_vs_large,
    )

    # Persist trained sklearn pipeline (includes feature extractor + logistic regression) and metadata.
    joblib.dump(pipeline, paths.router_model_path)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "small_model_name": SMALL_MODEL_NAME,
        "large_model_name": LARGE_MODEL_NAME,
        "label_definition": "1 if Qwen3-4B is correct (route to small), 0 otherwise (route to large)",
        "allowed_inference_inputs": list(ALLOWED_INFERENCE_FEATURE_COLUMNS),
        "default_threshold": chosen_threshold,
        "data_config": asdict(data_config),
        "feature_config": asdict(feature_config),
        "training_config": asdict(training_config),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "train_positive_rate": float(y_train.mean()),
        "val_positive_rate": float(y_val.mean()),
        "train_cv_metrics": {
            "roc_auc": cv_roc_auc,
            "brier_score": cv_brier,
        },
        "val_classifier_metrics": {
            "roc_auc": val_roc_auc,
            "pr_auc": val_pr_auc,
            "brier_score": val_brier,
            "log_loss": val_logloss,
            "prob_min": float(val_probs.min()),
            "prob_median": float(np.median(val_probs)),
            "prob_max": float(val_probs.max()),
        },
        "val_routing_metrics": val_routing_metrics.to_dict(),
    }
    paths.router_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved trained router pipeline to %s", paths.router_model_path)
    logger.info("Saved router metadata to %s", paths.router_metadata_path)

    return TrainingResult(
        model_path=paths.router_model_path,
        metadata_path=paths.router_metadata_path,
        threshold_sweep_path=threshold_sweep_path,
        selected_threshold=chosen_threshold,
        train_size=len(train_df),
        val_size=len(val_df),
        train_cv_roc_auc=cv_roc_auc,
        train_cv_brier=cv_brier,
        val_roc_auc=val_roc_auc,
        val_pr_auc=val_pr_auc,
        val_brier=val_brier,
        val_log_loss=val_logloss,
        val_routing_metrics=val_routing_metrics.to_dict(),
    )
