"""Step 5: Classifier training, probability calibration, and validation threshold optimization."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from adaptive_router.config import (
    ALLOWED_INFERENCE_FEATURE_COLUMNS,
    LARGE_MODEL_NAME,
    SMALL_MODEL_NAME,
    STANDARD_LABEL_CONVENTION,
    DataConfig,
    FeatureConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.data import (
    file_sha256,
    generate_routing_labels,
    generate_routing_targets,
    load_splits,
)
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


class ConstantPrevalencePredictor:
    """Diagnostic constant-score predictor returning training class prevalence."""

    def __init__(self) -> None:
        self.prevalence_: float = 0.5

    def fit(self, X: Sequence[str], y: np.ndarray) -> ConstantPrevalencePredictor:
        self.prevalence_ = float(np.mean(y))
        return self

    def predict_proba(self, X: Sequence[str]) -> np.ndarray:
        p1 = np.full(len(X), self.prevalence_, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


def build_classifier(training_config: RouterTrainingConfig) -> BaseEstimator:
    """Instantiate a lightweight scikit-learn classifier from RouterTrainingConfig."""
    ctype = training_config.classifier_type.lower()
    seed = training_config.random_seed

    if ctype == "logistic_regression":
        penalty = training_config.penalty.lower()
        solver = "liblinear" if penalty == "l1" else "lbfgs"
        return LogisticRegression(
            C=float(training_config.classifier_c),
            penalty=penalty,
            solver=solver,
            class_weight=training_config.class_weight,
            max_iter=int(training_config.max_iter),
            random_state=seed,
        )
    if ctype == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight=training_config.class_weight,
            random_state=seed,
            n_jobs=1,
        )
    if ctype == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight=training_config.class_weight,
            random_state=seed,
            n_jobs=1,
        )
    if ctype == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.8,
            max_features="sqrt",
            random_state=seed,
        )
    if ctype == "linear_svc_calibrated":
        base_svc = LinearSVC(
            C=float(training_config.classifier_c),
            class_weight=training_config.class_weight,
            max_iter=5000,
            random_state=seed,
        )
        return CalibratedClassifierCV(
            estimator=base_svc,
            method="sigmoid",
            cv=min(5, int(training_config.cv_folds)),
        )
    if ctype == "dummy_prior":
        return DummyClassifier(strategy="prior")
    raise ValueError(f"Unsupported classifier_type: {training_config.classifier_type}")


def build_router_pipeline(
    feature_config: FeatureConfig,
    training_config: RouterTrainingConfig,
    estimator_override: Optional[BaseEstimator] = None,
) -> Pipeline:
    """Create an end-to-end scikit-learn Pipeline from question text to score/probability."""
    features = build_feature_pipeline(feature_config=feature_config)
    classifier = (
        clone(estimator_override)
        if estimator_override is not None
        else build_classifier(training_config)
    )

    if training_config.calibration_method in ("sigmoid", "isotonic"):
        # Avoid double-wrapping LinearSVC which is already calibrated.
        if not isinstance(classifier, CalibratedClassifierCV):
            classifier = CalibratedClassifierCV(
                estimator=classifier,
                method=training_config.calibration_method,
                cv=StratifiedKFold(
                    n_splits=min(5, int(training_config.cv_folds)),
                    shuffle=True,
                    random_state=training_config.random_seed,
                ),
            )
    elif training_config.calibration_method != "none":
        raise ValueError(
            f"Unsupported calibration_method '{training_config.calibration_method}'. "
            "Expected 'none', 'sigmoid', or 'isotonic'."
        )

    return Pipeline(
        steps=[
            ("features", features),
            ("classifier", classifier),
        ]
    )


def _build_router_pipeline(
    feature_config: FeatureConfig,
    training_config: RouterTrainingConfig,
) -> Pipeline:
    """Backward-compatible helper building a router pipeline."""
    return build_router_pipeline(feature_config=feature_config, training_config=training_config)


def fit_pipeline_with_optional_weights(
    pipeline: Pipeline,
    X: Sequence[str],
    y: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
) -> Pipeline:
    """Fit a scikit-learn pipeline passing sample_weight cleanly when supported."""
    if sample_weights is None:
        return pipeline.fit(X, y)
    clf = pipeline.named_steps["classifier"]
    if isinstance(clf, CalibratedClassifierCV):
        # CalibratedClassifierCV supports sample_weight in fit().
        return pipeline.fit(X, y, classifier__sample_weight=sample_weights)
    try:
        return pipeline.fit(X, y, classifier__sample_weight=sample_weights)
    except TypeError:
        return pipeline.fit(X, y)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute discrimination, calibration, and thresholded classification metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    preds = (p_arr >= float(threshold)).astype(int)
    has_both = len(np.unique(y_arr)) >= 2

    cm = confusion_matrix(y_arr, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "roc_auc": float(roc_auc_score(y_arr, p_arr)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_arr, p_arr)) if has_both else float("nan"),
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr, labels=[0, 1])),
        "precision": float(precision_score(y_arr, preds, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, zero_division=0)),
        "f1": float(f1_score(y_arr, preds, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_arr, preds)) if has_both else float(np.mean(preds == y_arr)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "prob_min": float(p_arr.min()),
        "prob_median": float(np.median(p_arr)),
        "prob_max": float(p_arr.max()),
        "positive_rate": float(y_arr.mean()),
    }


def evaluate_threshold_sweep(
    val_df: pd.DataFrame,
    val_small_probs: np.ndarray,
    thresholds: np.ndarray,
    routing_config: RoutingConfig = RoutingConfig(),
) -> pd.DataFrame:
    """Evaluate routing metrics on the validation split across candidate thresholds."""
    from adaptive_router.data import normalize_boolean_series

    if val_df.empty:
        raise ValueError("Cannot evaluate threshold sweep on an empty DataFrame.")

    s_suf = routing_config.small_suffix
    l_suf = routing_config.large_suffix
    n = len(val_df)
    s_ok = normalize_boolean_series(val_df[f"is_correct_{s_suf}"], f"is_correct_{s_suf}").to_numpy()
    l_ok = normalize_boolean_series(val_df[f"is_correct_{l_suf}"], f"is_correct_{l_suf}").to_numpy()
    s_lat = val_df[f"latency_seconds_{s_suf}"].astype(float).to_numpy()
    l_lat = val_df[f"latency_seconds_{l_suf}"].astype(float).to_numpy()
    s_ttft = val_df[f"time_to_first_token_seconds_{s_suf}"].astype(float).to_numpy()
    l_ttft = val_df[f"time_to_first_token_seconds_{l_suf}"].astype(float).to_numpy()
    s_tok = val_df[f"generated_tokens_{s_suf}"].astype(int).to_numpy()
    l_tok = val_df[f"generated_tokens_{l_suf}"].astype(int).to_numpy()
    s_fl = val_df[f"estimated_decode_flops_{s_suf}"].astype(float).to_numpy()
    l_fl = val_df[f"estimated_decode_flops_{l_suf}"].astype(float).to_numpy()
    s_ga = val_df[f"gpu_peak_allocated_gb_{s_suf}"].astype(float).to_numpy()
    l_ga = val_df[f"gpu_peak_allocated_gb_{l_suf}"].astype(float).to_numpy()
    s_gr = val_df[f"gpu_peak_reserved_gb_{s_suf}"].astype(float).to_numpy()
    l_gr = val_df[f"gpu_peak_reserved_gb_{l_suf}"].astype(float).to_numpy()

    large_acc = float(l_ok.mean())
    large_tot_lat = float(l_lat.sum())
    large_tot_fl = float(l_fl.sum())

    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        th = float(threshold)
        mask = val_small_probs >= th
        correct_arr = np.where(mask, s_ok, l_ok)
        lat_arr = np.where(mask, s_lat, l_lat)
        ttft_arr = np.where(mask, s_ttft, l_ttft)
        tok_arr = np.where(mask, s_tok, l_tok)
        fl_arr = np.where(mask, s_fl, l_fl)
        ga_arr = np.where(mask, s_ga, l_ga)
        gr_arr = np.where(mask, s_gr, l_gr)

        correct_cnt = int(correct_arr.sum())
        acc = float(correct_cnt / n)
        small_cnt = int(mask.sum())
        large_cnt = int(n - small_cnt)
        tot_lat = float(lat_arr.sum())
        tot_fl = float(fl_arr.sum())

        rows.append(
            {
                "policy_name": f"intelligent_th_{th:.3f}",
                "total_questions": n,
                "correct_answers": correct_cnt,
                "accuracy": acc,
                "small_model_usage_count": small_cnt,
                "large_model_usage_count": large_cnt,
                "small_model_usage_pct": float(100.0 * small_cnt / n),
                "large_model_usage_pct": float(100.0 * large_cnt / n),
                "mean_latency_seconds": float(lat_arr.mean()),
                "total_latency_seconds": tot_lat,
                "latency_seconds_per_correct_answer": float(tot_lat / correct_cnt) if correct_cnt > 0 else float("inf"),
                "mean_ttft_seconds": float(ttft_arr.mean()),
                "mean_generated_tokens": float(tok_arr.mean()),
                "total_generated_tokens": int(tok_arr.sum()),
                "mean_estimated_decode_flops": float(fl_arr.mean()),
                "total_estimated_decode_flops": tot_fl,
                "estimated_decode_flops_per_correct_answer": float(tot_fl / correct_cnt) if correct_cnt > 0 else float("inf"),
                "mean_gpu_peak_allocated_gb": float(ga_arr.mean()),
                "max_gpu_peak_reserved_gb": float(gr_arr.max()),
                "latency_reduction_pct_vs_large": float(100.0 * (large_tot_lat - tot_lat) / large_tot_lat) if large_tot_lat > 0 else 0.0,
                "flops_reduction_pct_vs_large": float(100.0 * (large_tot_fl - tot_fl) / large_tot_fl) if large_tot_fl > 0 else 0.0,
                "accuracy_delta_vs_large": float(acc - large_acc),
                "threshold": th,
            }
        )
    return pd.DataFrame(rows)


def build_candidate_thresholds(
    val_probs: np.ndarray,
    extra_thresholds: Sequence[float] = (),
) -> np.ndarray:
    """Build candidate thresholds including 0.0 (all-small), 1.0 (all-large), and unique midpoints."""
    unique_probs = np.unique(np.round(np.asarray(val_probs, dtype=float), 6))
    midpoints = (unique_probs[:-1] + unique_probs[1:]) / 2.0 if len(unique_probs) > 1 else np.array([])
    eps_above = np.array([min(1.0, float(unique_probs.max()) + 1e-4)]) if len(unique_probs) > 0 else np.array([])
    grid = np.linspace(0.0, 1.0, 41)
    combined = np.concatenate(([0.0, 1.0], unique_probs, midpoints, eps_above, grid, np.asarray(extra_thresholds, dtype=float)))
    combined = np.clip(combined, 0.0, 1.0)
    return np.unique(np.round(combined, 6))


def _select_candidate_thresholds(
    val_probs: np.ndarray,
    training_config: RouterTrainingConfig,
) -> np.ndarray:
    """Build clean threshold sweep grid spanning validation probabilities plus endpoints."""
    low = max(0.05, float(np.floor(val_probs.min() * 20.0) / 20.0))
    high = min(0.99, float(np.ceil(val_probs.max() * 20.0) / 20.0))
    grid = np.linspace(low, high, training_config.threshold_grid_points)
    combined = np.unique(
        np.round(np.concatenate(([0.0], grid, [training_config.default_threshold, 1.0])), 4)
    )
    return combined


def optimize_threshold_on_validation(
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    allowed_accuracy_loss: float = 0.01,
    routing_config: RoutingConfig = RoutingConfig(),
    min_small_usage_pct: float = 0.0,
) -> dict[str, Any]:
    """Automatically select routing threshold on validation data only.

    Objective:
        Maximize `flops_reduction_pct_vs_large` subject to:
        `accuracy >= always_large_accuracy - allowed_accuracy_loss`
        (and optional `small_model_usage_pct >= min_small_usage_pct`).
    Deterministic tie-breaking:
        1. Higher `flops_reduction_pct_vs_large`
        2. Higher `accuracy`
        3. Lower `mean_latency_seconds`
        4. Lower `threshold`
    """
    candidates = build_candidate_thresholds(val_probs)
    sweep_df = evaluate_threshold_sweep(
        val_df=val_df,
        val_small_probs=val_probs,
        thresholds=candidates,
        routing_config=routing_config,
    )
    large_mask = np.zeros(len(val_df), dtype=bool)
    always_large_metrics = compute_routing_metrics(
        df=val_df,
        route_to_small=large_mask,
        policy_name="always_large",
        small_suffix=routing_config.small_suffix,
        large_suffix=routing_config.large_suffix,
    )
    min_required_acc = float(always_large_metrics.accuracy - allowed_accuracy_loss)

    feasible = sweep_df[
        (sweep_df["accuracy"] >= min_required_acc - 1e-12)
        & (sweep_df["small_model_usage_pct"] >= min_small_usage_pct - 1e-12)
    ].copy()

    constraint_satisfied = not feasible.empty
    if constraint_satisfied:
        feasible = feasible.sort_values(
            by=["flops_reduction_pct_vs_large", "accuracy", "mean_latency_seconds", "threshold"],
            ascending=[False, False, True, True],
        )
        chosen_row = feasible.iloc[0].to_dict()
        fallback_used = False
    else:
        # Safe baseline fallback: Always-Large (threshold = 1.0 when max prob < 1.0, or > max_prob).
        fallback_row = sweep_df.sort_values(
            by=["accuracy", "flops_reduction_pct_vs_large", "mean_latency_seconds", "threshold"],
            ascending=[False, False, True, False],
        ).iloc[0].to_dict()
        chosen_row = fallback_row
        fallback_used = True

    return {
        "selected_threshold": float(chosen_row["threshold"]),
        "constraint_satisfied": bool(constraint_satisfied),
        "fallback_used": bool(fallback_used),
        "allowed_accuracy_loss": float(allowed_accuracy_loss),
        "always_large_val_accuracy": float(always_large_metrics.accuracy),
        "min_required_val_accuracy": min_required_acc,
        "selected_val_metrics": chosen_row,
        "sweep_df": sweep_df,
    }


def compute_oof_probabilities(
    pipeline: Pipeline,
    X_train: Sequence[str],
    y_train: np.ndarray,
    cv_folds: int = 5,
    random_seed: int = 42,
    sample_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute stratified out-of-fold probabilities strictly inside training data."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    oof = np.zeros(len(y_train), dtype=np.float64)
    X_arr = np.asarray(list(X_train), dtype=object)
    for train_idx, val_idx in cv.split(X_arr, y_train):
        fold_pipe = clone(pipeline)
        X_f_tr = X_arr[train_idx].tolist()
        y_f_tr = y_train[train_idx]
        w_f_tr = sample_weights[train_idx] if sample_weights is not None else None
        fit_pipeline_with_optional_weights(fold_pipe, X_f_tr, y_f_tr, w_f_tr)
        X_f_val = X_arr[val_idx].tolist()
        oof[val_idx] = fold_pipe.predict_proba(X_f_val)[:, 1]
    return oof


def train_intelligent_router(
    paths: ProjectPaths = ProjectPaths(),
    data_config: DataConfig = DataConfig(),
    routing_config: RoutingConfig = RoutingConfig(),
    feature_config: FeatureConfig = FeatureConfig(),
    training_config: RouterTrainingConfig = RouterTrainingConfig(),
    threshold: Optional[float] = None,
    auto_optimize_threshold: bool = False,
    save_to_improved: bool = False,
) -> TrainingResult:
    """Train the Step 5 intelligent router strictly on train/val splits and persist artifacts.

    Held-out test data is never loaded or inspected during training or validation.
    """
    if save_to_improved:
        paths.ensure_improved_dirs()
        model_out = paths.improved_router_model_path
        meta_out = paths.improved_router_metadata_path
        sweep_out = paths.improved_results_dir / "validation_threshold_sweep.csv"
    else:
        paths.ensure_output_dirs()
        model_out = paths.router_model_path
        meta_out = paths.router_metadata_path
        sweep_out = paths.results_dir / "step5_val_threshold_sweep.csv"

    # Load ONLY train and validation splits; held-out test stays untouched.
    splits = load_splits(paths=paths, data_config=data_config, include_test=False)
    train_df, val_df = splits.train, splits.val

    input_cols = list(ALLOWED_INFERENCE_FEATURE_COLUMNS)
    validate_no_leakage_columns(input_cols)

    X_train = train_df[data_config.question_col].astype(str).tolist()
    X_val = val_df[data_config.question_col].astype(str).tolist()

    train_targets = generate_routing_targets(
        train_df,
        strategy=training_config.label_strategy,
        lambda_cost=training_config.lambda_cost,
        cost_metric=training_config.cost_metric,
        cost_scale=None,
        small_correct_col=data_config.small_correct_col,
        large_correct_col=data_config.large_correct_col,
        small_suffix=routing_config.small_suffix,
        large_suffix=routing_config.large_suffix,
    )
    val_targets = generate_routing_targets(
        val_df,
        strategy=training_config.label_strategy,
        lambda_cost=training_config.lambda_cost,
        cost_metric=training_config.cost_metric,
        cost_scale=train_targets["cost_scale"],
        small_correct_col=data_config.small_correct_col,
        large_correct_col=data_config.large_correct_col,
        small_suffix=routing_config.small_suffix,
        large_suffix=routing_config.large_suffix,
    )
    y_train = train_targets["y_route_small"]
    y_val = val_targets["y_route_small"]
    sample_weights = train_targets["sample_weights"] if training_config.use_sample_weights else None

    cv_pipeline = _build_router_pipeline(feature_config=feature_config, training_config=training_config)
    oof_probs = compute_oof_probabilities(
        pipeline=cv_pipeline,
        X_train=X_train,
        y_train=y_train,
        cv_folds=training_config.cv_folds,
        random_seed=training_config.random_seed,
        sample_weights=sample_weights,
    )
    cv_roc_auc = float(roc_auc_score(y_train, oof_probs))
    cv_brier = float(brier_score_loss(y_train, oof_probs))
    logger.info(
        "Train %d-fold CV | ROC-AUC=%.4f | Brier=%.4f",
        training_config.cv_folds,
        cv_roc_auc,
        cv_brier,
    )

    pipeline = _build_router_pipeline(feature_config=feature_config, training_config=training_config)
    fit_pipeline_with_optional_weights(pipeline, X_train, y_train, sample_weights)

    val_probs = np.asarray(pipeline.predict_proba(X_val)[:, 1], dtype=np.float64)
    val_roc_auc = float(roc_auc_score(y_val, val_probs))
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    val_brier = float(brier_score_loss(y_val, val_probs))
    val_logloss = float(log_loss(y_val, np.clip(val_probs, 1e-7, 1.0 - 1e-7), labels=[0, 1]))

    if auto_optimize_threshold and threshold is None:
        opt = optimize_threshold_on_validation(
            val_df=val_df,
            val_probs=val_probs,
            allowed_accuracy_loss=training_config.allowed_accuracy_loss,
            routing_config=routing_config,
        )
        chosen_threshold = float(opt["selected_threshold"])
        sweep_df = opt["sweep_df"]
        threshold_info = {
            "selection_method": "auto_validation_constrained_flops_maximization",
            "allowed_accuracy_loss": training_config.allowed_accuracy_loss,
            "constraint_satisfied": opt["constraint_satisfied"],
            "fallback_used": opt["fallback_used"],
            "always_large_val_accuracy": opt["always_large_val_accuracy"],
        }
    else:
        candidate_thresholds = _select_candidate_thresholds(val_probs, training_config)
        sweep_df = evaluate_threshold_sweep(
            val_df=val_df,
            val_small_probs=val_probs,
            thresholds=candidate_thresholds,
            routing_config=routing_config,
        )
        chosen_threshold = (
            float(threshold) if threshold is not None else float(training_config.default_threshold)
        )
        threshold_info = {
            "selection_method": "explicit_or_config_default",
            "allowed_accuracy_loss": training_config.allowed_accuracy_loss,
        }

    if not (0.0 <= chosen_threshold <= 1.0):
        raise ValueError(f"threshold must be between 0.0 and 1.0, got {chosen_threshold}.")

    sweep_df.to_csv(sweep_out, index=False)

    val_route_mask = val_probs >= chosen_threshold
    val_routing_metrics = compute_routing_metrics(
        df=val_df,
        route_to_small=val_route_mask,
        policy_name=f"intelligent_router_th_{chosen_threshold:.2f}",
        small_suffix=routing_config.small_suffix,
        large_suffix=routing_config.large_suffix,
    )

    try:
        feature_names = pipeline.named_steps["features"].get_feature_names_out().tolist()
    except Exception:
        feature_names = []

    joblib.dump(pipeline, model_out)
    metadata = {
        "model_version": "2.0.0" if save_to_improved else "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "small_model_name": SMALL_MODEL_NAME,
        "large_model_name": LARGE_MODEL_NAME,
        "label_convention": STANDARD_LABEL_CONVENTION,
        "label_strategy": training_config.label_strategy,
        "label_definition": "1 if route to small (Qwen3-4B), 0 otherwise (escalate to Qwen3-8B)",
        "calibration_method": training_config.calibration_method,
        "is_calibrated": training_config.calibration_method != "none"
        or training_config.classifier_type == "linear_svc_calibrated",
        "allowed_inference_inputs": list(ALLOWED_INFERENCE_FEATURE_COLUMNS),
        "default_threshold": chosen_threshold,
        "threshold_selection": threshold_info,
        "data_config": asdict(data_config),
        "feature_config": asdict(feature_config),
        "training_config": asdict(training_config),
        "dataset_hashes": {
            "train_csv_sha256": file_sha256(paths.train_results_csv),
        },
        "feature_count": len(feature_names),
        "feature_names_sample": feature_names[:100],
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
    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return TrainingResult(
        model_path=model_out,
        metadata_path=meta_out,
        threshold_sweep_path=sweep_out,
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
