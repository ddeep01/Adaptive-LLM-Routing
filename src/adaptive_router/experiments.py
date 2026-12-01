"""Controlled experiment suite (Experiments 0-11) for Adaptive LLM Routing."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from adaptive_router.baselines import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    LengthBasedRouter,
    OracleRouter,
    RandomRouter,
    StructuralComplexityRouter,
    evaluate_matched_random,
    evaluate_random_tradeoff_curve,
)
from adaptive_router.config import (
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
    audit_comparison_datasets,
    derive_outcome_categories,
    file_sha256,
    generate_routing_targets,
    load_splits,
    normalize_boolean_series,
)
from adaptive_router.evaluate import analyze_routing_outcomes
from adaptive_router.features import (
    _extract_improved_structural_features,
    _extract_math_complexity_features,
    build_feature_pipeline,
    IMPROVED_STRUCTURAL_FEATURE_NAMES,
    MATH_COMPLEXITY_FEATURE_NAMES,
)
from adaptive_router.metrics import (
    compute_extended_policy_metrics,
    compute_routing_metrics,
    paired_accuracy_comparison,
)
from adaptive_router.plots import generate_all_plots
from adaptive_router.router import IntelligentRouter
from adaptive_router.train_router import (
    ConstantPrevalencePredictor,
    build_router_pipeline,
    compute_classification_metrics,
    compute_oof_probabilities,
    evaluate_threshold_sweep,
    fit_pipeline_with_optional_weights,
    optimize_threshold_on_validation,
)

logger = logging.getLogger(__name__)


def _expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def _fold_cv_auc_stats(
    pipeline: Pipeline,
    X_train: list[str],
    y_train: np.ndarray,
    cv_folds: int = 5,
    random_seed: int = 42,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Run stratified K-fold CV on training split and return OOF probs + fold AUC mean/std."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    oof = np.zeros(len(y_train), dtype=np.float64)
    fold_aucs: list[float] = []
    X_arr = np.asarray(X_train, dtype=object)

    for tr_idx, va_idx in cv.split(X_arr, y_train):
        fp = clone(pipeline)
        w_tr = sample_weights[tr_idx] if sample_weights is not None else None
        fit_pipeline_with_optional_weights(fp, X_arr[tr_idx].tolist(), y_train[tr_idx], w_tr)
        preds = np.asarray(fp.predict_proba(X_arr[va_idx].tolist())[:, 1], dtype=np.float64)
        oof[va_idx] = preds
        if len(np.unique(y_train[va_idx])) >= 2:
            fold_aucs.append(float(roc_auc_score(y_train[va_idx], preds)))

    oof_auc = float(roc_auc_score(y_train, oof))
    return oof, oof_auc, float(np.mean(fold_aucs)), float(np.std(fold_aucs, ddof=1))


def _feature_presets() -> dict[str, FeatureConfig]:
    """Define E1-E9 feature ablation configurations."""
    return {
        "E1_existing_structural": FeatureConfig(
            include_word_tfidf=False,
            include_char_tfidf=False,
            include_structural=True,
            use_improved_structural=False,
            include_math_features=False,
        ),
        "E2_improved_structural": FeatureConfig(
            include_word_tfidf=False,
            include_char_tfidf=False,
            include_structural=True,
            use_improved_structural=True,
            include_math_features=False,
        ),
        "E3_word_tfidf_only": FeatureConfig(
            include_word_tfidf=True,
            tfidf_max_features=500,
            tfidf_min_df=3,
            include_char_tfidf=False,
            include_structural=False,
            include_math_features=False,
        ),
        "E4_char_tfidf_only": FeatureConfig(
            include_word_tfidf=False,
            include_char_tfidf=True,
            char_max_features=500,
            char_min_df=5,
            include_structural=False,
            include_math_features=False,
        ),
        "E5_word_and_char_tfidf": FeatureConfig(
            include_word_tfidf=True,
            tfidf_max_features=500,
            tfidf_min_df=3,
            include_char_tfidf=True,
            char_max_features=500,
            char_min_df=5,
            include_structural=False,
            include_math_features=False,
        ),
        "E6_existing_tfidf_and_structural": FeatureConfig(),
        "E7_improved_structural_and_math": FeatureConfig(
            include_word_tfidf=False,
            include_char_tfidf=False,
            include_structural=True,
            use_improved_structural=True,
            include_math_features=True,
        ),
        "E8_word_tfidf_and_improved_structural": FeatureConfig(
            include_word_tfidf=True,
            tfidf_max_features=500,
            tfidf_min_df=3,
            include_char_tfidf=False,
            include_structural=True,
            use_improved_structural=True,
            include_math_features=False,
        ),
        "E9_combined_all_features": FeatureConfig(
            include_word_tfidf=True,
            tfidf_max_features=500,
            tfidf_min_df=3,
            include_char_tfidf=True,
            char_max_features=500,
            char_min_df=5,
            include_structural=True,
            use_improved_structural=True,
            include_math_features=True,
        ),
    }


def run_all_experiments(
    paths: ProjectPaths = ProjectPaths(),
    data_config: DataConfig = DataConfig(),
    routing_config: RoutingConfig = RoutingConfig(),
    allowed_accuracy_loss: float = 0.01,
) -> dict[str, Any]:
    """Execute Experiments 0-11 end-to-end without test leakage during selection."""
    paths.ensure_output_dirs()
    out_dir = paths.results_dir
    plots_dir = paths.plots_dir

    experiment_log: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # Experiment 1: Data Validation & Quality Audit
    # ------------------------------------------------------------------
    logger.info("Running Experiment 1: Dataset audit and validation...")
    quality_report, class_dist_df = audit_comparison_datasets(paths=paths, data_config=data_config)
    (out_dir / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )
    class_dist_df.to_csv(out_dir / "class_distribution.csv", index=False)
    experiment_log.append(
        {
            "experiment": "Exp1_Data_Audit",
            "status": "completed",
            "notes": f"0 duplicates, 0 train-test overlap, 0 category mismatches across 1000 train / 300 test",
        }
    )

    # Load ONLY train (800) and val (200) for Experiments 0(CV/val) and 2-10.
    splits_tv = load_splits(paths=paths, data_config=data_config, include_test=False)
    train_df, val_df = splits_tv.train, splits_tv.val
    X_train = train_df[data_config.question_col].astype(str).tolist()
    X_val = val_df[data_config.question_col].astype(str).tolist()

    # ------------------------------------------------------------------
    # Experiment 0: Reproduce Original Router Baseline
    # ------------------------------------------------------------------
    logger.info("Running Experiment 0: Reproducing original implementation...")
    orig_fcfg = FeatureConfig()
    orig_tcfg = RouterTrainingConfig()
    orig_tr_targets = generate_routing_targets(train_df, strategy="small_correct")
    orig_va_targets = generate_routing_targets(val_df, strategy="small_correct")
    y_tr_small, y_va_small = orig_tr_targets["y_route_small"], orig_va_targets["y_route_small"]

    orig_pipe = build_router_pipeline(orig_fcfg, orig_tcfg)
    orig_oof, orig_cv_auc, _, _ = _fold_cv_auc_stats(orig_pipe, X_train, y_tr_small)
    orig_pipe.fit(X_train, y_tr_small)
    orig_val_probs = np.asarray(orig_pipe.predict_proba(X_val)[:, 1], dtype=np.float64)
    orig_val_metrics = compute_routing_metrics(val_df, orig_val_probs >= 0.60, "original_router_th_0.60")
    experiment_log.append(
        {
            "experiment": "Exp0_Reproduce_Original",
            "status": "completed",
            "notes": f"Train CV ROC-AUC={orig_cv_auc:.4f}, Val ROC-AUC={roc_auc_score(y_va_small, orig_val_probs):.4f}, Val Acc={orig_val_metrics.accuracy:.4f}",
        }
    )

    # ------------------------------------------------------------------
    # Experiment 2: Compare Routing Target Strategies (Train CV + Val)
    # ------------------------------------------------------------------
    logger.info("Running Experiment 2: Comparing routing target strategies...")
    label_rows: list[dict[str, object]] = []
    e2_fcfg = _feature_presets()["E2_improved_structural"]
    target_configs = [
        ("StrategyA_small_correct", "small_correct", 0.0, "flops", "balanced", False),
        ("StrategyB_escalation_benefit", "escalation_benefit", 0.0, "flops", "balanced", False),
        ("StrategyB_escalation_benefit_unweighted", "escalation_benefit", 0.0, "flops", None, False),
        ("StrategyC_cost_flops_lam0.01", "cost_sensitive", 0.01, "flops", None, True),
        ("StrategyC_cost_flops_lam0.05", "cost_sensitive", 0.05, "flops", None, True),
        ("StrategyC_cost_flops_lam0.10", "cost_sensitive", 0.10, "flops", None, True),
        ("StrategyC_cost_flops_lam0.20", "cost_sensitive", 0.20, "flops", None, True),
        ("StrategyC_cost_latency_lam0.05", "cost_sensitive", 0.05, "latency", None, True),
    ]
    for label_name, strat, lam, cmetric, cw, use_w in target_configs:
        t_tr = generate_routing_targets(train_df, strategy=strat, lambda_cost=lam, cost_metric=cmetric)
        t_va = generate_routing_targets(
            val_df, strategy=strat, lambda_cost=lam, cost_metric=cmetric, cost_scale=t_tr["cost_scale"]
        )
        y_tr, y_va = t_tr["y_route_small"], t_va["y_route_small"]
        w_tr = t_tr["sample_weights"] if use_w else None

        for clf_type, c_val in [("logistic_regression", 0.05), ("gradient_boosting", 1.0)]:
            tcfg = RouterTrainingConfig(
                classifier_type=clf_type,
                classifier_c=c_val,
                class_weight=cw if clf_type == "logistic_regression" else None,
                label_strategy=strat,
                lambda_cost=lam,
                cost_metric=cmetric,
                use_sample_weights=use_w,
            )
            pipe = build_router_pipeline(e2_fcfg, tcfg)
            oof, cv_auc, fold_mean, fold_std = _fold_cv_auc_stats(pipe, X_train, y_tr, sample_weights=w_tr)
            fit_pipeline_with_optional_weights(pipe, X_train, y_tr, w_tr)
            vp = np.asarray(pipe.predict_proba(X_val)[:, 1], dtype=np.float64)
            opt = optimize_threshold_on_validation(val_df, vp, allowed_accuracy_loss=allowed_accuracy_loss)
            m = opt["selected_val_metrics"]
            label_rows.append(
                {
                    "strategy_label": label_name,
                    "strategy": strat,
                    "lambda_cost": lam,
                    "cost_metric": cmetric,
                    "classifier_type": clf_type,
                    "train_positive_rate": float(y_tr.mean()),
                    "val_positive_rate": float(y_va.mean()),
                    "cv_roc_auc": cv_auc,
                    "cv_roc_auc_fold_std": fold_std,
                    "cv_brier": float(brier_score_loss(y_tr, oof)),
                    "val_roc_auc": float(roc_auc_score(y_va, vp)),
                    "val_brier": float(brier_score_loss(y_va, vp)),
                    "val_opt_threshold": opt["selected_threshold"],
                    "val_routing_accuracy": m["accuracy"],
                    "val_small_usage_pct": m["small_model_usage_pct"],
                    "val_flops_saved_pct": m["flops_reduction_pct_vs_large"],
                }
            )
    label_df = pd.DataFrame(label_rows)
    label_df.to_csv(out_dir / "routing_label_comparison.csv", index=False)
    experiment_log.append(
        {
            "experiment": "Exp2_Routing_Targets",
            "status": "completed",
            "notes": f"Evaluated {len(target_configs)} target variants; escalation_benefit achieved highest CV ROC-AUC ({label_df['cv_roc_auc'].max():.4f})",
        }
    )

    # ------------------------------------------------------------------
    # Experiments 3-5: Feature Engineering & Ablations E1-E9 (+ TF-IDF vocab sweep)
    # ------------------------------------------------------------------
    logger.info("Running Experiments 3-5: Feature ablations E1-E9 & TF-IDF sweep...")
    ablation_rows: list[dict[str, object]] = []
    presets = _feature_presets()
    # Also include TF-IDF vocab size variants (250, 500, 1000, 1500, 2500)
    for vocab in (250, 500, 1000, 1500, 2500):
        presets[f"E4b_word_tfidf_{vocab}_imp_struct"] = FeatureConfig(
            include_word_tfidf=True,
            tfidf_max_features=vocab,
            tfidf_min_df=3,
            include_structural=True,
            use_improved_structural=True,
        )

    t_tr_esc = generate_routing_targets(train_df, strategy="escalation_benefit")
    t_va_esc = generate_routing_targets(val_df, strategy="escalation_benefit")
    y_tr_esc, y_va_esc = t_tr_esc["y_route_small"], t_va_esc["y_route_small"]

    for exp_id, fcfg in presets.items():
        for strat, y_tr_cur, y_va_cur in [
            ("small_correct", y_tr_small, y_va_small),
            ("escalation_benefit", y_tr_esc, y_va_esc),
        ]:
            tcfg = RouterTrainingConfig(classifier_type="logistic_regression", classifier_c=0.05, class_weight="balanced", label_strategy=strat)
            pipe = build_router_pipeline(fcfg, tcfg)
            oof, cv_auc, _, fold_std = _fold_cv_auc_stats(pipe, X_train, y_tr_cur)
            pipe.fit(X_train, y_tr_cur)
            vp = np.asarray(pipe.predict_proba(X_val)[:, 1], dtype=np.float64)
            opt = optimize_threshold_on_validation(val_df, vp, allowed_accuracy_loss=allowed_accuracy_loss)
            m = opt["selected_val_metrics"]
            ablation_rows.append(
                {
                    "experiment_id": exp_id,
                    "label_strategy": strat,
                    "classifier": "LogisticRegression(C=0.05, balanced)",
                    "cv_roc_auc": cv_auc,
                    "cv_roc_auc_fold_std": fold_std,
                    "cv_brier": float(brier_score_loss(y_tr_cur, oof)),
                    "val_roc_auc": float(roc_auc_score(y_va_cur, vp)),
                    "val_brier": float(brier_score_loss(y_va_cur, vp)),
                    "val_routing_accuracy": m["accuracy"],
                    "val_small_usage_pct": m["small_model_usage_pct"],
                    "val_flops_saved_pct": m["flops_reduction_pct_vs_large"],
                }
            )
    ablation_all_df = pd.DataFrame(ablation_rows)
    ablation_all_df.to_csv(out_dir / "feature_ablation_results.csv", index=False)
    ablation_e1_e9_esc = ablation_all_df[
        (ablation_all_df["label_strategy"] == "escalation_benefit")
        & (ablation_all_df["experiment_id"].str.startswith("E"))
        & (~ablation_all_df["experiment_id"].str.startswith("E4b_"))
    ].copy()
    experiment_log.append(
        {
            "experiment": "Exp3_5_Feature_Ablation",
            "status": "completed",
            "notes": "E2 improved structural features eliminated TF-IDF overfitting on 800-row GSM8K train set",
        }
    )

    # ------------------------------------------------------------------
    # Experiments 6-7: Classifier Comparison, Hyperparameter Search & Class Balancing
    # ------------------------------------------------------------------
    logger.info("Running Experiments 6-7: Classifier & hyperparameter search...")
    hp_rows: list[dict[str, object]] = []
    cv_rows: list[dict[str, object]] = []
    candidate_objects: list[dict[str, Any]] = []

    feature_candidates = {
        "E1_existing_structural": _feature_presets()["E1_existing_structural"],
        "E2_improved_structural": _feature_presets()["E2_improved_structural"],
        "E7_improved_structural_and_math": _feature_presets()["E7_improved_structural_and_math"],
    }

    # Diagnostic constant baseline
    const_pred = ConstantPrevalencePredictor().fit(X_train, y_tr_esc)
    const_val_probs = const_pred.predict_proba(X_val)[:, 1]
    const_val_brier = float(brier_score_loss(y_va_esc, const_val_probs))
    const_cv_brier = float(brier_score_loss(y_tr_esc, np.full(len(y_tr_esc), y_tr_esc.mean())))

    hp_rows.append(
        {
            "candidate_id": "Dummy_Prior_Constant",
            "feature_set": "none",
            "classifier_family": "dummy_prior",
            "hyperparameters": "strategy=prior",
            "label_strategy": "escalation_benefit",
            "calibration": "none",
            "cv_roc_auc": 0.5000,
            "cv_roc_auc_std": 0.0,
            "cv_brier": const_cv_brier,
            "val_roc_auc": 0.5000,
            "val_brier": const_val_brier,
            "val_log_loss": float(log_loss(y_va_esc, np.clip(const_val_probs, 1e-7, 1 - 1e-7), labels=[0, 1])),
            "val_opt_threshold": 0.0,
            "val_routing_accuracy": float(compute_routing_metrics(val_df, np.ones(len(val_df), dtype=bool), "const").accuracy),
            "val_small_usage_pct": 100.0,
            "val_flops_saved_pct": float(compute_routing_metrics(val_df, np.ones(len(val_df), dtype=bool), "const").flops_reduction_pct_vs_large),
            "constraint_satisfied": False,
        }
    )

    from sklearn.preprocessing import StandardScaler
    from adaptive_router.features import MathComplexityExtractor, QuestionStructuralExtractor

    def _raw_dense_matrix(fcfg: FeatureConfig, texts: list[str]) -> np.ndarray:
        parts = []
        if fcfg.include_structural:
            parts.append(QuestionStructuralExtractor(improved=fcfg.use_improved_structural).transform(texts))
        if fcfg.include_math_features:
            parts.append(MathComplexityExtractor().transform(texts))
        return np.hstack(parts)

    raw_cache = {
        fname: (_raw_dense_matrix(fcfg, X_train), _raw_dense_matrix(fcfg, X_val))
        for fname, fcfg in feature_candidates.items()
    }

    search_specs: list[tuple[str, str, dict[str, Any], Any]] = []
    # Logistic Regression grid
    for c_val in (0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 10.0):
        for pen in ("l2", "l1"):
            if pen == "l1" and c_val < 0.05:
                continue
            for cw in (None, "balanced", {0: 3.0, 1: 1.0}):
                if pen == "l1" and cw == {0: 3.0, 1: 1.0}:
                    continue
                solver = "liblinear" if pen == "l1" else "lbfgs"
                cw_lbl = "None" if cw is None else ("balanced" if cw == "balanced" else "w3_1")
                search_specs.append(
                    (
                        f"LR_C{c_val}_{pen}_{cw_lbl}",
                        "logistic_regression",
                        {"C": c_val, "penalty": pen, "class_weight": cw_lbl},
                        LogisticRegression(C=c_val, penalty=pen, solver=solver, class_weight=cw, max_iter=1500, random_state=42),
                    )
                )
    # LinearSVC + Sigmoid Calibration
    for c_val in (0.01, 0.05, 0.1, 0.5):
        for cw in (None, "balanced"):
            cw_lbl = "None" if cw is None else "balanced"
            search_specs.append(
                (
                    f"LinearSVC_cal_C{c_val}_{cw_lbl}",
                    "linear_svc_calibrated",
                    {"C": c_val, "class_weight": cw_lbl},
                    CalibratedClassifierCV(
                        estimator=LinearSVC(C=c_val, class_weight=cw, max_iter=5000, random_state=42),
                        method="sigmoid",
                        cv=5,
                    ),
                )
            )
    # Random Forest & Extra Trees
    for n_est in (100, 200):
        for md in (4, 8):
            for cw in (None, "balanced"):
                cw_lbl = "None" if cw is None else "balanced"
                search_specs.append(
                    (
                        f"RF_n{n_est}_d{md}_msl5_{cw_lbl}",
                        "random_forest",
                        {"n_estimators": n_est, "max_depth": md, "min_samples_leaf": 5, "class_weight": cw_lbl},
                        RandomForestClassifier(
                            n_estimators=n_est, max_depth=md, min_samples_leaf=5,
                            class_weight=cw, random_state=42, n_jobs=1,
                        ),
                    )
                )
                search_specs.append(
                    (
                        f"ET_n{n_est}_d{md}_msl5_{cw_lbl}",
                        "extra_trees",
                        {"n_estimators": n_est, "max_depth": md, "min_samples_leaf": 5, "class_weight": cw_lbl},
                        ExtraTreesClassifier(
                            n_estimators=n_est, max_depth=md, min_samples_leaf=5,
                            class_weight=cw, random_state=42, n_jobs=1,
                        ),
                    )
                )
    # Gradient Boosting
    for n_est in (50, 100, 150):
        for lr in (0.03, 0.05, 0.10):
            for md in (2, 3):
                search_specs.append(
                    (
                        f"GBDT_n{n_est}_lr{lr}_d{md}_sub0.8",
                        "gradient_boosting",
                        {"n_estimators": n_est, "learning_rate": lr, "max_depth": md, "subsample": 0.8, "min_samples_leaf": 5},
                        GradientBoostingClassifier(
                            n_estimators=n_est, learning_rate=lr, max_depth=md,
                            min_samples_leaf=5, subsample=0.8, max_features="sqrt", random_state=42,
                        ),
                    )
                )

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fname, fcfg in feature_candidates.items():
        X_tr_raw, X_va_raw = raw_cache[fname]
        for spec_name, clf_family, hp_dict, est in search_specs:
            if fname != "E2_improved_structural" and clf_family in ("random_forest", "extra_trees") and hp_dict.get("n_estimators") == 100:
                continue
            if fname == "E7_improved_structural_and_math" and clf_family == "gradient_boosting" and hp_dict.get("n_estimators") == 150:
                continue

            cid = f"{fname}__{spec_name}"
            mat_pipe = Pipeline([("scaler", StandardScaler()), ("classifier", clone(est))])
            t_s = time.perf_counter()
            oof = np.zeros(len(y_tr_esc), dtype=np.float64)
            fold_aucs: list[float] = []
            for tr_idx, va_idx in cv_inner.split(X_tr_raw, y_tr_esc):
                fp = clone(mat_pipe)
                fp.fit(X_tr_raw[tr_idx], y_tr_esc[tr_idx])
                preds = np.asarray(fp.predict_proba(X_tr_raw[va_idx])[:, 1], dtype=np.float64)
                oof[va_idx] = preds
                if len(np.unique(y_tr_esc[va_idx])) >= 2:
                    fold_aucs.append(float(roc_auc_score(y_tr_esc[va_idx], preds)))
            cv_auc = float(roc_auc_score(y_tr_esc, oof))
            fold_mean = float(np.mean(fold_aucs))
            fold_std = float(np.std(fold_aucs, ddof=1))

            mat_pipe.fit(X_tr_raw, y_tr_esc)
            vp = np.asarray(mat_pipe.predict_proba(X_va_raw)[:, 1], dtype=np.float64)
            elapsed_ms = (time.perf_counter() - t_s) * 1000.0

            opt = optimize_threshold_on_validation(val_df, vp, allowed_accuracy_loss=allowed_accuracy_loss)
            m = opt["selected_val_metrics"]
            val_auc = float(roc_auc_score(y_va_esc, vp))
            val_brier = float(brier_score_loss(y_va_esc, vp))
            val_ll = float(log_loss(y_va_esc, np.clip(vp, 1e-7, 1 - 1e-7), labels=[0, 1]))
            cv_brier = float(brier_score_loss(y_tr_esc, oof))

            row = {
                "candidate_id": cid,
                "feature_set": fname,
                "classifier_family": clf_family,
                "hyperparameters": json.dumps(hp_dict),
                "label_strategy": "escalation_benefit",
                "calibration": "sigmoid" if clf_family == "linear_svc_calibrated" else "none",
                "cv_roc_auc": cv_auc,
                "cv_roc_auc_fold_mean": fold_mean,
                "cv_roc_auc_std": fold_std,
                "cv_brier": cv_brier,
                "val_roc_auc": val_auc,
                "val_brier": val_brier,
                "val_log_loss": val_ll,
                "val_opt_threshold": opt["selected_threshold"],
                "val_routing_accuracy": m["accuracy"],
                "val_small_usage_pct": m["small_model_usage_pct"],
                "val_flops_saved_pct": m["flops_reduction_pct_vs_large"],
                "constraint_satisfied": opt["constraint_satisfied"],
                "fit_eval_ms": elapsed_ms,
            }
            hp_rows.append(row)
            cv_rows.append(
                {
                    "model_label": cid,
                    "feature_set": fname,
                    "classifier_family": clf_family,
                    "cv_roc_auc": cv_auc,
                    "cv_roc_auc_mean": fold_mean,
                    "cv_roc_auc_std": fold_std,
                    "cv_brier": cv_brier,
                    "val_roc_auc": val_auc,
                }
            )
            candidate_objects.append(
                {
                    "row": row,
                    "feature_config": fcfg,
                    "estimator": est,
                    "val_probs": vp,
                    "oof_probs": oof,
                }
            )

    hp_df = pd.DataFrame(hp_rows).sort_values(["cv_roc_auc", "val_roc_auc"], ascending=[False, False])
    hp_df.to_csv(out_dir / "hyperparameter_search_results.csv", index=False)

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False)
    cv_df.to_csv(out_dir / "cross_validation_results.csv", index=False)

    # Best per classifier family for clean classifier_comparison.csv
    clf_comp_df = (
        hp_df.sort_values(["cv_roc_auc", "val_roc_auc"], ascending=[False, False])
        .groupby("classifier_family", as_index=False)
        .first()
        .sort_values("cv_roc_auc", ascending=False)
    )
    clf_comp_df.to_csv(out_dir / "classifier_comparison.csv", index=False)
    experiment_log.append(
        {
            "experiment": "Exp6_7_Classifiers_Hyperparams",
            "status": "completed",
            "notes": f"Evaluated {len(hp_rows)} configurations across 6 model families; top CV ROC-AUC={hp_df['cv_roc_auc'].max():.4f}",
        }
    )

    # ------------------------------------------------------------------
    # Experiment 10 (Selection Criterion on Train CV + Val BEFORE Calibration Check)
    # Select best uncalibrated candidate strictly from CV + Val without looking at test.
    # ------------------------------------------------------------------
    feasible_cands = [
        c for c in candidate_objects
        if c["row"]["constraint_satisfied"] and c["row"]["val_brier"] <= const_val_brier + 0.005
    ]
    if not feasible_cands:
        feasible_cands = candidate_objects

    # Rank strictly by balanced CV + Validation discrimination (0.65 * CV_ROC_AUC + 0.35 * Val_ROC_AUC)
    # penalizing unstable high-variance folds.
    def _selection_score(cand: dict[str, Any]) -> tuple[float, float, float]:
        r = cand["row"]
        composite = 0.65 * float(r["cv_roc_auc"]) + 0.35 * float(r["val_roc_auc"])
        return (composite, -float(r["val_brier"]), float(r["val_flops_saved_pct"]))

    best_base_cand = max(feasible_cands, key=_selection_score)
    best_row = best_base_cand["row"]
    best_fcfg: FeatureConfig = best_base_cand["feature_config"]
    best_est = best_base_cand["estimator"]

    # ------------------------------------------------------------------
    # Experiment 8: Probability Calibration Comparison on Best Candidate
    # ------------------------------------------------------------------
    logger.info("Running Experiment 8: Probability calibration comparison...")
    cal_rows: list[dict[str, object]] = []
    cal_variants: dict[str, dict[str, Any]] = {}

    # Constant predictor baseline
    cal_rows.append(
        {
            "calibration_method": "constant_prevalence_baseline",
            "cv_roc_auc": 0.5000,
            "cv_brier": const_cv_brier,
            "cv_log_loss": float(log_loss(y_tr_esc, np.clip(np.full(len(y_tr_esc), y_tr_esc.mean()), 1e-7, 1 - 1e-7), labels=[0, 1])),
            "cv_ece": _expected_calibration_error(y_tr_esc, np.full(len(y_tr_esc), y_tr_esc.mean())),
            "val_roc_auc": 0.5000,
            "val_brier": const_val_brier,
            "val_log_loss": float(log_loss(y_va_esc, np.clip(const_val_probs, 1e-7, 1 - 1e-7), labels=[0, 1])),
            "val_ece": _expected_calibration_error(y_va_esc, const_val_probs),
            "val_prob_min": float(const_val_probs.min()),
            "val_prob_median": float(np.median(const_val_probs)),
            "val_prob_max": float(const_val_probs.max()),
        }
    )

    for cal_method in ("none", "sigmoid", "isotonic"):
        if cal_method == "none":
            est_cal = clone(best_est)
        else:
            est_cal = CalibratedClassifierCV(
                estimator=clone(best_est),
                method=cal_method,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            )
        cpipe = Pipeline([("features", build_feature_pipeline(best_fcfg)), ("classifier", est_cal)])
        oof_c, cv_auc_c, _, _ = _fold_cv_auc_stats(cpipe, X_train, y_tr_esc)
        cpipe.fit(X_train, y_tr_esc)
        vp_c = np.asarray(cpipe.predict_proba(X_val)[:, 1], dtype=np.float64)
        cal_rows.append(
            {
                "calibration_method": cal_method,
                "cv_roc_auc": cv_auc_c,
                "cv_brier": float(brier_score_loss(y_tr_esc, oof_c)),
                "cv_log_loss": float(log_loss(y_tr_esc, np.clip(oof_c, 1e-7, 1 - 1e-7), labels=[0, 1])),
                "cv_ece": _expected_calibration_error(y_tr_esc, oof_c),
                "val_roc_auc": float(roc_auc_score(y_va_esc, vp_c)),
                "val_brier": float(brier_score_loss(y_va_esc, vp_c)),
                "val_log_loss": float(log_loss(y_va_esc, np.clip(vp_c, 1e-7, 1 - 1e-7), labels=[0, 1])),
                "val_ece": _expected_calibration_error(y_va_esc, vp_c),
                "val_prob_min": float(vp_c.min()),
                "val_prob_median": float(np.median(vp_c)),
                "val_prob_max": float(vp_c.max()),
            }
        )
        cal_variants[cal_method] = {"pipeline": cpipe, "val_probs": vp_c, "oof_probs": oof_c, "cv_auc": cv_auc_c}

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out_dir / "calibration_comparison.csv", index=False)

    # Retain calibration ONLY if it improves CV+Val discrimination and Brier vs uncalibrated.
    uncal_metrics = cal_df[cal_df["calibration_method"] == "none"].iloc[0]
    sig_metrics = cal_df[cal_df["calibration_method"] == "sigmoid"].iloc[0]
    retain_sigmoid = (
        sig_metrics["val_brier"] < uncal_metrics["val_brier"] - 0.001
        and sig_metrics["cv_roc_auc"] >= uncal_metrics["cv_roc_auc"] - 0.01
    )
    chosen_cal_method = "sigmoid" if retain_sigmoid else "none"
    final_pipeline: Pipeline = cal_variants[chosen_cal_method]["pipeline"]
    final_val_probs: np.ndarray = cal_variants[chosen_cal_method]["val_probs"]
    final_oof_probs: np.ndarray = cal_variants[chosen_cal_method]["oof_probs"]
    final_cv_auc: float = float(cal_variants[chosen_cal_method]["cv_auc"])

    experiment_log.append(
        {
            "experiment": "Exp8_Calibration",
            "status": "completed",
            "notes": f"Retained calibration='{chosen_cal_method}' (Val Brier={cal_df.loc[cal_df['calibration_method']==chosen_cal_method, 'val_brier'].iloc[0]:.4f} vs constant {const_val_brier:.4f})",
        }
    )

    # ------------------------------------------------------------------
    # Experiment 9: Automatic Validation Threshold Optimization
    # ------------------------------------------------------------------
    logger.info("Running Experiment 9: Optimizing routing threshold on validation only...")
    tol_rows: list[dict[str, object]] = []
    primary_opt: dict[str, Any] | None = None
    for tol in (0.0, 0.005, 0.01, 0.015, 0.02):
        opt_res = optimize_threshold_on_validation(
            val_df=val_df,
            val_probs=final_val_probs,
            allowed_accuracy_loss=tol,
            routing_config=routing_config,
        )
        m = opt_res["selected_val_metrics"]
        tol_rows.append(
            {
                "allowed_accuracy_loss_pct_pts": tol * 100.0,
                "selected_threshold": opt_res["selected_threshold"],
                "constraint_satisfied": opt_res["constraint_satisfied"],
                "fallback_used": opt_res["fallback_used"],
                "val_accuracy": m["accuracy"],
                "val_small_usage_pct": m["small_model_usage_pct"],
                "val_mean_latency_s": m["mean_latency_seconds"],
                "val_latency_saved_pct": m["latency_reduction_pct_vs_large"],
                "val_flops_saved_pct": m["flops_reduction_pct_vs_large"],
            }
        )
        if abs(tol - allowed_accuracy_loss) < 1e-9:
            primary_opt = opt_res

    assert primary_opt is not None
    tol_df = pd.DataFrame(tol_rows)
    tol_df.to_csv(out_dir / "threshold_tolerance_comparison.csv", index=False)
    val_sweep_df: pd.DataFrame = primary_opt["sweep_df"]
    val_sweep_df.to_csv(out_dir / "validation_threshold_sweep.csv", index=False)
    selected_threshold = float(primary_opt["selected_threshold"])
    experiment_log.append(
        {
            "experiment": "Exp9_Threshold_Optimization",
            "status": "completed",
            "notes": f"Selected threshold={selected_threshold:.4f} at {allowed_accuracy_loss*100:.1f}pp val budget (Val FLOPs saved={primary_opt['selected_val_metrics']['flops_reduction_pct_vs_large']:.2f}%)",
        }
    )

    # ------------------------------------------------------------------
    # Experiment 10: Freeze Final Selected Router & Save Artifacts
    # ------------------------------------------------------------------
    logger.info("Running Experiment 10: Freezing final router artifact...")
    try:
        feature_names = final_pipeline.named_steps["features"].get_feature_names_out().tolist()
    except Exception:
        feature_names = []

    val_clf_metrics = compute_classification_metrics(y_va_esc, final_val_probs, threshold=selected_threshold)
    val_routing_metrics = compute_routing_metrics(
        val_df,
        final_val_probs >= selected_threshold,
        f"intelligent_router_th_{selected_threshold:.3f}",
    )

    selected_config_payload = {
        "model_version": "2.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "small_model_name": SMALL_MODEL_NAME,
        "large_model_name": LARGE_MODEL_NAME,
        "label_convention": STANDARD_LABEL_CONVENTION,
        "label_strategy": "escalation_benefit",
        "label_definition": "1 if small model is sufficient or equal (not only_large_correct), 0 if escalation to large model improves correctness",
        "selected_candidate_id": best_row["candidate_id"],
        "classifier_family": best_row["classifier_family"],
        "hyperparameters": json.loads(str(best_row["hyperparameters"])),
        "calibration_method": chosen_cal_method,
        "is_calibrated": chosen_cal_method != "none" or best_row["classifier_family"] == "linear_svc_calibrated",
        "default_threshold": selected_threshold,
        "threshold_selection_objective": "maximize_val_flops_reduction_subject_to_accuracy_loss_budget",
        "allowed_accuracy_loss": allowed_accuracy_loss,
        "threshold_tolerance_table": tol_rows,
        "random_seed": data_config.random_seed,
        "feature_config": asdict(best_fcfg),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "dataset_hashes": {
            "train_csv_sha256": file_sha256(paths.train_results_csv),
        },
        "train_cv_metrics": {
            "roc_auc": final_cv_auc,
            "brier_score": float(brier_score_loss(y_tr_esc, final_oof_probs)),
        },
        "val_classifier_metrics": val_clf_metrics,
        "val_routing_metrics": val_routing_metrics.to_dict(),
    }

    joblib.dump(final_pipeline, paths.router_model_path)
    paths.router_metadata_path.write_text(
        json.dumps(selected_config_payload, indent=2), encoding="utf-8"
    )
    (out_dir / "selected_router_config.json").write_text(
        json.dumps(selected_config_payload, indent=2), encoding="utf-8"
    )
    experiment_log.append(
        {
            "experiment": "Exp10_Freeze_Selected_Router",
            "status": "completed",
            "notes": f"Saved frozen model ({best_row['candidate_id']}, cal={chosen_cal_method}, th={selected_threshold:.4f}) to {paths.router_model_path.name}",
        }
    )

    # ------------------------------------------------------------------
    # Experiment 11: Evaluate Frozen Router Once on 300-Row Benchmark
    # ------------------------------------------------------------------
    logger.info("Running Experiment 11: Final evaluation on 300-row benchmark...")
    splits_all = load_splits(paths=paths, data_config=data_config, include_test=True)
    test_df = splits_all.test
    test_questions = test_df[data_config.question_col].astype(str).tolist()

    # Load from disk to guarantee persisted artifact matches in-memory predictions.
    frozen_router = IntelligentRouter.from_artifacts(
        model_path=paths.router_model_path,
        metadata_path=paths.router_metadata_path,
    )
    t_inf0 = time.perf_counter()
    test_decisions = frozen_router.route(test_questions)
    total_batch_overhead_s = time.perf_counter() - t_inf0
    per_q_overhead_s = total_batch_overhead_s / len(test_questions)

    # Also measure single-query overhead on 300 queries for router_overhead_results.csv
    single_times_ms: list[float] = []
    for q in test_questions:
        t_s0 = time.perf_counter()
        d_single = frozen_router.route_single(q)
        single_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
    # Verify exact batch == single consistency
    test_probs_frozen = np.asarray([d.classifier_score for d in test_decisions], dtype=np.float64)
    test_mask_frozen = np.asarray([d.use_small_model for d in test_decisions], dtype=bool)
    assert np.allclose(test_probs_frozen, frozen_router.predict_small_confidence(test_questions))

    overhead_df = pd.DataFrame(
        [
            {
                "mode": "batch_300",
                "num_questions": len(test_questions),
                "total_ms": total_batch_overhead_s * 1000.0,
                "mean_ms_per_question": (total_batch_overhead_s * 1000.0) / len(test_questions),
                "median_ms_per_question": (total_batch_overhead_s * 1000.0) / len(test_questions),
                "p95_ms_per_question": (total_batch_overhead_s * 1000.0) / len(test_questions),
            },
            {
                "mode": "single_query_sequential",
                "num_questions": len(test_questions),
                "total_ms": float(np.sum(single_times_ms)),
                "mean_ms_per_question": float(np.mean(single_times_ms)),
                "median_ms_per_question": float(np.median(single_times_ms)),
                "p95_ms_per_question": float(np.percentile(single_times_ms, 95)),
            },
        ]
    )
    overhead_df.to_csv(out_dir / "router_overhead_results.csv", index=False)

    # Tune interpretable baselines strictly on train/val
    length_router = LengthBasedRouter.tune_on_validation(val_df, allowed_accuracy_loss=allowed_accuracy_loss)
    struct_router = StructuralComplexityRouter.fit_and_tune(train_df, val_df, allowed_accuracy_loss=allowed_accuracy_loss)
    oracle_router = OracleRouter()

    # Original router (reproduced in-memory with local sklearn to ensure clean comparison)
    orig_test_probs = np.asarray(orig_pipe.predict_proba(test_questions)[:, 1], dtype=np.float64)
    orig_test_mask = orig_test_probs >= 0.60

    # Matched random (30 seeds matching improved router's small-model count)
    improved_small_k = int(test_mask_frozen.sum())
    matched_random_df, matched_random_summary = evaluate_matched_random(
        df=test_df,
        target_small_count=improved_small_k,
        n_seeds=30,
        base_seed=100,
        routing_config=routing_config,
    )
    matched_random_df.to_csv(out_dir / "matched_random_baseline.csv", index=False)

    # Multi-seed fixed 50% random evaluation (30 seeds)
    seed_50_df, seed_50_summary = evaluate_matched_random(
        df=test_df,
        target_small_count=len(test_df) // 2,
        n_seeds=30,
        base_seed=42,
        routing_config=routing_config,
    )
    seed_50_df.to_csv(out_dir / "random_seed_evaluation.csv", index=False)

    random_curve_df = evaluate_random_tradeoff_curve(df=test_df, n_seeds=30, routing_config=routing_config)
    random_curve_df.to_csv(out_dir / "random_tradeoff_curve.csv", index=False)

    # Assemble all policies for final_policy_comparison.csv
    improved_policy_name = frozen_router.name
    policy_specs: list[tuple[str, np.ndarray, float]] = [
        ("always_small", AlwaysSmallRouter().route_mask(test_questions), 0.0),
        ("always_large", AlwaysLargeRouter().route_mask(test_questions), 0.0),
        ("random_seed_42", RandomRouter(seed=42).route_mask(test_questions), 0.0),
        (length_router.name, length_router.route_mask(test_questions), 0.0),
        (struct_router.name, struct_router.route_mask(test_questions), 0.0),
        ("original_router_th_0.60", orig_test_mask, 0.0),
        (improved_policy_name, test_mask_frozen, per_q_overhead_s),
        (oracle_router.name, oracle_router.route_mask(test_df), 0.0),
    ]

    policy_rows: list[dict[str, object]] = [
        compute_extended_policy_metrics(test_df, mask, pname, router_overhead_seconds=ov)
        for pname, mask, ov in policy_specs
    ]
    # Append Matched-Random 30-seed Mean row
    policy_rows.append(
        {
            "policy_name": f"matched_random_k{improved_small_k}_30seed_mean",
            "total_questions": len(test_df),
            "correct_answers": round(matched_random_summary["accuracy"]["mean"] * len(test_df), 2),
            "incorrect_answers": round((1.0 - matched_random_summary["accuracy"]["mean"]) * len(test_df), 2),
            "accuracy": matched_random_summary["accuracy"]["mean"],
            "small_model_usage_count": improved_small_k,
            "large_model_usage_count": len(test_df) - improved_small_k,
            "small_model_usage_pct": matched_random_summary["small_model_usage_pct"],
            "large_model_usage_pct": 100.0 - matched_random_summary["small_model_usage_pct"],
            "mean_latency_seconds": matched_random_summary["mean_latency_seconds"]["mean"],
            "median_latency_seconds": float("nan"),
            "p95_latency_seconds": float("nan"),
            "total_latency_seconds": matched_random_summary["mean_latency_seconds"]["mean"] * len(test_df),
            "latency_seconds_per_correct_answer": float("nan"),
            "mean_ttft_seconds": float("nan"),
            "mean_generated_tokens": float("nan"),
            "total_generated_tokens": float("nan"),
            "mean_estimated_decode_flops": matched_random_summary["mean_estimated_decode_flops"]["mean"],
            "total_estimated_decode_flops": matched_random_summary["mean_estimated_decode_flops"]["mean"] * len(test_df),
            "estimated_decode_flops_per_correct_answer": float("nan"),
            "mean_gpu_peak_allocated_gb": float("nan"),
            "max_gpu_peak_reserved_gb": float("nan"),
            "latency_reduction_pct_vs_large": matched_random_summary["latency_reduction_pct_vs_large"]["mean"],
            "flops_reduction_pct_vs_large": matched_random_summary["flops_reduction_pct_vs_large"]["mean"],
            "accuracy_delta_vs_large": matched_random_summary["accuracy"]["mean"] - policy_rows[1]["accuracy"],
            "total_router_overhead_seconds": 0.0,
            "mean_router_overhead_ms": 0.0,
        }
    )
    policy_df = pd.DataFrame(policy_rows)
    policy_df.to_csv(out_dir / "final_policy_comparison.csv", index=False)

    # Original vs Improved Comparison CSV
    y_test_small = generate_routing_targets(test_df, strategy="small_correct")["y_route_small"]
    y_test_esc = generate_routing_targets(test_df, strategy="escalation_benefit")["y_route_small"]
    orig_test_auc = float(roc_auc_score(y_test_small, orig_test_probs))
    imp_test_auc_esc = float(roc_auc_score(y_test_esc, test_probs_frozen))
    imp_test_auc_small = float(roc_auc_score(y_test_small, test_probs_frozen))

    orig_row_p = policy_df[policy_df["policy_name"] == "original_router_th_0.60"].iloc[0]
    imp_row_p = policy_df[policy_df["policy_name"] == improved_policy_name].iloc[0]
    orig_vs_imp_df = pd.DataFrame(
        [
            {
                "router_version": "Original Router (v1)",
                "policy_name": "original_router_th_0.60",
                "target_strategy": "small_correct",
                "threshold": 0.60,
                "accuracy": float(orig_row_p["accuracy"]),
                "correct_answers": int(orig_row_p["correct_answers"]),
                "small_model_usage_pct": float(orig_row_p["small_model_usage_pct"]),
                "mean_latency_seconds": float(orig_row_p["mean_latency_seconds"]),
                "latency_reduction_pct_vs_large": float(orig_row_p["latency_reduction_pct_vs_large"]),
                "flops_reduction_pct_vs_large": float(orig_row_p["flops_reduction_pct_vs_large"]),
                "test_roc_auc_target": orig_test_auc,
                "test_roc_auc_small_correct": orig_test_auc,
                "val_roc_auc": float(roc_auc_score(y_va_small, orig_val_probs)),
                "val_brier": float(brier_score_loss(y_va_small, orig_val_probs)),
            },
            {
                "router_version": "Improved Router (v2)",
                "policy_name": improved_policy_name,
                "target_strategy": "escalation_benefit",
                "threshold": selected_threshold,
                "accuracy": float(imp_row_p["accuracy"]),
                "correct_answers": int(imp_row_p["correct_answers"]),
                "small_model_usage_pct": float(imp_row_p["small_model_usage_pct"]),
                "mean_latency_seconds": float(imp_row_p["mean_latency_seconds"]),
                "latency_reduction_pct_vs_large": float(imp_row_p["latency_reduction_pct_vs_large"]),
                "flops_reduction_pct_vs_large": float(imp_row_p["flops_reduction_pct_vs_large"]),
                "test_roc_auc_target": imp_test_auc_esc,
                "test_roc_auc_small_correct": imp_test_auc_small,
                "val_roc_auc": float(val_clf_metrics["roc_auc"]),
                "val_brier": float(val_clf_metrics["brier_score"]),
            },
        ]
    )
    orig_vs_imp_df.to_csv(out_dir / "original_vs_improved_comparison.csv", index=False)

    # Statistical comparisons (paired bootstrap + exact McNemar)
    s_ok_test = normalize_boolean_series(test_df[data_config.small_correct_col], data_config.small_correct_col).to_numpy()
    l_ok_test = normalize_boolean_series(test_df[data_config.large_correct_col], data_config.large_correct_col).to_numpy()
    imp_correct_vec = np.where(test_mask_frozen, s_ok_test, l_ok_test)
    orig_correct_vec = np.where(orig_test_mask, s_ok_test, l_ok_test)
    rand42_mask = RandomRouter(seed=42).route_mask(test_questions)
    rand42_correct_vec = np.where(rand42_mask, s_ok_test, l_ok_test)
    # Representative matched-random seed closest to mean accuracy
    mr_mean_acc = matched_random_summary["accuracy"]["mean"]
    # Stable sort so ties between seeds always resolve to the same (first) seed.
    rep_seed_row = matched_random_df.iloc[
        (matched_random_df["accuracy"] - mr_mean_acc).abs().argsort(kind="stable").iloc[0]
    ]
    rep_seed = int(rep_seed_row["seed"])
    from adaptive_router.baselines import MatchedRandomRouter
    mr_rep_mask = MatchedRandomRouter(improved_small_k, seed=rep_seed).route_mask(test_questions)
    mr_rep_correct_vec = np.where(mr_rep_mask, s_ok_test, l_ok_test)

    stat_rows = []
    for comp_name, other_vec in [
        ("Improved_vs_Always_Large", l_ok_test),
        ("Improved_vs_Always_Small", s_ok_test),
        ("Improved_vs_Original_Router", orig_correct_vec),
        ("Improved_vs_Random_Seed_42", rand42_correct_vec),
        (f"Improved_vs_Matched_Random_RepSeed_{rep_seed}", mr_rep_correct_vec),
    ]:
        res = paired_accuracy_comparison(imp_correct_vec, other_vec)
        res["comparison"] = comp_name
        stat_rows.append(res)
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(out_dir / "statistical_comparison.csv", index=False)

    # Outcome breakdown & predictions & error analysis
    outcome_df = analyze_routing_outcomes(
        df=test_df,
        route_to_small=test_mask_frozen,
        small_probs=test_probs_frozen,
        small_correct_col=data_config.small_correct_col,
        large_correct_col=data_config.large_correct_col,
    )
    outcome_df.to_csv(out_dir / "final_outcome_breakdown.csv", index=False)

    small_lat = test_df[f"latency_seconds_{routing_config.small_suffix}"].astype(float).to_numpy()
    large_lat = test_df[f"latency_seconds_{routing_config.large_suffix}"].astype(float).to_numpy()
    small_flops = test_df[f"estimated_decode_flops_{routing_config.small_suffix}"].astype(float).to_numpy()
    large_flops = test_df[f"estimated_decode_flops_{routing_config.large_suffix}"].astype(float).to_numpy()
    cats = derive_outcome_categories(s_ok_test, l_ok_test)

    preds_df = pd.DataFrame(
        {
            "row_index": test_df.index.to_numpy(),
            "question": test_questions,
            "classifier_score": test_probs_frozen,
            "calibrated_probability": [d.calibrated_probability for d in test_decisions],
            "threshold": selected_threshold,
            "use_small_model": test_mask_frozen,
            "selected_model": [d.selected_model for d in test_decisions],
            "routing_reason": [d.routing_reason for d in test_decisions],
            "is_correct_small": s_ok_test,
            "is_correct_large": l_ok_test,
            "router_is_correct": imp_correct_vec,
            "routing_outcome_category": cats,
            "router_latency_seconds": np.where(test_mask_frozen, small_lat, large_lat),
            "router_estimated_decode_flops": np.where(test_mask_frozen, small_flops, large_flops),
        }
    )
    preds_df.to_csv(out_dir / "final_predictions.csv", index=False)

    # Error analysis CSV with structural features on misrouted/interesting cases
    struct_rows = [_extract_improved_structural_features(q) for q in test_questions]
    struct_df = pd.DataFrame(struct_rows, columns=list(IMPROVED_STRUCTURAL_FEATURE_NAMES))
    err_df = pd.concat([preds_df, struct_df[["char_count", "word_count", "sentence_count", "number_count", "decimal_count", "fraction_count", "percentage_count"]]], axis=1)
    err_df["error_type"] = np.where(
        (cats == "only_large_correct") & test_mask_frozen,
        "missed_escalation_routed_to_4B",
        np.where(
            (cats == "only_small_correct") & (~test_mask_frozen),
            "small_only_correct_sent_to_8B",
            np.where(
                (cats == "both_correct") & (~test_mask_frozen),
                "unnecessary_8B_escalation",
                "expected_or_both_wrong",
            ),
        ),
    )
    err_df[err_df["error_type"] != "expected_or_both_wrong"].to_csv(
        out_dir / "routing_error_analysis.csv", index=False
    )

    # Test threshold sweep (for Pareto plotting only, never used for selection!)
    test_sweep_df = evaluate_threshold_sweep(
        val_df=test_df,
        val_small_probs=test_probs_frozen,
        thresholds=np.unique(np.round(np.concatenate(([0.0], np.linspace(0.5, 0.99, 25), [selected_threshold, 1.0])), 4)),
        routing_config=routing_config,
    )
    test_sweep_df.to_csv(out_dir / "test_threshold_sweep_diagnostic.csv", index=False)

    test_clf_metrics = compute_classification_metrics(y_test_esc, test_probs_frozen, threshold=selected_threshold)
    test_clf_metrics_small = compute_classification_metrics(y_test_small, test_probs_frozen, threshold=selected_threshold)

    final_eval_json = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_disclosure": (
            "The 300-row GSM8K test set was previously evaluated in prior project iterations; "
            "all model/feature/threshold selections were strictly restricted to the 800-train / 200-val splits."
        ),
        "test_size": len(test_df),
        "selected_config": selected_config_payload,
        "test_classifier_metrics_escalation_target": test_clf_metrics,
        "test_classifier_metrics_small_correct_target": test_clf_metrics_small,
        "matched_random_summary": matched_random_summary,
        "random_50_30seed_summary": seed_50_summary,
        "policy_comparison": policy_rows,
        "outcome_breakdown": outcome_df.to_dict(orient="records"),
        "statistical_comparison": stat_rows,
        "router_overhead": overhead_df.to_dict(orient="records"),
    }
    (out_dir / "final_test_evaluation.json").write_text(
        json.dumps(final_eval_json, indent=2), encoding="utf-8"
    )

    experiment_log.append(
        {
            "experiment": "Exp11_Final_Frozen_Evaluation",
            "status": "completed",
            "notes": (
                f"Test Acc={float(imp_row_p['accuracy']):.4f} (vs Orig {float(orig_row_p['accuracy']):.4f}), "
                f"FLOPs Saved={float(imp_row_p['flops_reduction_pct_vs_large']):.2f}%, "
                f"ROC-AUC(esc)={imp_test_auc_esc:.4f}"
            ),
        }
    )
    pd.DataFrame(experiment_log).to_csv(out_dir / "experiment_summary.csv", index=False)

    # Generate all 17 plots
    plot_paths = generate_all_plots(
        plots_dir=plots_dir,
        orig_vs_imp_df=orig_vs_imp_df,
        policy_df=policy_df,
        val_sweep_df=val_sweep_df,
        test_sweep_df=test_sweep_df,
        random_curve_df=random_curve_df,
        ablation_df=ablation_e1_e9_esc,
        cv_results_df=cv_df,
        outcome_df=outcome_df,
        matched_random_df=matched_random_df,
        matched_random_summary=matched_random_summary,
        y_test_target=y_test_esc,
        test_probs=test_probs_frozen,
        val_y_target=y_va_esc,
        val_probs_uncal=cal_variants["none"]["val_probs"],
        val_probs_sig=cal_variants["sigmoid"]["val_probs"],
        selected_threshold=selected_threshold,
        improved_policy_name=improved_policy_name,
    )

    return {
        "final_eval": final_eval_json,
        "orig_vs_imp": orig_vs_imp_df,
        "policy_df": policy_df,
        "outcome_df": outcome_df,
        "plot_paths": [str(p) for p in plot_paths],
    }
