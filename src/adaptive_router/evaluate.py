"""Step 6: Final held-out test evaluation, outcome-category analysis, and Pareto plots."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from adaptive_router.baselines import evaluate_baselines
from adaptive_router.config import (
    LARGE_MODEL_NAME,
    SMALL_MODEL_NAME,
    DataConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.data import (
    derive_outcome_categories,
    generate_routing_labels,
    load_splits,
    normalize_boolean_series,
)
from adaptive_router.metrics import (
    RoutingMetrics,
    compute_routing_metrics,
    results_to_dataframe,
)
from adaptive_router.router import IntelligentRouter
from adaptive_router.train_router import evaluate_threshold_sweep

logger = logging.getLogger(__name__)

CANONICAL_OUTCOME_CATEGORIES: tuple[str, ...] = (
    "both_correct",
    "only_large_correct",
    "only_small_correct",
    "both_wrong",
)


@dataclass(frozen=True)
class Step6EvaluationResult:
    """Paths and summary metrics produced by Step 6 held-out test evaluation."""

    comparison_csv_path: Path
    evaluation_json_path: Path
    outcome_breakdown_csv_path: Path
    predictions_csv_path: Path
    threshold_sweep_csv_path: Path
    pareto_plot_path: Optional[Path]
    test_size: int
    threshold: float
    test_classifier_metrics: dict[str, float]
    policy_metrics: list[dict[str, object]]
    outcome_breakdown: list[dict[str, object]]


def _derive_outcome_category(
    df: pd.DataFrame,
    small_correct_col: str,
    large_correct_col: str,
) -> pd.Series:
    """Return routing_outcome_category column or derive it from model correctness."""
    if "routing_outcome_category" in df.columns:
        return df["routing_outcome_category"].astype(str)

    small_ok = normalize_boolean_series(df[small_correct_col], small_correct_col).to_numpy()
    large_ok = normalize_boolean_series(df[large_correct_col], large_correct_col).to_numpy()
    categories = derive_outcome_categories(small_ok, large_ok)
    return pd.Series(categories, index=df.index, dtype="object")


def _compute_classifier_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute discrimination and calibration metrics for routing target."""
    has_both_classes = len(np.unique(y_true)) >= 2
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true, probs)) if has_both_classes else float("nan")
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": float(brier_score_loss(y_true, clipped)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "prob_min": float(probs.min()),
        "prob_median": float(np.median(probs)),
        "prob_max": float(probs.max()),
        "positive_rate": float(y_true.mean()),
    }


def analyze_routing_outcomes(
    df: pd.DataFrame,
    route_to_small: np.ndarray,
    small_probs: np.ndarray,
    small_correct_col: str = "is_correct_qwen3_4b",
    large_correct_col: str = "is_correct_qwen3_8b",
    small_suffix: str = SMALL_MODEL_NAME.split("-")[-1].lower(),
    large_suffix: str = LARGE_MODEL_NAME.split("-")[-1].lower(),
) -> pd.DataFrame:
    """Break down router decisions, answer correctness, and cost across routing_outcome_category."""
    categories = _derive_outcome_category(df, small_correct_col, large_correct_col)
    small_ok = normalize_boolean_series(df[small_correct_col], small_correct_col).to_numpy()
    large_ok = normalize_boolean_series(df[large_correct_col], large_correct_col).to_numpy()
    router_ok = np.where(route_to_small, small_ok, large_ok)
    # Oracle optimal decision: small if small_ok or both_wrong; large iff only_large_correct.
    oracle_small = small_ok | (~large_ok)
    optimal_decision = route_to_small == oracle_small

    has_lat = "latency_seconds_qwen3_4b" in df.columns and "latency_seconds_qwen3_8b" in df.columns
    has_flops = (
        "estimated_decode_flops_qwen3_4b" in df.columns
        and "estimated_decode_flops_qwen3_8b" in df.columns
    )
    if has_lat:
        lat_arr = np.where(
            route_to_small,
            df["latency_seconds_qwen3_4b"].astype(float).to_numpy(),
            df["latency_seconds_qwen3_8b"].astype(float).to_numpy(),
        )
    if has_flops:
        flops_arr = np.where(
            route_to_small,
            df["estimated_decode_flops_qwen3_4b"].astype(float).to_numpy(),
            df["estimated_decode_flops_qwen3_8b"].astype(float).to_numpy(),
        )

    total = len(df)
    present_cats = list(dict.fromkeys(categories.tolist()))
    ordered_cats = [c for c in CANONICAL_OUTCOME_CATEGORIES if c in present_cats]
    ordered_cats.extend(c for c in present_cats if c not in ordered_cats)

    rows: list[dict[str, object]] = []
    for cat in ordered_cats:
        idx = (categories == cat).to_numpy()
        count = int(idx.sum())
        small_routed = int(route_to_small[idx].sum())
        large_routed = int(count - small_routed)
        cat_probs = small_probs[idx]
        cat_correct = int(router_ok[idx].sum())
        cat_opt = int(optimal_decision[idx].sum())
        row: dict[str, object] = {
            "routing_outcome_category": cat,
            "count": count,
            "pct_of_test": float(100.0 * count / total) if total > 0 else 0.0,
            "routed_to_small_count": small_routed,
            "routed_to_large_count": large_routed,
            "routed_to_small_pct": float(100.0 * small_routed / count) if count > 0 else 0.0,
            "routed_to_large_pct": float(100.0 * large_routed / count) if count > 0 else 0.0,
            "mean_small_confidence": float(cat_probs.mean()),
            "min_small_confidence": float(cat_probs.min()),
            "max_small_confidence": float(cat_probs.max()),
            "router_correct_count": cat_correct,
            "router_incorrect_count": int(count - cat_correct),
            "router_accuracy_in_category": float(cat_correct / count) if count > 0 else 0.0,
            "optimal_routing_decisions": cat_opt,
            "suboptimal_routing_decisions": int(count - cat_opt),
            "optimal_routing_rate": float(cat_opt / count) if count > 0 else 0.0,
        }
        if has_lat:
            row["mean_latency_seconds"] = float(lat_arr[idx].mean())
        if has_flops:
            row["mean_estimated_decode_flops"] = float(flops_arr[idx].mean())
        rows.append(row)

    return pd.DataFrame(rows)


def _build_predictions_dataframe(
    test_df: pd.DataFrame,
    route_to_small: np.ndarray,
    small_probs: np.ndarray,
    router: IntelligentRouter,
    data_config: DataConfig,
    routing_config: RoutingConfig,
) -> pd.DataFrame:
    """Create a per-question audit DataFrame of test routing decisions and outcomes."""
    small_ok = normalize_boolean_series(
        test_df[data_config.small_correct_col], data_config.small_correct_col
    ).to_numpy()
    large_ok = normalize_boolean_series(
        test_df[data_config.large_correct_col], data_config.large_correct_col
    ).to_numpy()
    small_lat = test_df[f"latency_seconds_{routing_config.small_suffix}"].astype(float).to_numpy()
    large_lat = test_df[f"latency_seconds_{routing_config.large_suffix}"].astype(float).to_numpy()
    small_flops = (
        test_df[f"estimated_decode_flops_{routing_config.small_suffix}"].astype(float).to_numpy()
    )
    large_flops = (
        test_df[f"estimated_decode_flops_{routing_config.large_suffix}"].astype(float).to_numpy()
    )

    categories = _derive_outcome_category(
        test_df, data_config.small_correct_col, data_config.large_correct_col
    )
    selected_models = [
        router.small_model_name if use_small else router.large_model_name
        for use_small in route_to_small
    ]

    out = pd.DataFrame(
        {
            "row_index": test_df.index.to_numpy(),
            "question": test_df[data_config.question_col].astype(str).to_numpy(),
            "small_model_confidence": small_probs,
            "threshold": router.threshold,
            "use_small_model": route_to_small,
            "selected_model": selected_models,
            "is_correct_small": small_ok,
            "is_correct_large": large_ok,
            "router_is_correct": np.where(route_to_small, small_ok, large_ok),
            "routing_outcome_category": categories.to_numpy(),
            "router_latency_seconds": np.where(route_to_small, small_lat, large_lat),
            "router_estimated_decode_flops": np.where(route_to_small, small_flops, large_flops),
        }
    )
    if "_row_id" in test_df.columns:
        out.insert(1, "_row_id", test_df["_row_id"].to_numpy())
    return out


def plot_pareto_tradeoffs(
    comparison_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    router_policy_name: str,
    output_path: Path,
) -> Path:
    """Generate side-by-side Accuracy vs. Latency and Accuracy vs. Decode FLOPs Pareto plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

    sweep_lat = sweep_df["mean_latency_seconds"].to_numpy(dtype=float)
    sweep_flops_t = sweep_df["mean_estimated_decode_flops"].to_numpy(dtype=float) / 1e12
    sweep_acc = sweep_df["accuracy"].to_numpy(dtype=float) * 100.0

    panels = [
        (axes[0], sweep_lat, "mean_latency_seconds", 1.0, "Mean Latency per Question (s)"),
        (
            axes[1],
            sweep_flops_t,
            "mean_estimated_decode_flops",
            1e-12,
            "Mean Estimated Decode FLOPs (TFLOPs)",
        ),
    ]

    style_map = {
        "always_small": ("o", "#2ca02c", "Always-Small (Qwen3-4B)"),
        "always_large": ("s", "#d62728", "Always-Large (Qwen3-8B)"),
    }

    for ax, sweep_x, col_name, scale, xlabel in panels:
        ax.plot(
            sweep_x,
            sweep_acc,
            linestyle="--",
            linewidth=1.6,
            color="#1f77b4",
            alpha=0.8,
            label="Intelligent Router (threshold sweep)",
            zorder=2,
        )

        for _, row in comparison_df.iterrows():
            policy = str(row["policy_name"])
            x_val = float(row[col_name]) * scale
            y_val = float(row["accuracy"]) * 100.0

            if policy == router_policy_name:
                marker, color, label = "*", "#ff7f0e", f"Intelligent Router (th={policy.split('_')[-1]})"
                size = 210
                zorder = 5
            elif policy in style_map:
                marker, color, label = style_map[policy]
                size = 95
                zorder = 4
            else:
                marker, color, label = "^", "#9467bd", f"Random ({policy.replace('random_', '')})"
                size = 95
                zorder = 3

            ax.scatter([x_val], [y_val], marker=marker, s=size, color=color, label=label, zorder=zorder)
            ax.annotate(
                f"{y_val:.1f}%",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
            )

        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Accuracy (%)", fontsize=10.5)
    axes[0].set_title("Accuracy vs. Latency Tradeoff", fontsize=11.5)
    axes[1].set_title("Accuracy vs. Decode Compute Tradeoff", fontsize=11.5)
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle("Step 6 Held-Out GSM8K Test Set: Baselines vs. Intelligent Router", fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_held_out_test(
    paths: ProjectPaths = ProjectPaths(),
    data_config: DataConfig = DataConfig(),
    routing_config: RoutingConfig = RoutingConfig(),
    training_config: RouterTrainingConfig = RouterTrainingConfig(),
    threshold: Optional[float] = None,
    generate_plot: bool = True,
) -> Step6EvaluationResult:
    """Run final Step 6 evaluation on the untouched held-out test dataset."""
    paths.ensure_output_dirs()

    splits = load_splits(paths=paths, data_config=data_config, include_test=True)
    if splits.test is None:
        raise RuntimeError("Held-out test split failed to load with include_test=True.")
    test_df = splits.test

    router = IntelligentRouter.from_artifacts(
        model_path=paths.router_model_path,
        metadata_path=paths.router_metadata_path,
        threshold=threshold,
    )

    logger.info(
        "Evaluating Step 6 on held-out test split (%d rows, threshold=%.3f)",
        len(test_df),
        router.threshold,
    )

    _, baseline_metrics = evaluate_baselines(
        df=test_df,
        routing_config=routing_config,
        question_col=data_config.question_col,
    )

    test_questions = test_df[data_config.question_col].astype(str).tolist()
    y_test = generate_routing_labels(test_df, small_correct_col=data_config.small_correct_col)
    test_probs = router.predict_small_confidence(test_questions)
    router_mask = test_probs >= router.threshold

    classifier_metrics = _compute_classifier_metrics(y_true=y_test, probs=test_probs)
    logger.info(
        "Test Classifier | ROC-AUC=%.4f | PR-AUC=%.4f | Brier=%.4f | LogLoss=%.4f",
        classifier_metrics["roc_auc"],
        classifier_metrics["pr_auc"],
        classifier_metrics["brier_score"],
        classifier_metrics["log_loss"],
    )

    router_metrics: RoutingMetrics = compute_routing_metrics(
        df=test_df,
        route_to_small=router_mask,
        policy_name=router.name,
        small_suffix=routing_config.small_suffix,
        large_suffix=routing_config.large_suffix,
    )
    logger.info(
        "Policy %-26s | acc=%.4f | small_pct=%5.1f%% | mean_lat=%.2fs | flops_saved=%.1f%%",
        router_metrics.policy_name,
        router_metrics.accuracy,
        router_metrics.small_model_usage_pct,
        router_metrics.mean_latency_seconds,
        router_metrics.flops_reduction_pct_vs_large,
    )

    all_metrics = [*baseline_metrics, router_metrics]
    comparison_df = results_to_dataframe(all_metrics)

    low_th = min(0.50, float(np.floor(test_probs.min() * 20.0) / 20.0))
    low_th = max(0.05, low_th)
    candidate_thresholds = np.unique(
        np.round(
            np.append(
                np.linspace(low_th, 0.99, training_config.threshold_grid_points),
                router.threshold,
            ),
            4,
        )
    )
    sweep_df = evaluate_threshold_sweep(
        val_df=test_df,
        val_small_probs=test_probs,
        thresholds=candidate_thresholds,
        routing_config=routing_config,
    )

    outcome_df = analyze_routing_outcomes(
        df=test_df,
        route_to_small=router_mask,
        small_probs=test_probs,
        small_correct_col=data_config.small_correct_col,
        large_correct_col=data_config.large_correct_col,
    )

    predictions_df = _build_predictions_dataframe(
        test_df=test_df,
        route_to_small=router_mask,
        small_probs=test_probs,
        router=router,
        data_config=data_config,
        routing_config=routing_config,
    )

    comparison_csv_path = paths.results_dir / "step6_test_comparison.csv"
    evaluation_json_path = paths.results_dir / "step6_test_evaluation.json"
    outcome_breakdown_csv_path = paths.results_dir / "step6_test_outcome_breakdown.csv"
    predictions_csv_path = paths.results_dir / "step6_test_predictions.csv"
    threshold_sweep_csv_path = paths.results_dir / "step6_test_threshold_sweep.csv"
    pareto_plot_path: Optional[Path] = paths.results_dir / "step6_pareto_tradeoffs.png"

    comparison_df.to_csv(comparison_csv_path, index=False)
    outcome_df.to_csv(outcome_breakdown_csv_path, index=False)
    predictions_df.to_csv(predictions_csv_path, index=False)
    sweep_df.to_csv(threshold_sweep_csv_path, index=False)

    if generate_plot:
        plot_pareto_tradeoffs(
            comparison_df=comparison_df,
            sweep_df=sweep_df,
            router_policy_name=router.name,
            output_path=pareto_plot_path,
        )
        logger.info("Saved Pareto tradeoff plot to %s", pareto_plot_path)
    else:
        pareto_plot_path = None

    policy_dicts = [m.to_dict() for m in all_metrics]
    outcome_dicts = outcome_df.to_dict(orient="records")
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_csv": str(paths.test_results_csv),
        "test_size": len(test_df),
        "small_model_name": SMALL_MODEL_NAME,
        "large_model_name": LARGE_MODEL_NAME,
        "threshold": router.threshold,
        "test_classifier_metrics": classifier_metrics,
        "policy_comparison": policy_dicts,
        "outcome_category_analysis": outcome_dicts,
        "artifacts": {
            "comparison_csv": str(comparison_csv_path),
            "outcome_breakdown_csv": str(outcome_breakdown_csv_path),
            "predictions_csv": str(predictions_csv_path),
            "threshold_sweep_csv": str(threshold_sweep_csv_path),
            "pareto_plot_png": str(pareto_plot_path) if pareto_plot_path else None,
        },
    }
    evaluation_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Saved Step 6 comparison CSV to %s", comparison_csv_path)
    logger.info("Saved Step 6 evaluation JSON to %s", evaluation_json_path)
    logger.info("Saved Step 6 outcome breakdown CSV to %s", outcome_breakdown_csv_path)
    logger.info("Saved Step 6 per-question predictions CSV to %s", predictions_csv_path)

    return Step6EvaluationResult(
        comparison_csv_path=comparison_csv_path,
        evaluation_json_path=evaluation_json_path,
        outcome_breakdown_csv_path=outcome_breakdown_csv_path,
        predictions_csv_path=predictions_csv_path,
        threshold_sweep_csv_path=threshold_sweep_csv_path,
        pareto_plot_path=pareto_plot_path,
        test_size=len(test_df),
        threshold=router.threshold,
        test_classifier_metrics=classifier_metrics,
        policy_metrics=policy_dicts,
        outcome_breakdown=outcome_dicts,
    )
