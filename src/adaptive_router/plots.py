"""Generate all 17 presentation-quality evaluation and diagnostic plots for Adaptive LLM Routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
    }
)


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_all_plots(
    plots_dir: Path,
    orig_vs_imp_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    val_sweep_df: pd.DataFrame,
    test_sweep_df: pd.DataFrame,
    random_curve_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    cv_results_df: pd.DataFrame,
    outcome_df: pd.DataFrame,
    matched_random_df: pd.DataFrame,
    matched_random_summary: dict[str, Any],
    y_test_target: np.ndarray,
    test_probs: np.ndarray,
    val_y_target: np.ndarray,
    val_probs_uncal: np.ndarray,
    val_probs_sig: np.ndarray,
    selected_threshold: float,
    improved_policy_name: str,
) -> list[Path]:
    """Generate all 17 presentation-quality PNG plots and return their paths."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Original vs Improved Router Accuracy
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = orig_vs_imp_df["router_version"].tolist()
    accs = (orig_vs_imp_df["accuracy"].to_numpy(dtype=float) * 100.0)
    colors = ["#94a3b8", "#2563eb"] if len(labels) == 2 else ["#2563eb"] * len(labels)
    bars = ax.bar(labels, accs, color=colors, width=0.5)
    ax.set_ylim(max(80.0, float(accs.min()) - 4.0), 96.0)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("1. Original vs. Improved Intelligent Router Accuracy (300-Row Benchmark)")
    for b, val in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.2f}%", ha="center", fontweight="bold")
    saved.append(_save_fig(fig, plots_dir / "01_original_vs_improved_accuracy.png"))

    # 2. Accuracy Comparison Across All Policies
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    p_sorted = policy_df.sort_values("accuracy", ascending=True)
    p_colors = [
        "#f59e0b" if "oracle" in str(n)
        else "#2563eb" if n == improved_policy_name
        else "#64748b"
        for n in p_sorted["policy_name"]
    ]
    bars = ax.barh(p_sorted["policy_name"], p_sorted["accuracy"] * 100.0, color=p_colors)
    ax.set_xlim(85.0, 98.0)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("2. Accuracy Comparison Across Routing Policies (Held-Out Benchmark)")
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.15, b.get_y() + b.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.5)
    saved.append(_save_fig(fig, plots_dir / "02_policy_accuracy_comparison.png"))

    # 3. Latency Comparison
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    p_lat = policy_df.sort_values("mean_latency_seconds", ascending=True)
    l_colors = [
        "#f59e0b" if "oracle" in str(n)
        else "#2563eb" if n == improved_policy_name
        else "#0ea5e9"
        for n in p_lat["policy_name"]
    ]
    bars = ax.barh(p_lat["policy_name"], p_lat["mean_latency_seconds"], color=l_colors)
    ax.set_xlabel("Mean Latency per Question (seconds)")
    ax.set_title("3. Mean Inference Latency Across Routing Policies")
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.15, b.get_y() + b.get_height() / 2, f"{w:.2f}s", va="center", fontsize=8.5)
    saved.append(_save_fig(fig, plots_dir / "03_policy_latency_comparison.png"))

    # 4. FLOPs Savings Comparison
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    p_fl = policy_df.sort_values("flops_reduction_pct_vs_large", ascending=True)
    f_colors = [
        "#f59e0b" if "oracle" in str(n)
        else "#16a34a" if n == improved_policy_name
        else "#86efac"
        for n in p_fl["policy_name"]
    ]
    bars = ax.barh(p_fl["policy_name"], p_fl["flops_reduction_pct_vs_large"], color=f_colors)
    ax.set_xlabel("Estimated Decode FLOPs Reduction vs. Always-Large (%)")
    ax.set_title("4. Decode Compute (FLOPs) Savings Across Routing Policies")
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)
    saved.append(_save_fig(fig, plots_dir / "04_policy_flops_savings_comparison.png"))

    # 5. Small vs Large Model Usage
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    names = policy_df["policy_name"].tolist()
    small_pct = policy_df["small_model_usage_pct"].to_numpy(dtype=float)
    large_pct = policy_df["large_model_usage_pct"].to_numpy(dtype=float)
    y_pos = np.arange(len(names))
    ax.barh(y_pos, small_pct, label="Qwen/Qwen3-4B (Small)", color="#22c55e")
    ax.barh(y_pos, large_pct, left=small_pct, label="Qwen/Qwen3-8B (Large)", color="#334155")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Share of Queries Routed (%)")
    ax.set_title("5. Small vs. Large Model Routing Share by Policy")
    ax.legend(loc="lower right")
    saved.append(_save_fig(fig, plots_dir / "05_small_vs_large_usage.png"))

    # 6. Accuracy vs Latency Pareto Frontier
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.plot(
        test_sweep_df["mean_latency_seconds"],
        test_sweep_df["accuracy"] * 100.0,
        "--",
        color="#2563eb",
        label="Improved Router (threshold sweep)",
    )
    ax.plot(
        random_curve_df["mean_latency_seconds_mean"],
        random_curve_df["accuracy_mean"] * 100.0,
        ":",
        color="#94a3b8",
        linewidth=2.0,
        label="Random Router Tradeoff Curve (30-seed mean)",
    )
    for _, row in policy_df.iterrows():
        pname = str(row["policy_name"])
        if pname in ("always_small", "always_large", "original_router_th_0.60", improved_policy_name, "oracle_upper_bound_non_deployable"):
            marker = "*" if pname == improved_policy_name else "D" if "oracle" in pname else "o"
            size = 180 if pname == improved_policy_name else 85
            ax.scatter(row["mean_latency_seconds"], row["accuracy"] * 100.0, s=size, marker=marker, zorder=5, label=pname)
    ax.set_xlabel("Mean Latency per Question (seconds)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("6. Accuracy vs. Latency Pareto Frontier")
    ax.legend(fontsize=8, loc="lower right")
    saved.append(_save_fig(fig, plots_dir / "06_pareto_accuracy_vs_latency.png"))

    # 7. Accuracy vs FLOPs Pareto Frontier
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.plot(
        test_sweep_df["mean_estimated_decode_flops"] / 1e12,
        test_sweep_df["accuracy"] * 100.0,
        "--",
        color="#2563eb",
        label="Improved Router (threshold sweep)",
    )
    ax.plot(
        random_curve_df["mean_estimated_decode_flops_mean"] / 1e12,
        random_curve_df["accuracy_mean"] * 100.0,
        ":",
        color="#94a3b8",
        linewidth=2.0,
        label="Random Router Tradeoff Curve (30-seed mean)",
    )
    for _, row in policy_df.iterrows():
        pname = str(row["policy_name"])
        if pname in ("always_small", "always_large", "original_router_th_0.60", improved_policy_name, "oracle_upper_bound_non_deployable"):
            marker = "*" if pname == improved_policy_name else "D" if "oracle" in pname else "o"
            size = 180 if pname == improved_policy_name else 85
            ax.scatter(row["mean_estimated_decode_flops"] / 1e12, row["accuracy"] * 100.0, s=size, marker=marker, zorder=5, label=pname)
    ax.set_xlabel("Mean Estimated Decode FLOPs (TFLOPs)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("7. Accuracy vs. Decode Compute (TFLOPs) Pareto Frontier")
    ax.legend(fontsize=8, loc="lower right")
    saved.append(_save_fig(fig, plots_dir / "07_pareto_accuracy_vs_flops.png"))

    # 8. Validation Threshold vs Accuracy
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    v_sorted = val_sweep_df.sort_values("threshold")
    ax.plot(v_sorted["threshold"], v_sorted["accuracy"] * 100.0, "-o", markersize=3.5, color="#2563eb")
    ax.axvline(selected_threshold, color="#dc2626", linestyle="--", label=f"Selected Threshold = {selected_threshold:.3f}")
    ax.set_xlabel("Decision Threshold (route to 4B if score >= threshold)")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("8. Validation Threshold vs. Routing Accuracy")
    ax.legend()
    saved.append(_save_fig(fig, plots_dir / "08_val_threshold_vs_accuracy.png"))

    # 9. Validation Threshold vs FLOPs Savings
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.plot(v_sorted["threshold"], v_sorted["flops_reduction_pct_vs_large"], "-o", markersize=3.5, color="#16a34a")
    ax.axvline(selected_threshold, color="#dc2626", linestyle="--", label=f"Selected Threshold = {selected_threshold:.3f}")
    ax.set_xlabel("Decision Threshold (route to 4B if score >= threshold)")
    ax.set_ylabel("Validation Decode FLOPs Savings (%)")
    ax.set_title("9. Validation Threshold vs. Decode FLOPs Savings")
    ax.legend()
    saved.append(_save_fig(fig, plots_dir / "09_val_threshold_vs_flops_savings.png"))

    # 10. ROC Curve
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    fpr, tpr, _ = roc_curve(y_test_target, test_probs)
    roc_auc_val = auc(fpr, tpr)
    ax.plot(fpr, tpr, color="#2563eb", lw=2.0, label=f"Improved Router (ROC-AUC = {roc_auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Random Chance (ROC-AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("10. ROC Curve on 300-Row Benchmark (Target: 1=Safe for 4B)")
    ax.legend(loc="lower right")
    saved.append(_save_fig(fig, plots_dir / "10_roc_curve.png"))

    # 11. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    prec, rec, _ = precision_recall_curve(y_test_target, test_probs)
    pr_auc_val = average_precision_score(y_test_target, test_probs)
    ax.plot(rec, prec, color="#0ea5e9", lw=2.0, label=f"Improved Router (PR-AUC = {pr_auc_val:.4f})")
    ax.axhline(float(np.mean(y_test_target)), linestyle="--", color="#94a3b8", label=f"Prevalence = {np.mean(y_test_target):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("11. Precision-Recall Curve on 300-Row Benchmark")
    ax.legend(loc="lower left")
    saved.append(_save_fig(fig, plots_dir / "11_precision_recall_curve.png"))

    # 12. Calibration Reliability Diagram (Validation Split)
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect Calibration")
    for label, probs_arr, col in [
        ("Uncalibrated", val_probs_uncal, "#2563eb"),
        ("Sigmoid (Platt)", val_probs_sig, "#f59e0b"),
    ]:
        if len(np.unique(val_y_target)) >= 2:
            prob_true, prob_pred = calibration_curve(val_y_target, np.clip(probs_arr, 0, 1), n_bins=8, strategy="quantile")
            ax.plot(prob_pred, prob_true, "s-", color=col, label=label)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction Positive")
    ax.set_title("12. Validation Calibration Reliability Diagram")
    ax.legend(loc="upper left")
    saved.append(_save_fig(fig, plots_dir / "12_calibration_reliability_diagram.png"))

    # 13. Confusion Matrix (Thresholded Routing vs Target Label)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    y_pred = (test_probs >= selected_threshold).astype(int)
    cm = confusion_matrix(y_test_target, y_pred, labels=[0, 1])
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Escalate (8B)", "Small (4B)"])
    ax.set_yticklabels(["Needs 8B (0)", "Safe for 4B (1)"])
    ax.set_xlabel("Router Prediction")
    ax.set_ylabel("Target Label")
    ax.set_title(f"13. Routing Decision Confusion Matrix (th={selected_threshold:.3f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13, fontweight="bold")
    saved.append(_save_fig(fig, plots_dir / "13_confusion_matrix.png"))

    # 14. Feature Ablation Comparison
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ab_sorted = ablation_df.sort_values("cv_roc_auc", ascending=True)
    x = np.arange(len(ab_sorted))
    w = 0.38
    ax.barh(x - w / 2, ab_sorted["cv_roc_auc"], height=w, label="5-Fold Train CV ROC-AUC", color="#2563eb")
    ax.barh(x + w / 2, ab_sorted["val_roc_auc"], height=w, label="Validation ROC-AUC", color="#16a34a")
    ax.axvline(0.50, color="#dc2626", linestyle="--", linewidth=1.2, label="Random Chance (0.50)")
    ax.set_yticks(x)
    ax.set_yticklabels(ab_sorted["experiment_id"])
    ax.set_xlabel("ROC-AUC")
    ax.set_title("14. Feature Ablation Comparison (E1–E9 on Train CV & Validation)")
    ax.legend(loc="lower right", fontsize=8.5)
    saved.append(_save_fig(fig, plots_dir / "14_feature_ablation_comparison.png"))

    # 15. Routing Outcome Category Breakdown
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    cats = outcome_df["routing_outcome_category"].tolist()
    s_cnt = outcome_df["routed_to_small_count"].to_numpy(dtype=float)
    l_cnt = outcome_df["routed_to_large_count"].to_numpy(dtype=float)
    x = np.arange(len(cats))
    ax.bar(x, s_cnt, label="Routed to Qwen3-4B", color="#22c55e")
    ax.bar(x, l_cnt, bottom=s_cnt, label="Routed to Qwen3-8B", color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Question Count")
    ax.set_title("15. Improved Router Decisions by Outcome Category (300-Row Benchmark)")
    for xi, sc, lc in zip(x, s_cnt, l_cnt):
        tot = int(sc + lc)
        ax.text(xi, tot + 3, f"{int(sc)}/{tot} to 4B", ha="center", fontsize=8.5)
    ax.legend()
    saved.append(_save_fig(fig, plots_dir / "15_routing_outcome_breakdown.png"))

    # 16. Matched Random vs Intelligent Routing Comparison
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    imp_row = policy_df[policy_df["policy_name"] == improved_policy_name].iloc[0]
    mr_accs = matched_random_df["accuracy"].to_numpy(dtype=float) * 100.0
    ax.hist(mr_accs, bins=min(15, max(6, len(np.unique(mr_accs)))), color="#94a3b8", edgecolor="white", alpha=0.85, label="Matched Random (30 seeds)")
    ax.axvline(matched_random_summary["accuracy"]["mean"] * 100.0, color="#475569", linestyle="--", lw=1.8, label=f"Matched Random Mean ({matched_random_summary['accuracy']['mean']*100:.2f}%)")
    ax.axvline(float(imp_row["accuracy"]) * 100.0, color="#2563eb", linestyle="-", lw=2.5, label=f"Improved Router ({float(imp_row['accuracy'])*100:.2f}%)")
    ax.set_xlabel("Accuracy (%)")
    ax.set_ylabel("Seed Count")
    ax.set_title(f"16. Matched Random ({int(imp_row['small_model_usage_count'])} routed to 4B) vs. Improved Router")
    ax.legend()
    saved.append(_save_fig(fig, plots_dir / "16_matched_random_vs_intelligent.png"))

    # 17. Cross-Validation Stability Comparison
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cv_top = cv_results_df.sort_values("cv_roc_auc_mean", ascending=True).tail(10)
    y_pos = np.arange(len(cv_top))
    ax.barh(y_pos, cv_top["cv_roc_auc_mean"], xerr=cv_top["cv_roc_auc_std"], color="#3b82f6", capsize=4)
    ax.axvline(0.50, color="#dc2626", linestyle="--", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cv_top["model_label"])
    ax.set_xlabel("5-Fold Stratified CV ROC-AUC (Mean ± Std)")
    ax.set_title("17. Cross-Validation Stability Across Top Candidate Configurations")
    saved.append(_save_fig(fig, plots_dir / "17_cross_validation_stability.png"))

    return saved
