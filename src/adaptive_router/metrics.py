"""Routing performance, latency, model-usage, compute-cost, and statistical metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from adaptive_router.config import LARGE_MODEL_SUFFIX, SMALL_MODEL_SUFFIX
from adaptive_router.data import normalize_boolean_series


@dataclass(frozen=True)
class RoutingMetrics:
    """Aggregated evaluation metrics for a routing policy on a comparison dataset."""

    policy_name: str
    total_questions: int
    correct_answers: int
    accuracy: float
    small_model_usage_count: int
    large_model_usage_count: int
    small_model_usage_pct: float
    large_model_usage_pct: float
    mean_latency_seconds: float
    total_latency_seconds: float
    latency_seconds_per_correct_answer: float
    mean_ttft_seconds: float
    mean_generated_tokens: float
    total_generated_tokens: int
    mean_estimated_decode_flops: float
    total_estimated_decode_flops: float
    estimated_decode_flops_per_correct_answer: float
    mean_gpu_peak_allocated_gb: float
    max_gpu_peak_reserved_gb: float
    latency_reduction_pct_vs_large: float
    flops_reduction_pct_vs_large: float
    accuracy_delta_vs_large: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _select_by_route(
    df: pd.DataFrame,
    base_col: str,
    route_to_small: np.ndarray,
    small_suffix: str = SMALL_MODEL_SUFFIX,
    large_suffix: str = LARGE_MODEL_SUFFIX,
) -> np.ndarray:
    """Select per-row metric values from either small or large model columns."""
    small_col = f"{base_col}_{small_suffix}"
    large_col = f"{base_col}_{large_suffix}"
    if small_col not in df.columns or large_col not in df.columns:
        raise KeyError(f"Expected columns '{small_col}' and '{large_col}' in DataFrame.")
    return np.where(route_to_small, df[small_col].to_numpy(), df[large_col].to_numpy())


def compute_routing_metrics(
    df: pd.DataFrame,
    route_to_small: Sequence[bool] | np.ndarray,
    policy_name: str,
    small_suffix: str = SMALL_MODEL_SUFFIX,
    large_suffix: str = LARGE_MODEL_SUFFIX,
    router_overhead_seconds: np.ndarray | float = 0.0,
) -> RoutingMetrics:
    """Compute accuracy, latency, model-usage, and compute-cost metrics for a routing policy."""
    if df.empty:
        raise ValueError("Cannot compute routing metrics on an empty DataFrame.")

    mask = np.asarray(route_to_small, dtype=bool)
    if mask.ndim != 1 or len(mask) != len(df):
        raise ValueError(
            f"route_to_small length ({len(mask)}) must match DataFrame rows ({len(df)})."
        )

    total_questions = len(df)
    small_ok_series = normalize_boolean_series(
        df[f"is_correct_{small_suffix}"], f"is_correct_{small_suffix}"
    ).to_numpy()
    large_ok_series = normalize_boolean_series(
        df[f"is_correct_{large_suffix}"], f"is_correct_{large_suffix}"
    ).to_numpy()
    correct_arr = np.where(mask, small_ok_series, large_ok_series)

    overhead_arr = np.broadcast_to(
        np.asarray(router_overhead_seconds, dtype=float), (total_questions,)
    )
    latency_arr = (
        _select_by_route(df, "latency_seconds", mask, small_suffix, large_suffix).astype(float)
        + overhead_arr
    )
    ttft_arr = _select_by_route(
        df, "time_to_first_token_seconds", mask, small_suffix, large_suffix
    ).astype(float)
    gen_tokens_arr = _select_by_route(
        df, "generated_tokens", mask, small_suffix, large_suffix
    ).astype(int)
    flops_arr = _select_by_route(
        df, "estimated_decode_flops", mask, small_suffix, large_suffix
    ).astype(float)
    gpu_alloc_arr = _select_by_route(
        df, "gpu_peak_allocated_gb", mask, small_suffix, large_suffix
    ).astype(float)
    gpu_res_arr = _select_by_route(
        df, "gpu_peak_reserved_gb", mask, small_suffix, large_suffix
    ).astype(float)

    correct_answers = int(correct_arr.sum())
    accuracy = float(correct_answers / total_questions)

    small_count = int(mask.sum())
    large_count = int(total_questions - small_count)
    small_pct = float(100.0 * small_count / total_questions)
    large_pct = float(100.0 * large_count / total_questions)

    total_latency = float(latency_arr.sum())
    mean_latency = float(latency_arr.mean())
    latency_per_correct = (
        float(total_latency / correct_answers) if correct_answers > 0 else float("inf")
    )

    total_flops = float(flops_arr.sum())
    mean_flops = float(flops_arr.mean())
    flops_per_correct = (
        float(total_flops / correct_answers) if correct_answers > 0 else float("inf")
    )

    # Always-Large reference values on the identical rows for relative savings.
    large_acc = float(large_ok_series.mean())
    large_total_latency = float(df[f"latency_seconds_{large_suffix}"].astype(float).sum())
    large_total_flops = float(df[f"estimated_decode_flops_{large_suffix}"].astype(float).sum())

    latency_reduction_pct = (
        float(100.0 * (large_total_latency - total_latency) / large_total_latency)
        if large_total_latency > 0
        else 0.0
    )
    flops_reduction_pct = (
        float(100.0 * (large_total_flops - total_flops) / large_total_flops)
        if large_total_flops > 0
        else 0.0
    )

    return RoutingMetrics(
        policy_name=policy_name,
        total_questions=total_questions,
        correct_answers=correct_answers,
        accuracy=accuracy,
        small_model_usage_count=small_count,
        large_model_usage_count=large_count,
        small_model_usage_pct=small_pct,
        large_model_usage_pct=large_pct,
        mean_latency_seconds=mean_latency,
        total_latency_seconds=total_latency,
        latency_seconds_per_correct_answer=latency_per_correct,
        mean_ttft_seconds=float(ttft_arr.mean()),
        mean_generated_tokens=float(gen_tokens_arr.mean()),
        total_generated_tokens=int(gen_tokens_arr.sum()),
        mean_estimated_decode_flops=mean_flops,
        total_estimated_decode_flops=total_flops,
        estimated_decode_flops_per_correct_answer=flops_per_correct,
        mean_gpu_peak_allocated_gb=float(gpu_alloc_arr.mean()),
        max_gpu_peak_reserved_gb=float(gpu_res_arr.max()),
        latency_reduction_pct_vs_large=latency_reduction_pct,
        flops_reduction_pct_vs_large=flops_reduction_pct,
        accuracy_delta_vs_large=float(accuracy - large_acc),
    )


def compute_extended_policy_metrics(
    df: pd.DataFrame,
    route_to_small: Sequence[bool] | np.ndarray,
    policy_name: str,
    small_suffix: str = SMALL_MODEL_SUFFIX,
    large_suffix: str = LARGE_MODEL_SUFFIX,
    router_overhead_seconds: np.ndarray | float = 0.0,
) -> dict[str, object]:
    """Compute extended metrics (median/P95 latency, incorrect count, router overhead) alongside RoutingMetrics."""
    base = compute_routing_metrics(
        df=df,
        route_to_small=route_to_small,
        policy_name=policy_name,
        small_suffix=small_suffix,
        large_suffix=large_suffix,
        router_overhead_seconds=router_overhead_seconds,
    )
    mask = np.asarray(route_to_small, dtype=bool)
    overhead_arr = np.broadcast_to(
        np.asarray(router_overhead_seconds, dtype=float), (len(df),)
    )
    latency_arr = (
        _select_by_route(df, "latency_seconds", mask, small_suffix, large_suffix).astype(float)
        + overhead_arr
    )
    out = base.to_dict()
    out["incorrect_answers"] = int(base.total_questions - base.correct_answers)
    out["median_latency_seconds"] = float(np.median(latency_arr))
    out["p95_latency_seconds"] = float(np.percentile(latency_arr, 95))
    out["total_router_overhead_seconds"] = float(overhead_arr.sum())
    out["mean_router_overhead_ms"] = float(overhead_arr.mean() * 1000.0)
    return out


def paired_accuracy_comparison(
    correct_a: Sequence[bool] | np.ndarray,
    correct_b: Sequence[bool] | np.ndarray,
    n_bootstrap: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Compare accuracy of policy A vs. policy B via paired bootstrap CI and exact McNemar test."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("correct_a and correct_b must have equal non-zero length.")

    diff_per_row = a.astype(float) - b.astype(float)
    obs_diff = float(diff_per_row.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_bootstrap, len(a)))
    boot_diffs = diff_per_row[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    a_only = int(np.sum(a & (~b)))
    b_only = int(np.sum((~a) & b))
    discordant = a_only + b_only
    p_value = float(binomtest(a_only, discordant, p=0.5).pvalue) if discordant > 0 else 1.0

    return {
        "acc_a": float(a.mean()),
        "acc_b": float(b.mean()),
        "diff_a_minus_b": obs_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "mcnemar_exact_p": p_value,
    }


def results_to_dataframe(metrics_list: Iterable[RoutingMetrics]) -> pd.DataFrame:
    """Convert a sequence of RoutingMetrics instances into a summary DataFrame."""
    return pd.DataFrame([m.to_dict() for m in metrics_list])
