"""Routing outcome analysis: how the router's decisions break down per outcome category.

Each benchmark question falls into one of four categories based on which model
answered it correctly (both_correct, only_large_correct, only_small_correct,
both_wrong). This module reports, per category, where the router sent the
questions and whether that choice was the best possible one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adaptive_router.config import LARGE_MODEL_NAME, SMALL_MODEL_NAME
from adaptive_router.data import derive_outcome_categories, normalize_boolean_series

CANONICAL_OUTCOME_CATEGORIES: tuple[str, ...] = (
    "both_correct",
    "only_large_correct",
    "only_small_correct",
    "both_wrong",
)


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
