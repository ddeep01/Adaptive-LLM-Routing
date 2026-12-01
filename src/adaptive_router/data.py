"""Dataset loading, auditing, boolean normalization, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from adaptive_router.config import (
    LARGE_MODEL_SUFFIX,
    SMALL_MODEL_SUFFIX,
    DataConfig,
    ProjectPaths,
)

logger = logging.getLogger(__name__)

REQUIRED_COMPARISON_COLUMNS: Tuple[str, ...] = (
    "question",
    f"is_correct_{SMALL_MODEL_SUFFIX}",
    f"is_correct_{LARGE_MODEL_SUFFIX}",
    f"latency_seconds_{SMALL_MODEL_SUFFIX}",
    f"latency_seconds_{LARGE_MODEL_SUFFIX}",
    f"time_to_first_token_seconds_{SMALL_MODEL_SUFFIX}",
    f"time_to_first_token_seconds_{LARGE_MODEL_SUFFIX}",
    f"generated_tokens_{SMALL_MODEL_SUFFIX}",
    f"generated_tokens_{LARGE_MODEL_SUFFIX}",
    f"estimated_decode_flops_{SMALL_MODEL_SUFFIX}",
    f"estimated_decode_flops_{LARGE_MODEL_SUFFIX}",
    f"gpu_peak_allocated_gb_{SMALL_MODEL_SUFFIX}",
    f"gpu_peak_allocated_gb_{LARGE_MODEL_SUFFIX}",
    f"gpu_peak_reserved_gb_{SMALL_MODEL_SUFFIX}",
    f"gpu_peak_reserved_gb_{LARGE_MODEL_SUFFIX}",
)

_TRUE_STRINGS = frozenset({"true", "t", "1", "yes", "y"})
_FALSE_STRINGS = frozenset({"false", "f", "0", "no", "n"})


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding strictly separated train, validation, and held-out test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def normalize_question_text(question: str) -> str:
    """Normalize whitespace and casing for duplicate and overlap detection."""
    return re.sub(r"\s+", " ", str(question).strip().lower())


def normalize_boolean_value(value: Any) -> bool:
    """Safely normalize bool, numeric (0/1), or string representations into a strict bool."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Cannot convert null/NaN value to boolean.")
    if isinstance(value, (int, np.integer)):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"Invalid integer boolean value: {value!r}")
    if isinstance(value, (float, np.floating)):
        if value in (0.0, 1.0):
            return bool(int(value))
        raise ValueError(f"Invalid float boolean value: {value!r}")
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in _TRUE_STRINGS:
            return True
        if cleaned in _FALSE_STRINGS:
            return False
        raise ValueError(f"Invalid string boolean value: {value!r}")
    raise ValueError(f"Unsupported type for boolean normalization: {type(value).__name__}")


def normalize_boolean_series(series: pd.Series, column_name: str = "boolean") -> pd.Series:
    """Convert a pandas Series safely to boolean dtype, rejecting nulls or ambiguous strings."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains null values.")
    normalized = [normalize_boolean_value(v) for v in series.tolist()]
    return pd.Series(normalized, index=series.index, dtype=bool)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a dataset file for artifact traceability."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_comparison_dataframe(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COMPARISON_COLUMNS,
) -> None:
    """Validate that a comparison DataFrame contains required columns and valid core fields."""
    if df.empty:
        raise ValueError("Comparison dataset is empty.")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Comparison dataset is missing required columns: {missing}")
    if df["question"].isna().any():
        raise ValueError("Comparison dataset contains missing values in 'question'.")
    if (df["question"].astype(str).str.strip() == "").any():
        raise ValueError("Comparison dataset contains empty strings in 'question'.")

    # Validate boolean correctness columns explicitly.
    for col in (f"is_correct_{SMALL_MODEL_SUFFIX}", f"is_correct_{LARGE_MODEL_SUFFIX}"):
        normalize_boolean_series(df[col], column_name=col)

    # Validate positive numeric telemetry columns.
    for prefix in ("latency_seconds", "estimated_decode_flops", "generated_tokens"):
        for suffix in (SMALL_MODEL_SUFFIX, LARGE_MODEL_SUFFIX):
            col = f"{prefix}_{suffix}"
            vals = pd.to_numeric(df[col], errors="coerce")
            if vals.isna().any():
                raise ValueError(f"Column '{col}' contains missing or non-numeric values.")
            if (vals <= 0).any():
                raise ValueError(f"Column '{col}' contains non-positive values.")


def load_comparison_dataset(csv_path: Path | str) -> pd.DataFrame:
    """Load, validate, and boolean-normalize an paired 4B/8B model results CSV (built by build_dataset/)."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Comparison CSV file not found: {path}")

    df = pd.read_csv(path)
    validate_comparison_dataframe(df)
    df = df.copy()
    for suffix in (SMALL_MODEL_SUFFIX, LARGE_MODEL_SUFFIX):
        col = f"is_correct_{suffix}"
        df[col] = normalize_boolean_series(df[col], column_name=col)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def derive_outcome_categories(
    small_correct: np.ndarray,
    large_correct: np.ndarray,
) -> np.ndarray:
    """Derive canonical routing outcome categories from boolean correctness arrays."""
    s_ok = np.asarray(small_correct, dtype=bool)
    l_ok = np.asarray(large_correct, dtype=bool)
    return np.select(
        [s_ok & l_ok, (~s_ok) & l_ok, s_ok & (~l_ok), (~s_ok) & (~l_ok)],
        ["both_correct", "only_large_correct", "only_small_correct", "both_wrong"],
        default="unknown",
    )


def generate_routing_labels(
    df: pd.DataFrame,
    small_correct_col: str = f"is_correct_{SMALL_MODEL_SUFFIX}",
) -> np.ndarray:
    """Generate baseline binary routing labels from small-model correctness (Strategy A).

    Returns 1 when Qwen3-4B answered correctly (route to small model) and
    0 when Qwen3-4B was incorrect (escalate to large model Qwen3-8B).
    """
    if small_correct_col not in df.columns:
        raise KeyError(f"Column '{small_correct_col}' not found in DataFrame.")
    normalized = normalize_boolean_series(df[small_correct_col], column_name=small_correct_col)
    return normalized.astype(int).to_numpy()


def generate_routing_targets(
    df: pd.DataFrame,
    strategy: str = "small_correct",
    lambda_cost: float = 0.05,
    cost_metric: str = "flops",
    cost_scale: float | None = None,
    small_correct_col: str = f"is_correct_{SMALL_MODEL_SUFFIX}",
    large_correct_col: str = f"is_correct_{LARGE_MODEL_SUFFIX}",
    small_suffix: str = SMALL_MODEL_SUFFIX,
    large_suffix: str = LARGE_MODEL_SUFFIX,
) -> dict[str, Any]:
    """Generate binary routing targets and optional sample weights using consistent label convention.

    Label convention across all strategies:
        y = 1 -> prefer small model (Qwen3-4B)
        y = 0 -> escalate to large model (Qwen3-8B)

    Strategies:
        - "small_correct" (Strategy A): y = 1 iff small model is correct.
        - "escalation_benefit" (Strategy B): escalation_needed = (~small_correct) & large_correct;
          y = 1 - escalation_needed (0 iff only large model is correct).
        - "cost_sensitive" (Strategy C):
          utility_small = acc_small - lambda_cost * norm_cost_small
          utility_large = acc_large - lambda_cost * norm_cost_large
          routing_benefit = utility_large - utility_small
          y = 1 if routing_benefit <= 0 else 0, sample_weight = |routing_benefit|.
    """
    s_ok = normalize_boolean_series(df[small_correct_col], small_correct_col).to_numpy()
    l_ok = normalize_boolean_series(df[large_correct_col], large_correct_col).to_numpy()

    if strategy == "small_correct":
        y = s_ok.astype(int)
        weights = np.ones(len(df), dtype=np.float64)
        benefit = (~s_ok).astype(np.float64)
        resolved_scale = 1.0
    elif strategy == "escalation_benefit":
        escalation_needed = (~s_ok) & l_ok
        y = (~escalation_needed).astype(int)
        weights = np.ones(len(df), dtype=np.float64)
        benefit = escalation_needed.astype(np.float64)
        resolved_scale = 1.0
    elif strategy == "cost_sensitive":
        if cost_metric == "flops":
            small_cost = df[f"estimated_decode_flops_{small_suffix}"].astype(float).to_numpy()
            large_cost = df[f"estimated_decode_flops_{large_suffix}"].astype(float).to_numpy()
        elif cost_metric == "latency":
            small_cost = df[f"latency_seconds_{small_suffix}"].astype(float).to_numpy()
            large_cost = df[f"latency_seconds_{large_suffix}"].astype(float).to_numpy()
        else:
            raise ValueError(f"Unsupported cost_metric '{cost_metric}'; expected 'flops' or 'latency'.")

        # Normalization scale must be derived from training data only and passed to val/test if needed.
        resolved_scale = float(cost_scale) if cost_scale is not None else float(np.mean(large_cost))
        if resolved_scale <= 0.0:
            raise ValueError(f"cost_scale must be positive, got {resolved_scale}.")

        norm_small = small_cost / resolved_scale
        norm_large = large_cost / resolved_scale
        utility_small = s_ok.astype(np.float64) - float(lambda_cost) * norm_small
        utility_large = l_ok.astype(np.float64) - float(lambda_cost) * norm_large
        benefit = utility_large - utility_small
        y = (benefit <= 0.0).astype(int)
        raw_weights = np.abs(benefit)
        mean_w = float(raw_weights.mean()) if len(raw_weights) > 0 else 1.0
        weights = np.clip(raw_weights / max(mean_w, 1e-8), 0.05, 20.0)
    else:
        raise ValueError(
            f"Unknown label strategy '{strategy}'. Expected 'small_correct', "
            "'escalation_benefit', or 'cost_sensitive'."
        )

    return {
        "y_route_small": y,
        "sample_weights": weights,
        "routing_benefit": benefit,
        "cost_scale": resolved_scale,
    }


def create_train_val_split(
    train_df: pd.DataFrame,
    data_config: DataConfig = DataConfig(),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic stratified train/validation split from the training dataset."""
    if not (0.0 < data_config.val_size < 1.0):
        raise ValueError(f"val_size must be in (0, 1), got {data_config.val_size}.")

    stratify_labels = generate_routing_labels(train_df, data_config.small_correct_col)
    train_split, val_split = train_test_split(
        train_df,
        test_size=data_config.val_size,
        random_state=data_config.random_seed,
        stratify=stratify_labels,
    )
    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)

    train_questions = set(train_split[data_config.question_col])
    val_questions = set(val_split[data_config.question_col])
    overlap = train_questions.intersection(val_questions)
    if overlap:
        raise RuntimeError(
            f"Question overlap detected between train and validation splits ({len(overlap)} rows)."
        )

    logger.info(
        "Created stratified split: train=%d (small_acc=%.3f), val=%d (small_acc=%.3f)",
        len(train_split),
        train_split[data_config.small_correct_col].mean(),
        len(val_split),
        val_split[data_config.small_correct_col].mean(),
    )
    return train_split, val_split


def load_splits(
    paths: ProjectPaths = ProjectPaths(),
    data_config: DataConfig = DataConfig(),
    include_test: bool = False,
) -> DatasetSplits:
    """Load train/val splits and optionally load the strictly held-out test set.

    When ``include_test`` is False, the held-out test file is not loaded, keeping
    training and validation workflows physically isolated from test data.
    """
    full_train_df = load_comparison_dataset(paths.train_results_csv)
    train_df, val_df = create_train_val_split(full_train_df, data_config=data_config)

    if include_test:
        test_df = load_comparison_dataset(paths.test_results_csv)
        train_val_questions = set(full_train_df[data_config.question_col])
        test_questions = set(test_df[data_config.question_col])
        overlap = train_val_questions.intersection(test_questions)
        if overlap:
            raise RuntimeError(
                f"Data leakage detected: {len(overlap)} overlapping questions between train/val and test."
            )
    else:
        test_df = full_train_df.iloc[0:0].copy()

    return DatasetSplits(train=train_df, val=val_df, test=test_df)


def _summarize_single_dataset_quality(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Audit quality metrics for a single comparison DataFrame."""
    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0}
    exact_dups = int(df["question"].duplicated().sum())
    norm_dups = int(df["question"].map(normalize_question_text).duplicated().sum())

    s_ok = normalize_boolean_series(df[f"is_correct_{SMALL_MODEL_SUFFIX}"], f"is_correct_{SMALL_MODEL_SUFFIX}")
    l_ok = normalize_boolean_series(df[f"is_correct_{LARGE_MODEL_SUFFIX}"], f"is_correct_{LARGE_MODEL_SUFFIX}")
    derived = derive_outcome_categories(s_ok.to_numpy(), l_ok.to_numpy())
    if "routing_outcome_category" in df.columns:
        cat_mismatch = int((df["routing_outcome_category"].astype(str).to_numpy() != derived).sum())
    else:
        cat_mismatch = 0

    invalid_latency = {
        suffix: int((pd.to_numeric(df[f"latency_seconds_{suffix}"], errors="coerce") <= 0).sum())
        for suffix in (SMALL_MODEL_SUFFIX, LARGE_MODEL_SUFFIX)
    }
    invalid_flops = {
        suffix: int((pd.to_numeric(df[f"estimated_decode_flops_{suffix}"], errors="coerce") <= 0).sum())
        for suffix in (SMALL_MODEL_SUFFIX, LARGE_MODEL_SUFFIX)
    }
    missing_outputs = {
        suffix: int((df[f"model_answer_{suffix}"].fillna("").astype(str).str.strip() == "").sum())
        if f"model_answer_{suffix}" in df.columns
        else -1
        for suffix in (SMALL_MODEL_SUFFIX, LARGE_MODEL_SUFFIX)
    }

    return {
        "dataset": name,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "nonzero_null_columns": null_counts,
        "exact_duplicate_questions": exact_dups,
        "normalized_duplicate_questions": norm_dups,
        "invalid_nonpositive_latency_counts": invalid_latency,
        "invalid_nonpositive_flops_counts": invalid_flops,
        "missing_model_output_counts": missing_outputs,
        "routing_outcome_category_mismatch_count": cat_mismatch,
        "small_accuracy": float(s_ok.mean()),
        "large_accuracy": float(l_ok.mean()),
        "escalation_needed_rate": float(((~s_ok) & l_ok).mean()),
    }


def audit_comparison_datasets(
    paths: ProjectPaths = ProjectPaths(),
    data_config: DataConfig = DataConfig(),
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Perform a full data quality audit and outcome distribution analysis across splits."""
    splits = load_splits(paths=paths, data_config=data_config, include_test=True)
    full_train_df = load_comparison_dataset(paths.train_results_csv)

    exact_overlap = len(
        set(full_train_df[data_config.question_col]) & set(splits.test[data_config.question_col])
    )
    norm_overlap = len(
        set(full_train_df[data_config.question_col].map(normalize_question_text))
        & set(splits.test[data_config.question_col].map(normalize_question_text))
    )

    report: dict[str, Any] = {
        "train_csv_sha256": file_sha256(paths.train_results_csv),
        "test_csv_sha256": file_sha256(paths.test_results_csv),
        "exact_train_test_question_overlap": int(exact_overlap),
        "normalized_train_test_question_overlap": int(norm_overlap),
        "split_reproducibility_seed": data_config.random_seed,
        "val_size_fraction": data_config.val_size,
        "datasets": {
            "train_full_1000": _summarize_single_dataset_quality(full_train_df, "train_full_1000"),
            "train_800": _summarize_single_dataset_quality(splits.train, "train_800"),
            "val_200": _summarize_single_dataset_quality(splits.val, "val_200"),
            "test_300": _summarize_single_dataset_quality(splits.test, "test_300"),
        },
    }

    dist_rows: list[dict[str, Any]] = []
    for split_name, df_split in (
        ("train_800", splits.train),
        ("val_200", splits.val),
        ("train_full_1000", full_train_df),
        ("test_300", splits.test),
    ):
        s_ok = df_split[data_config.small_correct_col].to_numpy(dtype=bool)
        l_ok = df_split[data_config.large_correct_col].to_numpy(dtype=bool)
        cats = derive_outcome_categories(s_ok, l_ok)
        total = len(df_split)
        for cat in ("both_correct", "only_large_correct", "only_small_correct", "both_wrong"):
            count = int((cats == cat).sum())
            dist_rows.append(
                {
                    "split": split_name,
                    "routing_outcome_category": cat,
                    "count": count,
                    "pct_of_split": float(100.0 * count / total) if total > 0 else 0.0,
                }
            )
    return report, pd.DataFrame(dist_rows)
