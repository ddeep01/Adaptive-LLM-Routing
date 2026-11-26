"""Dataset loading, label generation, and leakage-free train/validation/test splitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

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


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding strictly separated train, validation, and held-out test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def validate_comparison_dataframe(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COMPARISON_COLUMNS,
) -> None:
    """Validate that a comparison DataFrame contains required columns and non-empty rows."""
    if df.empty:
        raise ValueError("Comparison dataset is empty.")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Comparison dataset is missing required columns: {missing}")
    if df["question"].isna().any():
        raise ValueError("Comparison dataset contains missing values in 'question'.")


def load_comparison_dataset(csv_path: Path | str) -> pd.DataFrame:
    """Load and validate an existing Step 1-3 model comparison CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Comparison CSV file not found: {path}")

    df = pd.read_csv(path)
    validate_comparison_dataframe(df)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def generate_routing_labels(
    df: pd.DataFrame,
    small_correct_col: str = f"is_correct_{SMALL_MODEL_SUFFIX}",
) -> np.ndarray:
    """Generate binary routing labels from small-model correctness.

    Returns 1 when Qwen3-4B answered correctly (route to small model) and
    0 when Qwen3-4B was incorrect (escalate to large model Qwen3-8B).
    """
    if small_correct_col not in df.columns:
        raise KeyError(f"Column '{small_correct_col}' not found in DataFrame.")
    series = df[small_correct_col]
    if series.isna().any():
        raise ValueError(f"Column '{small_correct_col}' contains null values.")
    return series.astype(bool).astype(int).to_numpy()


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
