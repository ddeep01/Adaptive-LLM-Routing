"""Step 4 & Improved Baselines: Always-Small, Always-Large, Random, Matched-Random, Length, Complexity, Oracle."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd

from adaptive_router.config import (
    LARGE_MODEL_NAME,
    LARGE_MODEL_SUFFIX,
    SMALL_MODEL_NAME,
    SMALL_MODEL_SUFFIX,
    RoutingConfig,
)
from adaptive_router.data import normalize_boolean_series
from adaptive_router.features import (
    IMPROVED_STRUCTURAL_FEATURE_NAMES,
    MATH_COMPLEXITY_FEATURE_NAMES,
    _extract_improved_structural_features,
    _extract_math_complexity_features,
)
from adaptive_router.metrics import RoutingMetrics, compute_routing_metrics, results_to_dataframe

logger = logging.getLogger(__name__)


class BaseRouter(ABC):
    """Abstract base class for routing policies."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the routing policy."""

    @abstractmethod
    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        """Return a boolean array where True selects the small model (Qwen3-4B)."""

    def route_models(
        self,
        questions: Sequence[str],
        small_model_name: str = SMALL_MODEL_NAME,
        large_model_name: str = LARGE_MODEL_NAME,
    ) -> list[str]:
        """Return selected model identifiers for each input question."""
        mask = self.route_mask(questions)
        return [small_model_name if use_small else large_model_name for use_small in mask]


class AlwaysSmallRouter(BaseRouter):
    """Baseline router that sends every question to Qwen3-4B."""

    @property
    def name(self) -> str:
        return "always_small"

    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        return np.ones(len(questions), dtype=bool)


class AlwaysLargeRouter(BaseRouter):
    """Baseline router that sends every question to Qwen3-8B."""

    @property
    def name(self) -> str:
        return "always_large"

    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        return np.zeros(len(questions), dtype=bool)


class RandomRouter(BaseRouter):
    """Baseline router that randomly selects between Qwen3-4B and Qwen3-8B using a fixed seed."""

    def __init__(self, seed: int = 42, small_probability: float = 0.5) -> None:
        if not (0.0 <= small_probability <= 1.0):
            raise ValueError(
                f"small_probability must be between 0.0 and 1.0, got {small_probability}."
            )
        self.seed = seed
        self.small_probability = small_probability

    @property
    def name(self) -> str:
        return f"random_seed_{self.seed}"

    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        draws = rng.random(len(questions))
        return draws < self.small_probability


class MatchedRandomRouter(BaseRouter):
    """Randomly routes an exact count of questions to Qwen3-4B matching another router's usage."""

    def __init__(self, target_small_count: int, seed: int = 42) -> None:
        if target_small_count < 0:
            raise ValueError(f"target_small_count must be >= 0, got {target_small_count}.")
        self.target_small_count = int(target_small_count)
        self.seed = int(seed)

    @property
    def name(self) -> str:
        return f"matched_random_k{self.target_small_count}_seed{self.seed}"

    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        n = len(questions)
        k = min(self.target_small_count, n)
        mask = np.zeros(n, dtype=bool)
        if k > 0:
            rng = np.random.default_rng(self.seed)
            chosen = rng.choice(n, size=k, replace=False)
            mask[chosen] = True
        return mask


class LengthBasedRouter(BaseRouter):
    """Deterministic router sending shorter questions (<= max_char_length) to Qwen3-4B."""

    def __init__(self, max_char_length: float) -> None:
        self.max_char_length = float(max_char_length)

    @property
    def name(self) -> str:
        return f"length_router_le_{int(round(self.max_char_length))}"

    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        lengths = np.asarray([len(str(q).strip()) for q in questions], dtype=float)
        return lengths <= self.max_char_length

    @classmethod
    def tune_on_validation(
        cls,
        val_df: pd.DataFrame,
        allowed_accuracy_loss: float = 0.01,
        question_col: str = "question",
        small_suffix: str = SMALL_MODEL_SUFFIX,
        large_suffix: str = LARGE_MODEL_SUFFIX,
    ) -> LengthBasedRouter:
        """Select the length threshold maximizing FLOPs savings within validation accuracy budget."""
        questions = val_df[question_col].astype(str).tolist()
        lengths = np.asarray([len(q.strip()) for q in questions], dtype=float)
        large_acc = float(
            normalize_boolean_series(val_df[f"is_correct_{large_suffix}"], f"is_correct_{large_suffix}").mean()
        )
        min_acc = large_acc - float(allowed_accuracy_loss)

        candidates = np.unique(np.concatenate(([0.0], np.quantile(lengths, np.linspace(0.05, 1.0, 20)))))
        best_th = 0.0
        best_flops_saved = -1.0
        best_acc = -1.0
        for th in candidates:
            mask = lengths <= th
            metrics = compute_routing_metrics(val_df, mask, "length_tune", small_suffix, large_suffix)
            if metrics.accuracy >= min_acc - 1e-12:
                if (metrics.flops_reduction_pct_vs_large, metrics.accuracy) > (best_flops_saved, best_acc):
                    best_flops_saved = metrics.flops_reduction_pct_vs_large
                    best_acc = metrics.accuracy
                    best_th = float(th)
        return cls(max_char_length=best_th)


class StructuralComplexityRouter(BaseRouter):
    """Deterministic rule-based complexity score router tuned strictly on train/val data."""

    _COMPLEXITY_WEIGHTS: dict[str, float] = {
        "char_count": 0.20,
        "sentence_count": 0.15,
        "number_count": 0.25,
        "decimal_count": 0.10,
        "fraction_count": 0.10,
        "percentage_count": 0.10,
        "distinct_operation_families": 0.25,
        "multistep_cue_count": 0.20,
    }

    def __init__(
        self,
        means: np.ndarray,
        stds: np.ndarray,
        max_complexity_score: float,
    ) -> None:
        self.means = np.asarray(means, dtype=float)
        self.stds = np.where(np.asarray(stds, dtype=float) > 1e-8, np.asarray(stds, dtype=float), 1.0)
        self.max_complexity_score = float(max_complexity_score)

    @property
    def name(self) -> str:
        return "structural_complexity_router"

    @staticmethod
    def _raw_complexity_matrix(questions: Sequence[str]) -> np.ndarray:
        struct_idx = {n: i for i, n in enumerate(IMPROVED_STRUCTURAL_FEATURE_NAMES)}
        math_idx = {n: i for i, n in enumerate(MATH_COMPLEXITY_FEATURE_NAMES)}
        rows = []
        for q in questions:
            s_feats = _extract_improved_structural_features(str(q))
            m_feats = _extract_math_complexity_features(str(q))
            rows.append(
                [
                    s_feats[struct_idx["char_count"]],
                    s_feats[struct_idx["sentence_count"]],
                    s_feats[struct_idx["number_count"]],
                    s_feats[struct_idx["decimal_count"]],
                    s_feats[struct_idx["fraction_count"]],
                    s_feats[struct_idx["percentage_count"]],
                    m_feats[math_idx["distinct_operation_families"]],
                    m_feats[math_idx["multistep_cue_count"]],
                ]
            )
        return np.asarray(rows, dtype=float)

    def complexity_scores(self, questions: Sequence[str]) -> np.ndarray:
        mat = self._raw_complexity_matrix(questions)
        z = (mat - self.means) / self.stds
        weights = np.asarray(list(self._COMPLEXITY_WEIGHTS.values()), dtype=float)
        return z @ weights

    def route_mask(self, questions: Sequence[str]) -> np.ndarray:
        return self.complexity_scores(questions) <= self.max_complexity_score

    @classmethod
    def fit_and_tune(
        cls,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        allowed_accuracy_loss: float = 0.01,
        question_col: str = "question",
        small_suffix: str = SMALL_MODEL_SUFFIX,
        large_suffix: str = LARGE_MODEL_SUFFIX,
    ) -> StructuralComplexityRouter:
        """Fit z-score normalization on train_df and tune threshold on val_df."""
        train_mat = cls._raw_complexity_matrix(train_df[question_col].astype(str).tolist())
        means = train_mat.mean(axis=0)
        stds = train_mat.std(axis=0)
        temp = cls(means=means, stds=stds, max_complexity_score=0.0)
        val_scores = temp.complexity_scores(val_df[question_col].astype(str).tolist())

        large_acc = float(
            normalize_boolean_series(val_df[f"is_correct_{large_suffix}"], f"is_correct_{large_suffix}").mean()
        )
        min_acc = large_acc - float(allowed_accuracy_loss)

        candidates = np.unique(
            np.concatenate(([val_scores.min() - 1.0], np.quantile(val_scores, np.linspace(0.05, 1.0, 20))))
        )
        best_th = float(val_scores.min() - 1.0)
        best_flops_saved = -1.0
        best_acc = -1.0
        for th in candidates:
            mask = val_scores <= th
            metrics = compute_routing_metrics(val_df, mask, "struct_tune", small_suffix, large_suffix)
            if metrics.accuracy >= min_acc - 1e-12:
                if (metrics.flops_reduction_pct_vs_large, metrics.accuracy) > (best_flops_saved, best_acc):
                    best_flops_saved = metrics.flops_reduction_pct_vs_large
                    best_acc = metrics.accuracy
                    best_th = float(th)
        return cls(means=means, stds=stds, max_complexity_score=best_th)


class OracleRouter:
    """Theoretical, non-deployable upper bound using recorded per-model correctness."""

    @property
    def name(self) -> str:
        return "oracle_upper_bound_non_deployable"

    def route_mask(
        self,
        df: pd.DataFrame,
        small_correct_col: str = f"is_correct_{SMALL_MODEL_SUFFIX}",
        large_correct_col: str = f"is_correct_{LARGE_MODEL_SUFFIX}",
    ) -> np.ndarray:
        s_ok = normalize_boolean_series(df[small_correct_col], small_correct_col).to_numpy()
        l_ok = normalize_boolean_series(df[large_correct_col], large_correct_col).to_numpy()
        # Choose small whenever small is correct OR both are wrong (equal correctness, lower cost).
        return s_ok | (~l_ok)


def build_baseline_routers(routing_config: RoutingConfig = RoutingConfig()) -> list[BaseRouter]:
    """Instantiate the standard Step 4 baseline routing policies."""
    return [
        AlwaysSmallRouter(),
        AlwaysLargeRouter(),
        RandomRouter(
            seed=routing_config.random_seed,
            small_probability=routing_config.random_small_probability,
        ),
    ]


def evaluate_baselines(
    df: pd.DataFrame,
    routing_config: RoutingConfig = RoutingConfig(),
    question_col: str = "question",
) -> tuple[pd.DataFrame, list[RoutingMetrics]]:
    """Evaluate Always-Small, Always-Large, and Random baselines on a comparison DataFrame."""
    if question_col not in df.columns:
        raise KeyError(f"Column '{question_col}' not found in DataFrame.")

    questions = df[question_col].astype(str).tolist()
    routers = build_baseline_routers(routing_config=routing_config)
    metrics_list: list[RoutingMetrics] = []

    for router in routers:
        mask = router.route_mask(questions)
        metrics = compute_routing_metrics(
            df=df,
            route_to_small=mask,
            policy_name=router.name,
            small_suffix=routing_config.small_suffix,
            large_suffix=routing_config.large_suffix,
        )
        metrics_list.append(metrics)
        logger.info(
            "Baseline %-15s | acc=%.4f | small_pct=%5.1f%% | mean_lat=%.2fs | mean_flops=%.3fT",
            metrics.policy_name,
            metrics.accuracy,
            metrics.small_model_usage_pct,
            metrics.mean_latency_seconds,
            metrics.mean_estimated_decode_flops / 1e12,
        )

    return results_to_dataframe(metrics_list), metrics_list


def evaluate_matched_random(
    df: pd.DataFrame,
    target_small_count: int,
    n_seeds: int = 30,
    base_seed: int = 100,
    routing_config: RoutingConfig = RoutingConfig(),
    question_col: str = "question",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate matched-count random routing across >= 30 seeds with mean, std, and 95% CIs."""
    questions = df[question_col].astype(str).tolist()
    rows: list[dict[str, object]] = []
    for offset in range(n_seeds):
        seed = base_seed + offset
        router = MatchedRandomRouter(target_small_count=target_small_count, seed=seed)
        mask = router.route_mask(questions)
        m = compute_routing_metrics(
            df=df,
            route_to_small=mask,
            policy_name=router.name,
            small_suffix=routing_config.small_suffix,
            large_suffix=routing_config.large_suffix,
        )
        row = m.to_dict()
        row["seed"] = seed
        rows.append(row)

    seed_df = pd.DataFrame(rows)

    def _ci_summary(values: np.ndarray) -> dict[str, float]:
        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        se = std_val / np.sqrt(len(values)) if len(values) > 0 else 0.0
        return {
            "mean": mean_val,
            "std": std_val,
            "ci95_low": float(mean_val - 1.96 * se),
            "ci95_high": float(mean_val + 1.96 * se),
            "pct_2_5": float(np.percentile(values, 2.5)),
            "pct_97_5": float(np.percentile(values, 97.5)),
        }

    summary = {
        "n_seeds": n_seeds,
        "target_small_count": int(target_small_count),
        "small_model_usage_pct": float(100.0 * target_small_count / len(df)),
        "accuracy": _ci_summary(seed_df["accuracy"].to_numpy(dtype=float)),
        "mean_latency_seconds": _ci_summary(seed_df["mean_latency_seconds"].to_numpy(dtype=float)),
        "latency_reduction_pct_vs_large": _ci_summary(
            seed_df["latency_reduction_pct_vs_large"].to_numpy(dtype=float)
        ),
        "mean_estimated_decode_flops": _ci_summary(
            seed_df["mean_estimated_decode_flops"].to_numpy(dtype=float)
        ),
        "flops_reduction_pct_vs_large": _ci_summary(
            seed_df["flops_reduction_pct_vs_large"].to_numpy(dtype=float)
        ),
    }
    return seed_df, summary


def evaluate_random_tradeoff_curve(
    df: pd.DataFrame,
    fractions: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    n_seeds: int = 30,
    base_seed: int = 200,
    routing_config: RoutingConfig = RoutingConfig(),
) -> pd.DataFrame:
    """Evaluate random routing across small-model usage ratios averaged over multiple seeds."""
    rows: list[dict[str, object]] = []
    n = len(df)
    for frac in fractions:
        k = int(round(frac * n))
        _, summary = evaluate_matched_random(
            df=df,
            target_small_count=k,
            n_seeds=n_seeds,
            base_seed=base_seed,
            routing_config=routing_config,
        )
        rows.append(
            {
                "target_small_fraction": float(frac),
                "target_small_count": k,
                "small_model_usage_pct": summary["small_model_usage_pct"],
                "accuracy_mean": summary["accuracy"]["mean"],
                "accuracy_std": summary["accuracy"]["std"],
                "accuracy_ci95_low": summary["accuracy"]["ci95_low"],
                "accuracy_ci95_high": summary["accuracy"]["ci95_high"],
                "mean_latency_seconds_mean": summary["mean_latency_seconds"]["mean"],
                "latency_reduction_pct_mean": summary["latency_reduction_pct_vs_large"]["mean"],
                "mean_estimated_decode_flops_mean": summary["mean_estimated_decode_flops"]["mean"],
                "flops_reduction_pct_mean": summary["flops_reduction_pct_vs_large"]["mean"],
            }
        )
    return pd.DataFrame(rows)
