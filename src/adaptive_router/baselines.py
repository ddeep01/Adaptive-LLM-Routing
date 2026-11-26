"""Step 4: Baseline routing policies (Always-Small, Always-Large, Random)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd

from adaptive_router.config import LARGE_MODEL_NAME, SMALL_MODEL_NAME, RoutingConfig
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
