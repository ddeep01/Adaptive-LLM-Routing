"""Centralized configuration for Adaptive LLM Routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SMALL_MODEL_NAME = "Qwen/Qwen3-4B"
LARGE_MODEL_NAME = "Qwen/Qwen3-8B"
SMALL_MODEL_SUFFIX = "qwen3_4b"
LARGE_MODEL_SUFFIX = "qwen3_8b"

# Standardized label convention across training, artifacts, runtime routing, and UI:
# 1 -> route to small model (Qwen/Qwen3-4B)
# 0 -> escalate to large model (Qwen/Qwen3-8B)
STANDARD_LABEL_CONVENTION = "1=route_to_small,0=escalate_to_large"
DEFAULT_ROUTING_THRESHOLD = 0.60

# Only the raw question string is allowed as input to inference-time features.
ALLOWED_INFERENCE_FEATURE_COLUMNS: Tuple[str, ...] = ("question",)

# Columns from the comparison CSVs that must never be used as router features.
FORBIDDEN_LEAKAGE_COLUMNS: Tuple[str, ...] = (
    "answer",
    "analysis_only_ground_truth_solution_lines",
    "analysis_only_ground_truth_step_line_count",
    "analysis_only_ground_truth_calculation_annotations",
    "ground_truth_numeric_qwen3_4b",
    "model_answer_qwen3_4b",
    "predicted_numeric_qwen3_4b",
    "is_correct_qwen3_4b",
    "latency_seconds_qwen3_4b",
    "time_to_first_token_seconds_qwen3_4b",
    "decode_tokens_per_second_qwen3_4b",
    "prompt_tokens_qwen3_4b",
    "generated_tokens_qwen3_4b",
    "mean_token_logprob_qwen3_4b",
    "min_token_logprob_qwen3_4b",
    "final_answer_token_logprobs_qwen3_4b",
    "final_answer_mean_token_logprob_qwen3_4b",
    "final_answer_min_token_logprob_qwen3_4b",
    "gpu_peak_allocated_gb_qwen3_4b",
    "gpu_peak_reserved_gb_qwen3_4b",
    "estimated_decode_flops_qwen3_4b",
    "status_qwen3_4b",
    "error_qwen3_4b",
    "ground_truth_numeric_qwen3_8b",
    "model_answer_qwen3_8b",
    "predicted_numeric_qwen3_8b",
    "is_correct_qwen3_8b",
    "latency_seconds_qwen3_8b",
    "time_to_first_token_seconds_qwen3_8b",
    "decode_tokens_per_second_qwen3_8b",
    "prompt_tokens_qwen3_8b",
    "generated_tokens_qwen3_8b",
    "mean_token_logprob_qwen3_8b",
    "min_token_logprob_qwen3_8b",
    "final_answer_token_logprobs_qwen3_8b",
    "final_answer_mean_token_logprob_qwen3_8b",
    "final_answer_min_token_logprob_qwen3_8b",
    "gpu_peak_allocated_gb_qwen3_8b",
    "gpu_peak_reserved_gb_qwen3_8b",
    "estimated_decode_flops_qwen3_8b",
    "status_qwen3_8b",
    "error_qwen3_8b",
    "routing_outcome_category",
)


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem paths for datasets, saved router artifacts, and outputs."""

    root: Path = PROJECT_ROOT
    train_results_csv: Path = field(
        default_factory=lambda: PROJECT_ROOT
        / "all_combined_train"
        / "gsm8k_train_qwen_4bit_results.csv"
    )
    test_results_csv: Path = field(
        default_factory=lambda: PROJECT_ROOT
        / "all_combined_test"
        / "gsm8k_test_qwen_4bit_results.csv"
    )
    artifacts_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts")
    results_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "results")
    improved_artifacts_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "artifacts_improved"
    )
    improved_results_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "results_improved"
    )

    @property
    def router_model_path(self) -> Path:
        return self.artifacts_dir / "intelligent_router.joblib"

    @property
    def router_metadata_path(self) -> Path:
        return self.artifacts_dir / "router_metadata.json"

    @property
    def improved_router_model_path(self) -> Path:
        return self.improved_artifacts_dir / "intelligent_router_improved.joblib"

    @property
    def improved_router_metadata_path(self) -> Path:
        return self.improved_artifacts_dir / "router_metadata_improved.json"

    def ensure_output_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def ensure_improved_dirs(self) -> None:
        self.improved_artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.improved_results_dir.mkdir(parents=True, exist_ok=True)
        (self.improved_results_dir / "plots").mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    """Dataset splitting and label configuration."""

    val_size: float = 0.20
    random_seed: int = 42
    small_correct_col: str = f"is_correct_{SMALL_MODEL_SUFFIX}"
    large_correct_col: str = f"is_correct_{LARGE_MODEL_SUFFIX}"
    question_col: str = "question"


@dataclass(frozen=True)
class RoutingConfig:
    """Model naming and baseline routing configuration."""

    small_model_name: str = SMALL_MODEL_NAME
    large_model_name: str = LARGE_MODEL_NAME
    small_suffix: str = SMALL_MODEL_SUFFIX
    large_suffix: str = LARGE_MODEL_SUFFIX
    random_seed: int = 42
    random_small_probability: float = 0.5


@dataclass(frozen=True)
class FeatureConfig:
    """Inference-time question-only feature extraction configuration."""

    tfidf_ngram_range: Tuple[int, int] = (1, 2)
    tfidf_min_df: int = 2
    tfidf_max_features: int = 2500
    tfidf_sublinear_tf: bool = True
    tfidf_weight: float = 1.0
    structural_weight: float = 1.0
    # Extended configuration for controlled ablation & improved routing.
    include_word_tfidf: bool = True
    include_char_tfidf: bool = False
    char_ngram_range: Tuple[int, int] = (3, 5)
    char_min_df: int = 3
    char_max_features: int = 1000
    char_sublinear_tf: bool = True
    char_tfidf_weight: float = 1.0
    include_structural: bool = True
    use_improved_structural: bool = False
    include_math_features: bool = False
    math_weight: float = 1.0


@dataclass(frozen=True)
class RouterTrainingConfig:
    """Classifier training and threshold calibration configuration."""

    classifier_c: float = 0.05
    class_weight: str | dict[int, float] | None = "balanced"
    max_iter: int = 1000
    cv_folds: int = 5
    random_seed: int = 42
    default_threshold: float = DEFAULT_ROUTING_THRESHOLD
    threshold_grid_points: int = 19
    label_strategy: str = "small_correct"
    lambda_cost: float = 0.05
    cost_metric: str = "flops"
    classifier_type: str = "logistic_regression"
    penalty: str = "l2"
    calibration_method: str = "none"
    allowed_accuracy_loss: float = 0.01
    use_sample_weights: bool = False
