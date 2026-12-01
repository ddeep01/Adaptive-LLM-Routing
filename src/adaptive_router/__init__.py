"""Adaptive LLM Routing package for Steps 4, 5, and 6 (baselines, intelligent router, evaluation)."""

from adaptive_router.baselines import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    BaseRouter,
    LengthBasedRouter,
    MatchedRandomRouter,
    OracleRouter,
    RandomRouter,
    StructuralComplexityRouter,
    evaluate_baselines,
    evaluate_matched_random,
)
from adaptive_router.config import (
    DataConfig,
    FeatureConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.data import (
    DatasetSplits,
    audit_comparison_datasets,
    generate_routing_labels,
    generate_routing_targets,
    load_comparison_dataset,
    load_splits,
    normalize_boolean_series,
    normalize_boolean_value,
)
from adaptive_router.evaluate import (
    Step6EvaluationResult,
    analyze_routing_outcomes,
    evaluate_held_out_test,
    plot_pareto_tradeoffs,
)
from adaptive_router.features import (
    MathComplexityExtractor,
    QuestionStructuralExtractor,
    build_feature_pipeline,
    validate_no_leakage_columns,
)
from adaptive_router.inference import (
    BenchmarkReplayBackend,
    InferenceBackend,
    InferenceResponse,
    LiveInferenceResult,
    OpenAICompatibleBackend,
    build_inference_backend,
)
from adaptive_router.metrics import (
    RoutingMetrics,
    compute_routing_metrics,
    paired_accuracy_comparison,
    results_to_dataframe,
)
from adaptive_router.router import IntelligentRouter, RoutingDecision
from adaptive_router.train_router import (
    TrainingResult,
    optimize_threshold_on_validation,
    train_intelligent_router,
)

__all__ = [
    "AlwaysLargeRouter",
    "AlwaysSmallRouter",
    "BaseRouter",
    "BenchmarkReplayBackend",
    "DataConfig",
    "DatasetSplits",
    "FeatureConfig",
    "InferenceBackend",
    "InferenceResponse",
    "IntelligentRouter",
    "LiveInferenceResult",
    "OpenAICompatibleBackend",
    "ProjectPaths",
    "QuestionStructuralExtractor",
    "RandomRouter",
    "RouterTrainingConfig",
    "RoutingConfig",
    "RoutingDecision",
    "RoutingMetrics",
    "Step6EvaluationResult",
    "TrainingResult",
    "analyze_routing_outcomes",
    "build_feature_pipeline",
    "build_inference_backend",
    "compute_routing_metrics",
    "evaluate_baselines",
    "evaluate_held_out_test",
    "generate_routing_labels",
    "load_comparison_dataset",
    "load_splits",
    "plot_pareto_tradeoffs",
    "results_to_dataframe",
    "train_intelligent_router",
    "validate_no_leakage_columns",
]
