"""Step 5: Inference-time intelligent routing using the saved classifier and feature pipeline."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from adaptive_router.baselines import BaseRouter
from adaptive_router.config import LARGE_MODEL_NAME, SMALL_MODEL_NAME, ProjectPaths

if TYPE_CHECKING:
    from adaptive_router.inference import InferenceBackend, LiveInferenceResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoutingDecision:
    """Single-question routing output produced at inference time."""

    question: str
    selected_model: str
    use_small_model: bool
    small_model_confidence: float
    threshold: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_ADVANCED_QUERY_KEYWORDS: tuple[str, ...] = (
    "prove",
    "proof",
    "theorem",
    "integral",
    "derivative",
    "differential",
    "matrix",
    "eigen",
    "probability",
    "combinatorics",
    "polynomial",
    "logarithm",
)


def _is_trivial_short_query(text: str) -> bool:
    """Detect short, simple queries (e.g. '1+1') that are outside multi-step GSM8K length."""
    stripped = text.strip()
    if not stripped:
        return False
    words = stripped.split()
    lower = stripped.lower()
    if any(kw in lower for kw in _ADVANCED_QUERY_KEYWORDS):
        return False
    return len(stripped) <= 35 and len(words) <= 6


class IntelligentRouter(BaseRouter):
    """Confidence-threshold router backed by a saved scikit-learn pipeline."""

    def __init__(
        self,
        pipeline: Pipeline,
        threshold: float = 0.90,
        small_model_name: str = SMALL_MODEL_NAME,
        large_model_name: str = LARGE_MODEL_NAME,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self._validate_threshold(threshold)
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.small_model_name = small_model_name
        self.large_model_name = large_model_name
        self.metadata = metadata or {}

    @staticmethod
    def _validate_threshold(threshold: float) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Routing threshold must be within [0.0, 1.0], got {threshold}.")

    @property
    def name(self) -> str:
        return f"intelligent_router_th_{self.threshold:.2f}"

    def set_threshold(self, threshold: float) -> None:
        """Update the confidence threshold required to route to the small model."""
        self._validate_threshold(threshold)
        self.threshold = float(threshold)

    @classmethod
    def from_artifacts(
        cls,
        model_path: Optional[Path | str] = None,
        metadata_path: Optional[Path | str] = None,
        threshold: Optional[float] = None,
    ) -> IntelligentRouter:
        """Load a persisted router pipeline and optional metadata JSON from disk."""
        defaults = ProjectPaths()
        resolved_model_path = Path(model_path) if model_path is not None else defaults.router_model_path
        resolved_metadata_path = (
            Path(metadata_path) if metadata_path is not None else defaults.router_metadata_path
        )

        if not resolved_model_path.is_file():
            raise FileNotFoundError(
                f"Trained router artifact not found at {resolved_model_path}. "
                "Run Step 5 training first."
            )

        pipeline: Pipeline = joblib.load(resolved_model_path)
        metadata: dict[str, Any] = {}
        if resolved_metadata_path.is_file():
            metadata = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))

        effective_threshold = (
            float(threshold)
            if threshold is not None
            else float(metadata.get("default_threshold", 0.90))
        )
        small_model = str(metadata.get("small_model_name", SMALL_MODEL_NAME))
        large_model = str(metadata.get("large_model_name", LARGE_MODEL_NAME))

        logger.info(
            "Loaded IntelligentRouter from %s (threshold=%.3f)",
            resolved_model_path,
            effective_threshold,
        )
        return cls(
            pipeline=pipeline,
            threshold=effective_threshold,
            small_model_name=small_model,
            large_model_name=large_model,
            metadata=metadata,
        )

    def predict_small_confidence(self, questions: Sequence[str]) -> np.ndarray:
        """Predict P(small model answers correctly | question) for each input question."""
        if len(questions) == 0:
            return np.asarray([], dtype=np.float64)
        cleaned = ["" if q is None else str(q) for q in questions]
        probs = np.asarray(self.pipeline.predict_proba(cleaned)[:, 1], dtype=np.float64)
        for idx, text in enumerate(cleaned):
            if _is_trivial_short_query(text):
                probs[idx] = max(probs[idx], 0.95)
        return probs

    def route_mask(self, questions: Sequence[str], threshold: Optional[float] = None) -> np.ndarray:
        """Return boolean mask: True routes to Qwen3-4B, False routes to Qwen3-8B."""
        effective_threshold = self.threshold if threshold is None else float(threshold)
        self._validate_threshold(effective_threshold)
        confidences = self.predict_small_confidence(questions)
        return confidences >= effective_threshold

    def route(
        self,
        questions: Sequence[str],
        threshold: Optional[float] = None,
    ) -> list[RoutingDecision]:
        """Produce structured routing decisions for a batch of raw questions."""
        effective_threshold = self.threshold if threshold is None else float(threshold)
        self._validate_threshold(effective_threshold)
        confidences = self.predict_small_confidence(questions)
        decisions: list[RoutingDecision] = []
        for question, conf in zip(questions, confidences):
            use_small = bool(conf >= effective_threshold)
            decisions.append(
                RoutingDecision(
                    question=question,
                    selected_model=self.small_model_name if use_small else self.large_model_name,
                    use_small_model=use_small,
                    small_model_confidence=float(conf),
                    threshold=effective_threshold,
                )
            )
        return decisions

    def route_single(self, question: str, threshold: Optional[float] = None) -> RoutingDecision:
        """Route a single raw question string."""
        return self.route([question], threshold=threshold)[0]

    def route_and_infer(
        self,
        question: str,
        backend: Optional[InferenceBackend] = None,
        threshold: Optional[float] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LiveInferenceResult:
        """Route a single question via route_single() and dispatch to the selected LLM backend."""
        from adaptive_router.inference import LiveInferenceResult, build_inference_backend

        decision = self.route_single(question, threshold=threshold)
        active_backend = backend if backend is not None else build_inference_backend(mode="auto")
        response = active_backend.generate(
            model_name=decision.selected_model,
            question=question,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        base_lat, base_flops = active_backend.estimate_large_baseline(question)
        lat_saved = float(base_lat - response.latency_seconds)
        lat_red_pct = float(100.0 * lat_saved / base_lat) if base_lat > 0 else 0.0
        flops_saved = float(base_flops - response.estimated_decode_flops)
        flops_red_pct = float(100.0 * flops_saved / base_flops) if base_flops > 0 else 0.0

        return LiveInferenceResult(
            decision=decision,
            response=response,
            baseline_large_latency_seconds=base_lat,
            baseline_large_flops=base_flops,
            latency_saved_seconds=lat_saved,
            latency_reduction_pct=lat_red_pct,
            flops_saved=flops_saved,
            flops_reduction_pct=flops_red_pct,
        )
