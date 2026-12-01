"""Step 5: Inference-time intelligent routing using the saved classifier and feature pipeline."""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from adaptive_router.baselines import BaseRouter
from adaptive_router.config import (
    DEFAULT_ROUTING_THRESHOLD,
    LARGE_MODEL_NAME,
    SMALL_MODEL_NAME,
    STANDARD_LABEL_CONVENTION,
    ProjectPaths,
)

if TYPE_CHECKING:
    from adaptive_router.inference import InferenceBackend, LiveInferenceResult

logger = logging.getLogger(__name__)

# Strictly elementary arithmetic expression pattern (opt-in fast path only).
_ELEMENTARY_ARITH_RE = re.compile(
    r"^\s*(?:what\s+is\s+|calculate\s+|compute\s+|evaluate\s+)?"
    r"\(?\s*-?\d{1,4}(?:\.\d{1,2})?\s*\)?"
    r"(?:\s*[+\-*/×÷]\s*\(?\s*-?\d{1,4}(?:\.\d{1,2})?\s*\)?){1,3}"
    r"\s*\??\s*$",
    re.I,
)


def is_elementary_arithmetic_expression(text: str) -> bool:
    """Return True only for pure elementary arithmetic expressions (e.g. '1+1', '25 * 4')."""
    if not text or not text.strip():
        return False
    return bool(_ELEMENTARY_ARITH_RE.match(text))


@dataclass(frozen=True)
class RoutingDecision:
    """Single-question routing output produced at inference time."""

    question: str
    selected_model: str
    use_small_model: bool
    small_model_confidence: float
    threshold: float
    classifier_score: float = 0.0
    calibrated_probability: Optional[float] = None
    routing_reason: str = "classifier_threshold"
    router_latency_ms: float = 0.0
    heuristic_applied: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _patch_legacy_sklearn_compat(pipeline: Any) -> None:
    """Ensure LogisticRegression unpickled across sklearn 1.9->1.7 works safely."""
    if not hasattr(pipeline, "named_steps"):
        return
    clf = pipeline.named_steps.get("classifier")
    if clf is not None and clf.__class__.__name__ == "LogisticRegression" and not hasattr(clf, "multi_class"):
        clf.multi_class = "deprecated"


class IntelligentRouter(BaseRouter):
    """Threshold router backed by a saved scikit-learn pipeline."""

    def __init__(
        self,
        pipeline: Pipeline,
        threshold: float = DEFAULT_ROUTING_THRESHOLD,
        small_model_name: str = SMALL_MODEL_NAME,
        large_model_name: str = LARGE_MODEL_NAME,
        metadata: Optional[dict[str, Any]] = None,
        enable_arithmetic_fast_path: bool = False,
    ) -> None:
        self._validate_threshold(threshold)
        self.pipeline = pipeline
        self.threshold = float(threshold)
        self.small_model_name = small_model_name
        self.large_model_name = large_model_name
        self.metadata = metadata or {}
        self.enable_arithmetic_fast_path = bool(enable_arithmetic_fast_path)

        label_conv = self.metadata.get("label_convention")
        if label_conv is not None and label_conv != STANDARD_LABEL_CONVENTION:
            raise ValueError(
                f"Incompatible label convention '{label_conv}'; expected '{STANDARD_LABEL_CONVENTION}'."
            )
        self.is_calibrated: bool = bool(self.metadata.get("is_calibrated", False))

    @staticmethod
    def _validate_threshold(threshold: float) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating, np.integer)):
            raise ValueError(f"Routing threshold must be a finite float in [0.0, 1.0], got {threshold!r}.")
        val = float(threshold)
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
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
        prefer_improved: bool = False,
        enable_arithmetic_fast_path: bool = False,
    ) -> IntelligentRouter:
        """Load a persisted router pipeline and optional metadata JSON from disk."""
        defaults = ProjectPaths()
        if model_path is not None:
            resolved_model_path = Path(model_path)
            resolved_metadata_path = (
                Path(metadata_path) if metadata_path is not None else defaults.router_metadata_path
            )
        elif prefer_improved and defaults.improved_router_model_path.is_file():
            resolved_model_path = defaults.improved_router_model_path
            resolved_metadata_path = (
                Path(metadata_path)
                if metadata_path is not None
                else defaults.improved_router_metadata_path
            )
        else:
            resolved_model_path = defaults.router_model_path
            resolved_metadata_path = (
                Path(metadata_path) if metadata_path is not None else defaults.router_metadata_path
            )

        if not resolved_model_path.is_file():
            raise FileNotFoundError(
                f"Trained router artifact not found at {resolved_model_path}. "
                "Run Step 5 training first."
            )

        pipeline: Pipeline = joblib.load(resolved_model_path)
        _patch_legacy_sklearn_compat(pipeline)

        metadata: dict[str, Any] = {}
        if resolved_metadata_path.is_file():
            metadata = json.loads(resolved_metadata_path.read_text(encoding="utf-8"))
        else:
            logger.warning(
                "Router metadata not found at %s; using centralized defaults (threshold=%.2f).",
                resolved_metadata_path,
                DEFAULT_ROUTING_THRESHOLD,
            )

        effective_threshold = (
            float(threshold)
            if threshold is not None
            else float(metadata.get("default_threshold", DEFAULT_ROUTING_THRESHOLD))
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
            enable_arithmetic_fast_path=enable_arithmetic_fast_path,
        )

    def predict_small_confidence(self, questions: Sequence[str]) -> np.ndarray:
        """Predict score/probability for routing to the small model (1=small, 0=large)."""
        if questions is None:
            raise ValueError("questions must not be None.")
        if len(questions) == 0:
            return np.asarray([], dtype=np.float64)

        cleaned = ["" if q is None else str(q) for q in questions]
        raw_probs = np.asarray(self.pipeline.predict_proba(cleaned), dtype=np.float64)
        if raw_probs.ndim != 2 or raw_probs.shape[1] < 2:
            raise ValueError(f"Expected 2-column probability array, got shape {raw_probs.shape}.")
        probs = raw_probs[:, 1]
        if not np.all(np.isfinite(probs)):
            raise ValueError("Classifier produced non-finite prediction probabilities (NaN/Inf).")
        return np.clip(probs, 0.0, 1.0)

    def route_mask(self, questions: Sequence[str], threshold: Optional[float] = None) -> np.ndarray:
        """Return boolean mask: True routes to Qwen3-4B, False routes to Qwen3-8B."""
        effective_threshold = self.threshold if threshold is None else threshold
        self._validate_threshold(effective_threshold)
        eff_th = float(effective_threshold)
        confidences = self.predict_small_confidence(questions)
        mask = confidences >= eff_th
        if self.enable_arithmetic_fast_path:
            for idx, q in enumerate(questions):
                if q is not None and is_elementary_arithmetic_expression(str(q)):
                    mask[idx] = True
        return mask

    def route(
        self,
        questions: Sequence[str],
        threshold: Optional[float] = None,
    ) -> list[RoutingDecision]:
        """Produce structured routing decisions for a batch of raw questions."""
        if questions is None:
            raise ValueError("questions must not be None.")
        effective_threshold = self.threshold if threshold is None else threshold
        self._validate_threshold(effective_threshold)
        eff_th = float(effective_threshold)
        if len(questions) == 0:
            return []

        t0 = time.perf_counter()
        confidences = self.predict_small_confidence(questions)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_q_ms = float(total_ms / len(questions))

        decisions: list[RoutingDecision] = []
        for raw_q, score in zip(questions, confidences):
            q_str = "" if raw_q is None else str(raw_q)
            score_f = float(score)
            cal_prob: Optional[float] = score_f if self.is_calibrated else None

            if not q_str.strip():
                use_small = False
                reason = "empty_question_escalate_to_large"
                heuristic_applied = False
            elif self.enable_arithmetic_fast_path and is_elementary_arithmetic_expression(q_str):
                use_small = True
                reason = "elementary_arithmetic_fast_path"
                heuristic_applied = True
            else:
                use_small = bool(score_f >= eff_th)
                reason = (
                    "score_above_or_equal_threshold"
                    if use_small
                    else "score_below_threshold_escalate"
                )
                heuristic_applied = False

            decisions.append(
                RoutingDecision(
                    question=q_str,
                    selected_model=self.small_model_name if use_small else self.large_model_name,
                    use_small_model=use_small,
                    small_model_confidence=score_f,
                    threshold=eff_th,
                    classifier_score=score_f,
                    calibrated_probability=cal_prob,
                    routing_reason=reason,
                    router_latency_ms=per_q_ms,
                    heuristic_applied=heuristic_applied,
                )
            )
        return decisions

    def route_single(self, question: str, threshold: Optional[float] = None) -> RoutingDecision:
        """Route a single raw question string identically to batch routing."""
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
