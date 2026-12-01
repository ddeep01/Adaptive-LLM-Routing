"""Live inference backends and runtime dispatch wrapper for IntelligentRouter."""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Optional

import httpx
import pandas as pd

from adaptive_router.config import (
    LARGE_MODEL_NAME,
    LARGE_MODEL_SUFFIX,
    SMALL_MODEL_NAME,
    SMALL_MODEL_SUFFIX,
    ProjectPaths,
)
from adaptive_router.data import normalize_boolean_value
from adaptive_router.router import RoutingDecision

logger = logging.getLogger(__name__)

# Approximate active parameter counts for decode FLOPs estimation (2 * params * tokens).
DEFAULT_MODEL_PARAMS: dict[str, float] = {
    SMALL_MODEL_NAME: 4.0e9,
    LARGE_MODEL_NAME: 8.0e9,
}


def estimate_decode_flops(model_name: str, generated_tokens: int) -> float:
    """Estimate decode FLOPs as 2 * active_parameters * generated_tokens."""
    lower = model_name.lower()
    if "4b" in lower or "small" in lower:
        params = DEFAULT_MODEL_PARAMS[SMALL_MODEL_NAME]
    elif "8b" in lower or "large" in lower:
        params = DEFAULT_MODEL_PARAMS[LARGE_MODEL_NAME]
    else:
        params = DEFAULT_MODEL_PARAMS[LARGE_MODEL_NAME]
    return float(2.0 * params * max(0, int(generated_tokens)))


@dataclass(frozen=True)
class InferenceResponse:
    """Model generation output and runtime resource measurements."""

    model_name: str
    answer_text: str
    latency_seconds: float
    ttft_seconds: float
    prompt_tokens: int
    generated_tokens: int
    estimated_decode_flops: float
    backend_name: str
    is_simulated: bool = False
    is_correct: Optional[bool] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiveInferenceResult:
    """Combined routing decision, model response, and savings vs. Always-Large."""

    decision: RoutingDecision
    response: InferenceResponse
    baseline_large_latency_seconds: float
    baseline_large_flops: float
    latency_saved_seconds: float
    latency_reduction_pct: float
    flops_saved: float
    flops_reduction_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "response": self.response.to_dict(),
            "baseline_large_latency_seconds": self.baseline_large_latency_seconds,
            "baseline_large_flops": self.baseline_large_flops,
            "latency_saved_seconds": self.latency_saved_seconds,
            "latency_reduction_pct": self.latency_reduction_pct,
            "flops_saved": self.flops_saved,
            "flops_reduction_pct": self.flops_reduction_pct,
        }


class InferenceBackend(ABC):
    """Abstract runtime backend that executes a prompt on the routed LLM."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier."""

    @abstractmethod
    def generate(
        self,
        model_name: str,
        question: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> InferenceResponse:
        """Run inference for a single question on the specified model."""

    def estimate_large_baseline(self, question: str) -> tuple[float, float]:
        """Return reference (latency_seconds, estimated_decode_flops) for Always-Large."""
        return 20.31, 1.76e12


class OpenAICompatibleBackend(InferenceBackend):
    """Dispatches queries to an OpenAI-compatible HTTP API (vLLM, Ollama, LM Studio, etc.)."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        small_model_override: Optional[str] = None,
        large_model_override: Optional[str] = None,
        timeout_seconds: float = 120.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must be a non-empty URL for OpenAICompatibleBackend.")
        if "://" not in cleaned_url:
            if cleaned_url.startswith(("localhost", "127.0.0.1", "0.0.0.0")) or "." in cleaned_url.split("/")[0]:
                cleaned_url = f"http://{cleaned_url}"
            else:
                raise ValueError(
                    f"Invalid API Base URL '{cleaned_url}': must start with 'http://' or 'https://'."
                )
        if not cleaned_url.startswith(("http://", "https://")):
            raise ValueError(
                f"Invalid API Base URL '{cleaned_url}': only 'http://' and 'https://' are supported."
            )
        self.base_url = cleaned_url
        self.api_key = api_key.strip()
        self.small_model_override = small_model_override.strip() if small_model_override else None
        self.large_model_override = large_model_override.strip() if large_model_override else None
        self.timeout_seconds = float(timeout_seconds)
        self._client = client

    @property
    def name(self) -> str:
        return "openai_compatible_api"

    def _resolve_target_model(self, model_name: str) -> str:
        if model_name == SMALL_MODEL_NAME and self.small_model_override:
            return self.small_model_override
        if model_name == LARGE_MODEL_NAME and self.large_model_override:
            return self.large_model_override
        return model_name

    def generate(
        self,
        model_name: str,
        question: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> InferenceResponse:
        target_model = self._resolve_target_model(model_name)
        endpoint = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": target_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Solve the math word problem step by step and give the final numeric answer.",
                },
                {"role": "user", "content": question},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }

        t0 = time.perf_counter()
        if self._client is not None:
            resp = self._client.post(endpoint, json=payload, headers=headers, timeout=self.timeout_seconds)
        else:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(endpoint, json=payload, headers=headers)
        elapsed = max(1e-4, time.perf_counter() - t0)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        answer_text = ""
        if choices:
            message = choices[0].get("message") or {}
            answer_text = str(message.get("content") or choices[0].get("text") or "").strip()

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(question.split())))
        generated_tokens = int(
            usage.get("completion_tokens") or max(1, int(len(answer_text.split()) * 1.3))
        )
        flops = estimate_decode_flops(model_name, generated_tokens)

        return InferenceResponse(
            model_name=model_name,
            answer_text=answer_text,
            latency_seconds=float(elapsed),
            ttft_seconds=float(min(elapsed, 0.5)),
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            estimated_decode_flops=flops,
            backend_name=self.name,
            is_simulated=False,
        )


class BenchmarkReplayBackend(InferenceBackend):
    """Replays precomputed Qwen3-4B/Qwen3-8B results for GSM8K questions, or simulates offline."""

    def __init__(self, paths: ProjectPaths = ProjectPaths()) -> None:
        self.paths = paths
        frames: list[pd.DataFrame] = []
        for csv_path in (paths.test_results_csv, paths.train_results_csv):
            if csv_path.is_file():
                frames.append(pd.read_csv(csv_path))

        self._df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        self._lookup: dict[str, pd.Series] = {}
        if not self._df.empty and "question" in self._df.columns:
            for _, row in self._df.iterrows():
                key = str(row["question"]).strip()
                if key not in self._lookup:
                    self._lookup[key] = row

        self._small_avg = self._compute_model_averages(SMALL_MODEL_SUFFIX, default_lat=17.36, default_ttft=0.50, default_toks=182, default_flops=0.801e12)
        self._large_avg = self._compute_model_averages(LARGE_MODEL_SUFFIX, default_lat=20.31, default_ttft=0.94, default_toks=187, default_flops=1.760e12)

    def _compute_model_averages(
        self,
        suffix: str,
        default_lat: float,
        default_ttft: float,
        default_toks: int,
        default_flops: float,
    ) -> dict[str, float]:
        if self._df.empty:
            return {
                "latency": default_lat,
                "ttft": default_ttft,
                "tokens": float(default_toks),
                "flops": default_flops,
            }
        return {
            "latency": float(self._df[f"latency_seconds_{suffix}"].mean()),
            "ttft": float(self._df[f"time_to_first_token_seconds_{suffix}"].mean()),
            "tokens": float(self._df[f"generated_tokens_{suffix}"].mean()),
            "flops": float(self._df[f"estimated_decode_flops_{suffix}"].mean()),
        }

    @property
    def name(self) -> str:
        return "benchmark_replay"

    def estimate_large_baseline(self, question: str) -> tuple[float, float]:
        row = self._lookup.get(question.strip())
        if row is not None:
            return (
                float(row[f"latency_seconds_{LARGE_MODEL_SUFFIX}"]),
                float(row[f"estimated_decode_flops_{LARGE_MODEL_SUFFIX}"]),
            )
        return self._large_avg["latency"], self._large_avg["flops"]

    def generate(
        self,
        model_name: str,
        question: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> InferenceResponse:
        is_small = model_name == SMALL_MODEL_NAME
        suffix = SMALL_MODEL_SUFFIX if is_small else LARGE_MODEL_SUFFIX
        row = self._lookup.get(question.strip())

        if row is not None:
            return InferenceResponse(
                model_name=model_name,
                answer_text=str(row.get(f"model_answer_{suffix}", "")),
                latency_seconds=float(row[f"latency_seconds_{suffix}"]),
                ttft_seconds=float(row[f"time_to_first_token_seconds_{suffix}"]),
                prompt_tokens=int(row.get(f"prompt_tokens_{suffix}", len(question.split()))),
                generated_tokens=int(row[f"generated_tokens_{suffix}"]),
                estimated_decode_flops=float(row[f"estimated_decode_flops_{suffix}"]),
                backend_name="benchmark_replay_exact",
                is_simulated=False,
                is_correct=normalize_boolean_value(row[f"is_correct_{suffix}"]),
            )

        avg = self._small_avg if is_small else self._large_avg
        est_tokens = int(avg["tokens"])
        return InferenceResponse(
            model_name=model_name,
            answer_text=(
                f"[Offline Demo Mode — no live LLM endpoint configured]\n\n"
                f"Routed query to **{model_name}**.\n"
                f"Configure an OpenAI-compatible API Base URL (e.g., vLLM, Ollama, LM Studio, or OpenRouter) "
                f"in the API Settings panel to receive live model completions, or load a sample GSM8K test question "
                f"to replay exact precomputed {model_name} outputs."
            ),
            latency_seconds=float(avg["latency"]),
            ttft_seconds=float(avg["ttft"]),
            prompt_tokens=max(8, int(len(question.split()) * 1.4)),
            generated_tokens=est_tokens,
            estimated_decode_flops=float(avg["flops"]),
            backend_name="benchmark_simulated",
            is_simulated=True,
            is_correct=None,
        )


def build_inference_backend(
    mode: str = "auto",
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    small_model_override: Optional[str] = None,
    large_model_override: Optional[str] = None,
    paths: ProjectPaths = ProjectPaths(),
) -> InferenceBackend:
    """Instantiate the requested runtime inference backend."""
    resolved_url = (api_base_url or os.getenv("ROUTER_API_BASE_URL", "")).strip()
    resolved_key = (api_key or os.getenv("ROUTER_API_KEY", "")).strip()

    if mode == "openai_api":
        if not resolved_url:
            raise ValueError("api_base_url (or ROUTER_API_BASE_URL) is required for openai_api mode.")
        return OpenAICompatibleBackend(
            base_url=resolved_url,
            api_key=resolved_key,
            small_model_override=small_model_override or os.getenv("ROUTER_SMALL_MODEL"),
            large_model_override=large_model_override or os.getenv("ROUTER_LARGE_MODEL"),
        )
    if mode == "auto" and resolved_url:
        return OpenAICompatibleBackend(
            base_url=resolved_url,
            api_key=resolved_key,
            small_model_override=small_model_override or os.getenv("ROUTER_SMALL_MODEL"),
            large_model_override=large_model_override or os.getenv("ROUTER_LARGE_MODEL"),
        )
    return BenchmarkReplayBackend(paths=paths)
