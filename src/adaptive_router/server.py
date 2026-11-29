"""FastAPI web server and REST API for Adaptive LLM Routing UI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from adaptive_router.config import ProjectPaths
from adaptive_router.inference import build_inference_backend
from adaptive_router.router import IntelligentRouter

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class InferRequest(BaseModel):
    """Request payload for live routing and model dispatch."""

    question: str = Field(..., min_length=1, description="Raw math/reasoning question.")
    threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Confidence threshold for routing to Qwen3-4B."
    )
    backend_mode: str = Field(
        default="auto",
        description="Runtime backend: 'auto', 'openai_api', or 'benchmark_replay'.",
    )
    api_base_url: Optional[str] = Field(default=None, description="OpenAI-compatible base URL.")
    api_key: Optional[str] = Field(default=None, description="Optional API bearer token.")
    small_model_override: Optional[str] = Field(default=None)
    large_model_override: Optional[str] = Field(default=None)
    max_tokens: int = Field(default=512, ge=16, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


def _sanitize_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = df.to_dict(orient="records")
    cleaned: list[dict[str, Any]] = []
    for rec in records:
        row: dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                row[k] = None
            else:
                row[k] = v
        cleaned.append(row)
    return cleaned


def _load_sample_questions(paths: ProjectPaths) -> list[dict[str, Any]]:
    if not paths.test_results_csv.is_file():
        return []
    df = pd.read_csv(paths.test_results_csv)
    samples: list[dict[str, Any]] = []
    target_categories = [
        ("both_correct", "Easy (Both Correct)"),
        ("only_large_correct", "Hard (Only Qwen3-8B Correct)"),
        ("only_small_correct", "Small Advantage (Only Qwen3-4B Correct)"),
        ("both_wrong", "Very Hard (Both Wrong)"),
    ]
    for cat, label in target_categories:
        subset = df[df.get("routing_outcome_category", pd.Series(dtype=str)) == cat]
        if not subset.empty:
            for _, row in subset.head(2).iterrows():
                samples.append(
                    {
                        "label": label,
                        "category": cat,
                        "question": str(row["question"]),
                        "ground_truth_answer": str(row.get("answer", "")),
                    }
                )
    return samples


def create_app(paths: ProjectPaths = ProjectPaths()) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Adaptive LLM Routing Studio",
        description="Live confidence-based routing between Qwen/Qwen3-4B and Qwen/Qwen3-8B",
        version="0.1.0",
    )

    router = IntelligentRouter.from_artifacts(
        model_path=paths.router_model_path,
        metadata_path=paths.router_metadata_path,
    )
    sample_questions = _load_sample_questions(paths)

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not STATIC_INDEX_PATH.is_file():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "small_model_name": router.small_model_name,
            "large_model_name": router.large_model_name,
            "default_threshold": router.threshold,
            "metadata": router.metadata,
        }

    @app.get("/api/examples")
    def examples() -> dict[str, Any]:
        return {"examples": sample_questions}

    @app.get("/api/analytics")
    def analytics() -> dict[str, Any]:
        comparison_csv = paths.results_dir / "step6_test_comparison.csv"
        sweep_test_csv = paths.results_dir / "step6_test_threshold_sweep.csv"
        sweep_val_csv = paths.results_dir / "step5_val_threshold_sweep.csv"
        outcome_csv = paths.results_dir / "step6_test_outcome_breakdown.csv"
        eval_json = paths.results_dir / "step6_test_evaluation.json"

        payload: dict[str, Any] = {
            "default_threshold": router.threshold,
            "test_comparison": _sanitize_records(pd.read_csv(comparison_csv))
            if comparison_csv.is_file()
            else [],
            "test_threshold_sweep": _sanitize_records(pd.read_csv(sweep_test_csv))
            if sweep_test_csv.is_file()
            else [],
            "val_threshold_sweep": _sanitize_records(pd.read_csv(sweep_val_csv))
            if sweep_val_csv.is_file()
            else [],
            "outcome_breakdown": _sanitize_records(pd.read_csv(outcome_csv))
            if outcome_csv.is_file()
            else [],
            "evaluation_summary": json.loads(eval_json.read_text(encoding="utf-8"))
            if eval_json.is_file()
            else {},
        }
        return payload

    @app.post("/api/infer")
    def infer(req: InferRequest) -> dict[str, Any]:
        try:
            backend = build_inference_backend(
                mode=req.backend_mode,
                api_base_url=req.api_base_url,
                api_key=req.api_key,
                small_model_override=req.small_model_override,
                large_model_override=req.large_model_override,
                paths=paths,
            )
            result = router.route_and_infer(
                question=req.question.strip(),
                backend=backend,
                threshold=req.threshold,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            return result.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Inference dispatch failed: {exc}") from exc

    return app
