"""Zero-dependency HTTP web server and testable API handler for Adaptive LLM Routing UI."""

from __future__ import annotations

import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import pandas as pd

from adaptive_router.config import ProjectPaths
from adaptive_router.inference import build_inference_backend
from adaptive_router.router import IntelligentRouter

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _sanitize_value(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        v = v.item()
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
    return v


def _sanitize_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: _sanitize_value(v) for k, v in rec.items()} for rec in df.to_dict(orient="records")]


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


class RouterWebApp:
    """Testable, framework-free HTTP request handler logic for the Adaptive Router UI."""

    def __init__(self, paths: ProjectPaths = ProjectPaths()) -> None:
        self.paths = paths
        self.router = IntelligentRouter.from_artifacts(
            prefer_improved=True,
            model_path=(
                paths.improved_router_model_path
                if paths.improved_router_model_path.is_file()
                else paths.router_model_path
            ),
            metadata_path=(
                paths.improved_router_metadata_path
                if paths.improved_router_metadata_path.is_file()
                else paths.router_metadata_path
            ),
        )
        self.sample_questions = _load_sample_questions(paths)

    def _read_csv_if_exists(self, path: Path) -> list[dict[str, Any]]:
        return _sanitize_records(pd.read_csv(path)) if path.is_file() else []

    def _read_json_if_exists(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def handle_get(self, raw_path: str) -> tuple[int, str, bytes]:
        parsed = urlparse(raw_path).path
        if parsed == "/":
            if not STATIC_INDEX_PATH.is_file():
                return 404, "text/plain; charset=utf-8", b"UI index.html not found."
            return 200, "text/html; charset=utf-8", STATIC_INDEX_PATH.read_bytes()

        if parsed.startswith("/plots/"):
            plot_name = Path(parsed.removeprefix("/plots/")).name
            plot_file = (self.paths.improved_results_dir / "plots" / plot_name).resolve()
            plots_root = (self.paths.improved_results_dir / "plots").resolve()
            if plot_file.parent == plots_root and plot_file.is_file() and plot_file.suffix == ".png":
                return 200, "image/png", plot_file.read_bytes()
            return 404, "application/json", json.dumps({"detail": "Plot not found"}).encode("utf-8")

        if parsed == "/api/health":
            payload = {
                "status": "ok",
                "small_model_name": self.router.small_model_name,
                "large_model_name": self.router.large_model_name,
                "default_threshold": self.router.threshold,
                "is_calibrated": self.router.is_calibrated,
                "metadata": self.router.metadata,
            }
            return 200, "application/json", json.dumps(payload).encode("utf-8")

        if parsed == "/api/examples":
            return 200, "application/json", json.dumps({"examples": self.sample_questions}).encode("utf-8")

        if parsed == "/api/analytics":
            imp = self.paths.improved_results_dir
            orig = self.paths.results_dir
            plots_dir = imp / "plots"
            plot_files = sorted(p.name for p in plots_dir.glob("*.png")) if plots_dir.is_dir() else []

            payload = {
                "default_threshold": self.router.threshold,
                "is_calibrated": self.router.is_calibrated,
                "selected_config": self._read_json_if_exists(imp / "selected_router_config.json"),
                "original_vs_improved": self._read_csv_if_exists(imp / "original_vs_improved_comparison.csv"),
                "final_policy_comparison": self._read_csv_if_exists(imp / "final_policy_comparison.csv"),
                "test_comparison": self._read_csv_if_exists(
                    imp / "final_policy_comparison.csv"
                    if (imp / "final_policy_comparison.csv").is_file()
                    else orig / "step6_test_comparison.csv"
                ),
                "val_threshold_sweep": self._read_csv_if_exists(
                    imp / "validation_threshold_sweep.csv"
                    if (imp / "validation_threshold_sweep.csv").is_file()
                    else orig / "step5_val_threshold_sweep.csv"
                ),
                "test_threshold_sweep": self._read_csv_if_exists(
                    imp / "test_threshold_sweep_diagnostic.csv"
                    if (imp / "test_threshold_sweep_diagnostic.csv").is_file()
                    else orig / "step6_test_threshold_sweep.csv"
                ),
                "outcome_breakdown": self._read_csv_if_exists(
                    imp / "final_outcome_breakdown.csv"
                    if (imp / "final_outcome_breakdown.csv").is_file()
                    else orig / "step6_test_outcome_breakdown.csv"
                ),
                "statistical_comparison": self._read_csv_if_exists(imp / "statistical_comparison.csv"),
                "router_overhead": self._read_csv_if_exists(imp / "router_overhead_results.csv"),
                "evaluation_summary": self._read_json_if_exists(
                    imp / "final_test_evaluation.json"
                    if (imp / "final_test_evaluation.json").is_file()
                    else orig / "step6_test_evaluation.json"
                ),
                "available_plots": plot_files,
            }
            return 200, "application/json", json.dumps(payload).encode("utf-8")

        return 404, "application/json", json.dumps({"detail": "Not found"}).encode("utf-8")

    def handle_post(self, raw_path: str, body: bytes) -> tuple[int, str, bytes]:
        parsed = urlparse(raw_path).path
        if parsed != "/api/infer":
            return 404, "application/json", json.dumps({"detail": "Not found"}).encode("utf-8")

        try:
            req = json.loads(body.decode("utf-8") if body else "{}")
        except json.JSONDecodeError as exc:
            return 400, "application/json", json.dumps({"detail": f"Invalid JSON: {exc}"}).encode("utf-8")

        question = str(req.get("question", "")).strip()
        if not question:
            return 400, "application/json", json.dumps({"detail": "question must be non-empty."}).encode("utf-8")

        threshold: Optional[float] = req.get("threshold")
        backend_mode = str(req.get("backend_mode", "auto"))
        max_tokens = int(req.get("max_tokens", 512))
        temperature = float(req.get("temperature", 0.0))

        try:
            backend = build_inference_backend(
                mode=backend_mode,
                api_base_url=req.get("api_base_url"),
                api_key=req.get("api_key"),
                small_model_override=req.get("small_model_override"),
                large_model_override=req.get("large_model_override"),
                paths=self.paths,
            )
            result = self.router.route_and_infer(
                question=question,
                backend=backend,
                threshold=float(threshold) if threshold is not None else None,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return 200, "application/json", json.dumps(result.to_dict()).encode("utf-8")
        except ValueError as exc:
            return 400, "application/json", json.dumps({"detail": str(exc)}).encode("utf-8")
        except Exception as exc:
            return 502, "application/json", json.dumps({"detail": f"Inference dispatch failed: {exc}"}).encode("utf-8")


def create_app(paths: ProjectPaths = ProjectPaths()) -> RouterWebApp:
    """Create the RouterWebApp instance."""
    return RouterWebApp(paths=paths)


def serve(host: str = "127.0.0.1", port: int = 8000, paths: ProjectPaths = ProjectPaths()) -> None:
    """Start the threaded HTTP server for the Adaptive LLM Routing UI."""
    app = create_app(paths=paths)

    class _Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, payload: bytes) -> None:
            self.send_response(HTTPStatus(code))
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            code, ctype, payload = app.handle_get(self.path)
            self._send(code, ctype, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            code, ctype, payload = app.handle_post(self.path, body)
            self._send(code, ctype, payload)

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"Adaptive LLM Routing UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
