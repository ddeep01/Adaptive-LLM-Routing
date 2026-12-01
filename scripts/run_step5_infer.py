"""CLI runner for Step 5: Inference-time routing using the saved intelligent router."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adaptive_router.config import ProjectPaths
from adaptive_router.logging_utils import setup_logging
from adaptive_router.router import IntelligentRouter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 5: Route raw questions to Qwen3-4B or Qwen3-8B using saved router."
    )
    parser.add_argument(
        "--question",
        action="append",
        dest="questions",
        help="Raw question text to route. May be supplied multiple times.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="Optional UTF-8 text file containing one question per line.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional confidence threshold override in [0.0, 1.0] (uses saved default if omitted).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional path to trained router joblib artifact.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Optional path to router metadata JSON.",
    )
    parser.add_argument(
        "--original",
        action="store_true",
        help="Use original v1 artifact instead of improved v2 artifact.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(name="step5_infer")
    paths = ProjectPaths()

    questions: list[str] = list(args.questions or [])
    if args.input_file is not None:
        if not args.input_file.is_file():
            raise FileNotFoundError(f"Input file not found: {args.input_file}")
        file_lines = [
            line.strip()
            for line in args.input_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        questions.extend(file_lines)

    if not questions:
        raise ValueError("Provide at least one question via --question or --input-file.")

    use_improved = (not args.original) and paths.improved_router_model_path.is_file()
    router = IntelligentRouter.from_artifacts(
        model_path=args.model_path or (paths.improved_router_model_path if use_improved else paths.router_model_path),
        metadata_path=args.metadata_path or (paths.improved_router_metadata_path if use_improved else paths.router_metadata_path),
        threshold=args.threshold,
    )
    decisions = router.route(questions)
    logger.info("Routed %d question(s) using threshold=%.3f", len(decisions), router.threshold)
    print(json.dumps([d.to_dict() for d in decisions], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
