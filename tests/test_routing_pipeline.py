"""Unit and integration tests for Steps 4 and 5 of Adaptive LLM Routing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_router.baselines import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    RandomRouter,
    evaluate_baselines,
)
from adaptive_router.config import (
    LARGE_MODEL_NAME,
    SMALL_MODEL_NAME,
    DataConfig,
    FeatureConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.data import generate_routing_labels, load_splits
from adaptive_router.evaluate import analyze_routing_outcomes, evaluate_held_out_test
from adaptive_router.features import (
    STRUCTURAL_FEATURE_NAMES,
    QuestionStructuralExtractor,
    build_feature_pipeline,
    validate_no_leakage_columns,
)
from adaptive_router.metrics import compute_routing_metrics
from adaptive_router.router import IntelligentRouter
from adaptive_router.train_router import train_intelligent_router


def _make_mock_comparison_df(n: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n):
        is_hard = i % 5 == 0
        q = (
            f"Question {i}: If Alice has {100 + i * 3} apples and gives 25% plus 1/2 to Bob, "
            f"how many dollars does she spend at $3.50 each?"
            if is_hard
            else f"Question {i}: Tom has {i + 2} pens and buys 3 more. How many pens?"
        )
        rows.append(
            {
                "question": q,
                "answer": "#### 10",
                "is_correct_qwen3_4b": not is_hard,
                "is_correct_qwen3_8b": True,
                "latency_seconds_qwen3_4b": 10.0,
                "latency_seconds_qwen3_8b": 20.0,
                "time_to_first_token_seconds_qwen3_4b": 0.5,
                "time_to_first_token_seconds_qwen3_8b": 1.0,
                "generated_tokens_qwen3_4b": 100,
                "generated_tokens_qwen3_8b": 150,
                "estimated_decode_flops_qwen3_4b": 1.0e12,
                "estimated_decode_flops_qwen3_8b": 2.0e12,
                "gpu_peak_allocated_gb_qwen3_4b": 3.0,
                "gpu_peak_allocated_gb_qwen3_8b": 6.0,
                "gpu_peak_reserved_gb_qwen3_4b": 4.0,
                "gpu_peak_reserved_gb_qwen3_8b": 7.0,
            }
        )
    return pd.DataFrame(rows)


def test_real_dataset_splits_have_no_leakage_or_overlap() -> None:
    paths = ProjectPaths()
    splits = load_splits(paths=paths, data_config=DataConfig(val_size=0.2, random_seed=42), include_test=True)
    assert len(splits.train) == 800
    assert len(splits.val) == 200
    assert len(splits.test) == 300

    q_train = set(splits.train["question"])
    q_val = set(splits.val["question"])
    q_test = set(splits.test["question"])
    assert q_train.isdisjoint(q_val)
    assert q_train.isdisjoint(q_test)
    assert q_val.isdisjoint(q_test)


def test_generate_routing_labels() -> None:
    df = _make_mock_comparison_df(10)
    labels = generate_routing_labels(df)
    assert labels.dtype in (np.int32, np.int64)
    assert labels.tolist() == [0, 1, 1, 1, 1, 0, 1, 1, 1, 1]


def test_step4_baselines_and_metrics() -> None:
    df = _make_mock_comparison_df(20)
    questions = df["question"].tolist()

    always_small = AlwaysSmallRouter()
    always_large = AlwaysLargeRouter()
    random_a = RandomRouter(seed=42, small_probability=0.5)
    random_b = RandomRouter(seed=42, small_probability=0.5)

    assert always_small.route_mask(questions).all()
    assert not always_large.route_mask(questions).any()
    assert np.array_equal(random_a.route_mask(questions), random_b.route_mask(questions))

    assert always_small.route_models(questions) == [SMALL_MODEL_NAME] * 20
    assert always_large.route_models(questions) == [LARGE_MODEL_NAME] * 20

    summary_df, _ = evaluate_baselines(df, routing_config=RoutingConfig(random_seed=42))
    assert list(summary_df["policy_name"]) == ["always_small", "always_large", "random_seed_42"]

    small_row = summary_df.loc[summary_df["policy_name"] == "always_small"].iloc[0]
    large_row = summary_df.loc[summary_df["policy_name"] == "always_large"].iloc[0]
    assert small_row["accuracy"] == pytest.approx(0.80)
    assert small_row["small_model_usage_pct"] == pytest.approx(100.0)
    assert small_row["mean_latency_seconds"] == pytest.approx(10.0)
    assert small_row["latency_reduction_pct_vs_large"] == pytest.approx(50.0)
    assert small_row["flops_reduction_pct_vs_large"] == pytest.approx(50.0)

    assert large_row["accuracy"] == pytest.approx(1.0)
    assert large_row["large_model_usage_pct"] == pytest.approx(100.0)
    assert large_row["mean_latency_seconds"] == pytest.approx(20.0)


def test_compute_routing_metrics_rejects_mismatched_length() -> None:
    df = _make_mock_comparison_df(5)
    with pytest.raises(ValueError, match="must match DataFrame rows"):
        compute_routing_metrics(df, np.array([True, False]), policy_name="bad")


def test_leakage_guard_and_feature_extraction() -> None:
    validate_no_leakage_columns(["question"])
    with pytest.raises(ValueError, match="Leakage detected"):
        validate_no_leakage_columns(["question", "answer"])
    with pytest.raises(ValueError, match="Leakage detected"):
        validate_no_leakage_columns(["question", "is_correct_qwen3_4b"])
    with pytest.raises(ValueError, match="disallowed columns"):
        validate_no_leakage_columns(["question", "unknown_col"])

    extractor = QuestionStructuralExtractor()
    feats = extractor.transform(
        [
            "",
            "Alice has 1,200 apples and spends $4.50 on 25% of 1/2 a pie. Total?",
        ]
    )
    assert feats.shape == (2, len(STRUCTURAL_FEATURE_NAMES))
    assert np.all(feats[0] == 0.0)
    # Second question has 4 numbers (1200, 4.50, 25, 1, 2 -> regex finds 5 numbers: 1,200; 4.50; 25; 1; 2)
    assert feats[1, 4] == 5.0
    assert feats[1, 8] == 1.0  # has_decimal
    assert feats[1, 9] == 1.0  # has_fraction
    assert feats[1, 10] == 1.0  # has_percentage
    assert feats[1, 11] == 1.0  # has_currency_or_units

    pipe = build_feature_pipeline(FeatureConfig(tfidf_min_df=1))
    mat = pipe.fit_transform(
        [
            "Bob has 2 cats and 3 dogs.",
            "Sue buys 10 apples for $5.",
        ]
    )
    assert mat.shape[0] == 2


def test_step5_training_persistence_and_inference(tmp_path: Path) -> None:
    df = _make_mock_comparison_df(50)
    train_csv = tmp_path / "train.csv"
    missing_test_csv = tmp_path / "nonexistent_test.csv"
    df.to_csv(train_csv, index=False)

    paths = ProjectPaths(
        root=tmp_path,
        train_results_csv=train_csv,
        test_results_csv=missing_test_csv,  # Proves training never reads the test CSV
        artifacts_dir=tmp_path / "artifacts",
        results_dir=tmp_path / "results",
    )

    result = train_intelligent_router(
        paths=paths,
        data_config=DataConfig(val_size=0.2, random_seed=42),
        routing_config=RoutingConfig(random_seed=42),
        feature_config=FeatureConfig(tfidf_min_df=1, tfidf_max_features=200),
        training_config=RouterTrainingConfig(classifier_c=1.0, cv_folds=3, default_threshold=0.75),
        threshold=0.75,
    )

    assert result.model_path.is_file()
    assert result.metadata_path.is_file()
    assert result.threshold_sweep_path.is_file()
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["default_threshold"] == pytest.approx(0.75)

    router = IntelligentRouter.from_artifacts(
        model_path=result.model_path,
        metadata_path=result.metadata_path,
    )
    sample_questions = [
        "Tom has 3 pens and buys 2 more. How many pens?",
        "Alice has 500 apples and gives 25% plus 1/2 to Bob at $3.50 each?",
    ]
    probs = router.predict_small_confidence(sample_questions)
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Threshold extremes deterministically force all-small or all-large routing.
    assert router.route_mask(sample_questions, threshold=0.0).all()
    assert not router.route_mask(sample_questions, threshold=1.0).any()

    decision = router.route_single(sample_questions[0], threshold=0.0)
    assert decision.selected_model == SMALL_MODEL_NAME
    assert decision.use_small_model is True

    with pytest.raises(ValueError, match="within"):
        router.set_threshold(1.5)


def test_step6_held_out_evaluation_and_outcome_breakdown(tmp_path: Path) -> None:
    train_df = _make_mock_comparison_df(50)
    test_df = _make_mock_comparison_df(25)
    # Give test rows distinct questions and an explicit routing_outcome_category column.
    test_df["question"] = [f"Test {q}" for q in test_df["question"]]
    test_df["routing_outcome_category"] = np.where(
        test_df["is_correct_qwen3_4b"], "both_correct", "only_large_correct"
    )

    train_csv = tmp_path / "train.csv"
    test_csv = tmp_path / "test.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    paths = ProjectPaths(
        root=tmp_path,
        train_results_csv=train_csv,
        test_results_csv=test_csv,
        artifacts_dir=tmp_path / "artifacts",
        results_dir=tmp_path / "results",
    )

    train_intelligent_router(
        paths=paths,
        data_config=DataConfig(val_size=0.2, random_seed=42),
        routing_config=RoutingConfig(random_seed=42),
        feature_config=FeatureConfig(tfidf_min_df=1, tfidf_max_features=200),
        training_config=RouterTrainingConfig(classifier_c=1.0, cv_folds=3, default_threshold=0.75),
        threshold=0.75,
    )

    eval_result = evaluate_held_out_test(
        paths=paths,
        data_config=DataConfig(val_size=0.2, random_seed=42),
        routing_config=RoutingConfig(random_seed=42),
        training_config=RouterTrainingConfig(threshold_grid_points=5),
        generate_plot=True,
    )

    assert eval_result.test_size == 25
    assert eval_result.threshold == pytest.approx(0.75)
    assert eval_result.comparison_csv_path.is_file()
    assert eval_result.evaluation_json_path.is_file()
    assert eval_result.outcome_breakdown_csv_path.is_file()
    assert eval_result.predictions_csv_path.is_file()
    assert eval_result.threshold_sweep_csv_path.is_file()
    assert eval_result.pareto_plot_path is not None and eval_result.pareto_plot_path.is_file()

    comp_df = pd.read_csv(eval_result.comparison_csv_path)
    assert list(comp_df["policy_name"]) == [
        "always_small",
        "always_large",
        "random_seed_42",
        "intelligent_router_th_0.75",
    ]

    preds_df = pd.read_csv(eval_result.predictions_csv_path)
    assert len(preds_df) == 25

    outcome_df = pd.read_csv(eval_result.outcome_breakdown_csv_path)
    assert int(outcome_df["count"].sum()) == 25
    assert set(outcome_df["routing_outcome_category"]) == {"both_correct", "only_large_correct"}

    # Verify analyze_routing_outcomes also derives categories when column is absent.
    derived_df = analyze_routing_outcomes(
        df=test_df.drop(columns=["routing_outcome_category"]),
        route_to_small=np.ones(len(test_df), dtype=bool),
        small_probs=np.full(len(test_df), 0.9),
    )
    assert int(derived_df["count"].sum()) == 25


def test_live_inference_dispatch_and_api(tmp_path: Path) -> None:
    import httpx
    from fastapi.testclient import TestClient

    from adaptive_router.inference import OpenAICompatibleBackend
    from adaptive_router.server import create_app

    # 1. Test OpenAICompatibleBackend with mocked HTTP transport
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"Mock answer from {body['model']}: 42"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 50},
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    backend = OpenAICompatibleBackend(
        base_url="http://mock-llm.local/v1",
        api_key="test-key",
        client=mock_client,
    )

    router = IntelligentRouter.from_artifacts()
    res_small = router.route_and_infer(
        "Tom has 3 pens and buys 2 more. How many pens?",
        backend=backend,
        threshold=0.0,
    )
    assert res_small.decision.selected_model == SMALL_MODEL_NAME
    assert "Mock answer from Qwen/Qwen3-4B" in res_small.response.answer_text
    assert res_small.response.generated_tokens == 50
    assert res_small.flops_reduction_pct > 0.0

    res_large = router.route_and_infer(
        "Tom has 3 pens and buys 2 more. How many pens?",
        backend=backend,
        threshold=1.0,
    )
    assert res_large.decision.selected_model == LARGE_MODEL_NAME

    # 2. Test FastAPI endpoints (UI, health, examples, analytics, infer)
    app = create_app()
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["status"] == "ok"
    assert len(client.get("/api/examples").json()["examples"]) > 0
    assert "test_comparison" in client.get("/api/analytics").json()

    infer_resp = client.post(
        "/api/infer",
        json={
            "question": "Tom has 3 pens and buys 2 more. How many pens?",
            "threshold": 0.90,
            "backend_mode": "benchmark_replay",
        },
    )
    assert infer_resp.status_code == 200
    payload = infer_resp.json()
    assert payload["decision"]["selected_model"] in (SMALL_MODEL_NAME, LARGE_MODEL_NAME)
    assert payload["response"]["latency_seconds"] > 0

    # 3. Verify trivial short queries route to small model at default threshold
    trivial = router.route_single("1+1")
    assert trivial.use_small_model is True
    assert trivial.selected_model == SMALL_MODEL_NAME
    assert trivial.small_model_confidence >= 0.95

    # 4. Verify URL normalization and validation in OpenAICompatibleBackend
    normalized = OpenAICompatibleBackend(base_url="localhost:11434/v1")
    assert normalized.base_url == "http://localhost:11434/v1"
    with pytest.raises(ValueError, match="http://"):
        OpenAICompatibleBackend(base_url="not_a_url")
