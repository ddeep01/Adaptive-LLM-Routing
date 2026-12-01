"""Unit and integration tests for Adaptive LLM Routing (original + improved pipeline)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_router.baselines import (
    AlwaysLargeRouter,
    AlwaysSmallRouter,
    LengthBasedRouter,
    MatchedRandomRouter,
    OracleRouter,
    RandomRouter,
    StructuralComplexityRouter,
    evaluate_baselines,
    evaluate_matched_random,
)
from adaptive_router.config import (
    LARGE_MODEL_NAME,
    SMALL_MODEL_NAME,
    STANDARD_LABEL_CONVENTION,
    DataConfig,
    FeatureConfig,
    ProjectPaths,
    RouterTrainingConfig,
    RoutingConfig,
)
from adaptive_router.data import (
    audit_comparison_datasets,
    generate_routing_labels,
    generate_routing_targets,
    load_splits,
    normalize_boolean_series,
    normalize_boolean_value,
    validate_comparison_dataframe,
)
from adaptive_router.evaluate import analyze_routing_outcomes, evaluate_held_out_test
from adaptive_router.features import (
    IMPROVED_STRUCTURAL_FEATURE_NAMES,
    MATH_COMPLEXITY_FEATURE_NAMES,
    STRUCTURAL_FEATURE_NAMES,
    MathComplexityExtractor,
    QuestionStructuralExtractor,
    build_feature_pipeline,
    validate_no_leakage_columns,
)
from adaptive_router.metrics import compute_routing_metrics, paired_accuracy_comparison
from adaptive_router.router import IntelligentRouter, is_elementary_arithmetic_expression
from adaptive_router.server import RouterWebApp
from adaptive_router.train_router import (
    optimize_threshold_on_validation,
    train_intelligent_router,
)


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

    report, dist_df = audit_comparison_datasets(paths=paths)
    assert report["exact_train_test_question_overlap"] == 0
    assert report["normalized_train_test_question_overlap"] == 0
    assert int(dist_df[dist_df["split"] == "test_300"]["count"].sum()) == 300


def test_boolean_normalization_and_data_validation() -> None:
    assert normalize_boolean_value("False") is False
    assert normalize_boolean_value("0") is False
    assert normalize_boolean_value("true") is True
    assert normalize_boolean_value(1) is True
    assert normalize_boolean_value(0) is False

    s = normalize_boolean_series(pd.Series(["True", "False", "0", "1", True, False]))
    assert s.tolist() == [True, False, False, True, True, False]

    with pytest.raises(ValueError):
        normalize_boolean_series(pd.Series(["True", "maybe"]))
    with pytest.raises(ValueError):
        normalize_boolean_series(pd.Series([True, None]))

    df = _make_mock_comparison_df(5)
    bad_empty = df.iloc[0:0]
    with pytest.raises(ValueError, match="empty"):
        validate_comparison_dataframe(bad_empty)

    bad_lat = df.copy()
    bad_lat.loc[0, "latency_seconds_qwen3_4b"] = -1.0
    with pytest.raises(ValueError, match="non-positive"):
        validate_comparison_dataframe(bad_lat)

    bad_q = df.copy()
    bad_q.loc[0, "question"] = "   "
    with pytest.raises(ValueError, match="empty strings"):
        validate_comparison_dataframe(bad_q)


def test_duplicate_and_overlap_detection(tmp_path: Path) -> None:
    df_train = _make_mock_comparison_df(10)
    df_test = _make_mock_comparison_df(5)
    df_train.loc[1, "question"] = df_train.loc[0, "question"]  # duplicate inside train

    tr_csv = tmp_path / "train.csv"
    te_csv = tmp_path / "test.csv"
    df_train.to_csv(tr_csv, index=False)
    df_test.to_csv(te_csv, index=False)

    paths = ProjectPaths(root=tmp_path, train_results_csv=tr_csv, test_results_csv=te_csv)
    with pytest.raises(RuntimeError, match="overlap"):
        load_splits(paths=paths, include_test=True)


def test_generate_routing_labels_and_alternative_targets() -> None:
    df = _make_mock_comparison_df(10)
    labels = generate_routing_labels(df)
    assert labels.dtype in (np.int32, np.int64)
    assert labels.tolist() == [0, 1, 1, 1, 1, 0, 1, 1, 1, 1]

    # Add a both_wrong row and an only_small_correct row
    df_mixed = df.iloc[:4].copy()
    df_mixed.loc[0, ["is_correct_qwen3_4b", "is_correct_qwen3_8b"]] = [True, True]   # both_correct -> 1
    df_mixed.loc[1, ["is_correct_qwen3_4b", "is_correct_qwen3_8b"]] = [False, True]  # only_large_correct -> 0
    df_mixed.loc[2, ["is_correct_qwen3_4b", "is_correct_qwen3_8b"]] = [True, False]  # only_small_correct -> 1
    df_mixed.loc[3, ["is_correct_qwen3_4b", "is_correct_qwen3_8b"]] = [False, False] # both_wrong -> 1 (escalation_benefit)

    esc = generate_routing_targets(df_mixed, strategy="escalation_benefit")
    assert esc["y_route_small"].tolist() == [1, 0, 1, 1]

    cs = generate_routing_targets(df_mixed, strategy="cost_sensitive", lambda_cost=0.10, cost_metric="flops")
    assert cs["y_route_small"].tolist() == [1, 0, 1, 1]
    assert cs["cost_scale"] > 0.0
    assert np.all(cs["sample_weights"] > 0.0)


def test_step4_baselines_matched_random_and_oracle() -> None:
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
    assert small_row["accuracy"] == pytest.approx(0.80)
    assert small_row["latency_reduction_pct_vs_large"] == pytest.approx(50.0)
    assert small_row["flops_reduction_pct_vs_large"] == pytest.approx(50.0)

    # Matched random (exact k=7 across 30 seeds)
    mr = MatchedRandomRouter(target_small_count=7, seed=10)
    assert int(mr.route_mask(questions).sum()) == 7
    mr_df, mr_sum = evaluate_matched_random(df, target_small_count=7, n_seeds=30)
    assert len(mr_df) == 30
    assert mr_sum["target_small_count"] == 7

    # Length & Structural Complexity & Oracle
    len_r = LengthBasedRouter.tune_on_validation(df, allowed_accuracy_loss=0.05)
    assert len(len_r.route_mask(questions)) == 20
    sc_r = StructuralComplexityRouter.fit_and_tune(df, df, allowed_accuracy_loss=0.05)
    assert len(sc_r.route_mask(questions)) == 20
    oracle = OracleRouter()
    assert oracle.route_mask(df).sum() == 16  # 16 both_correct, 4 only_large_correct


def test_manual_metrics_and_paired_comparison() -> None:
    df = _make_mock_comparison_df(4)
    # Row 0 is hard (4B=False, 8B=True), rows 1-3 are easy (4B=True, 8B=True)
    # Route row 0 to 8B (False), row 1 to 8B (False), rows 2-3 to 4B (True)
    mask = np.array([False, False, True, True])
    m = compute_routing_metrics(df, mask, policy_name="manual_check")
    assert m.correct_answers == 4
    assert m.accuracy == pytest.approx(1.0)
    assert m.small_model_usage_count == 2
    assert m.mean_latency_seconds == pytest.approx((20 + 20 + 10 + 10) / 4)
    assert m.flops_reduction_pct_vs_large == pytest.approx(25.0)

    stat = paired_accuracy_comparison([True, True, False, True], [True, False, False, True])
    assert stat["diff_a_minus_b"] == pytest.approx(0.25)
    assert stat["a_only_correct"] == 1
    assert stat["b_only_correct"] == 0

    with pytest.raises(ValueError, match="must match DataFrame rows"):
        compute_routing_metrics(df, np.array([True, False]), policy_name="bad")


def test_leakage_guard_and_improved_feature_extraction() -> None:
    validate_no_leakage_columns(["question"])
    with pytest.raises(ValueError, match="Leakage detected"):
        validate_no_leakage_columns(["question", "answer"])
    with pytest.raises(ValueError, match="Leakage detected"):
        validate_no_leakage_columns(["question", "is_correct_qwen3_4b"])
    with pytest.raises(ValueError, match="disallowed columns"):
        validate_no_leakage_columns(["question", "unknown_col"])

    ext_legacy = QuestionStructuralExtractor(improved=False)
    feats_legacy = ext_legacy.transform(["", "Alice has 1,200 apples and spends $4.50 on 25% of 1/2 a pie. Total?"])
    assert feats_legacy.shape == (2, len(STRUCTURAL_FEATURE_NAMES))
    assert np.all(feats_legacy[0] == 0.0)

    ext_imp = QuestionStructuralExtractor(improved=True)
    math_ext = MathComplexityExtractor()
    extreme_questions = [
        "",
        "x",
        "1e999999999999999999999999999999999999 + -42.5 + 1/3 + 20% + $9.99",
        "If Bob walks 10 miles at 5 mph then buys 3 boxes of 12 pens each, how many pens total? " * 40,
    ]
    f_imp = ext_imp.transform(extreme_questions)
    f_math = math_ext.transform(extreme_questions)
    assert f_imp.shape == (4, len(IMPROVED_STRUCTURAL_FEATURE_NAMES))
    assert f_math.shape == (4, len(MATH_COMPLEXITY_FEATURE_NAMES))
    assert np.all(np.isfinite(f_imp))
    assert np.all(np.isfinite(f_math))
    assert np.all(f_imp[0] == 0.0)
    assert np.all(f_math[0] == 0.0)

    pipe = build_feature_pipeline(
        FeatureConfig(
            tfidf_min_df=1,
            include_char_tfidf=True,
            char_min_df=1,
            use_improved_structural=True,
            include_math_features=True,
        )
    )
    mat = pipe.fit_transform(["Bob has 2 cats and 3 dogs.", "Sue buys 10 apples for $5."])
    assert mat.shape[0] == 2


def test_training_calibration_auto_threshold_and_reproducibility(tmp_path: Path) -> None:
    df = _make_mock_comparison_df(60)
    train_csv = tmp_path / "train.csv"
    missing_test_csv = tmp_path / "nonexistent_test.csv"
    df.to_csv(train_csv, index=False)

    paths = ProjectPaths(
        root=tmp_path,
        train_results_csv=train_csv,
        test_results_csv=missing_test_csv,
        artifacts_dir=tmp_path / "artifacts",
        results_dir=tmp_path / "results",
        improved_artifacts_dir=tmp_path / "artifacts_improved",
        improved_results_dir=tmp_path / "results_improved",
    )

    result = train_intelligent_router(
        paths=paths,
        data_config=DataConfig(val_size=0.2, random_seed=42),
        routing_config=RoutingConfig(random_seed=42),
        feature_config=FeatureConfig(include_word_tfidf=False, use_improved_structural=True),
        training_config=RouterTrainingConfig(
            classifier_type="logistic_regression",
            classifier_c=0.5,
            class_weight=None,
            calibration_method="sigmoid",
            label_strategy="escalation_benefit",
            cv_folds=3,
            allowed_accuracy_loss=0.05,
        ),
        auto_optimize_threshold=True,
        save_to_improved=True,
    )

    assert result.model_path.is_file()
    assert result.metadata_path.is_file()
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["label_convention"] == STANDARD_LABEL_CONVENTION
    assert metadata["is_calibrated"] is True

    router = IntelligentRouter.from_artifacts(
        model_path=result.model_path,
        metadata_path=result.metadata_path,
    )
    sample_questions = [
        "Tom has 3 pens and buys 2 more. How many pens?",
        "Alice has 500 apples and gives 25% plus 1/2 to Bob at $3.50 each?",
    ]
    probs_1 = router.predict_small_confidence(sample_questions)
    probs_2 = router.predict_small_confidence(sample_questions)
    assert np.allclose(probs_1, probs_2)
    assert np.all((probs_1 >= 0.0) & (probs_1 <= 1.0))

    # Batch and single-question consistency
    batch_decisions = router.route(sample_questions)
    single_0 = router.route_single(sample_questions[0])
    single_1 = router.route_single(sample_questions[1])
    assert batch_decisions[0].selected_model == single_0.selected_model
    assert batch_decisions[1].classifier_score == pytest.approx(single_1.classifier_score)
    assert single_0.calibrated_probability == pytest.approx(single_0.classifier_score)

    # Threshold boundary & invalid threshold rejection
    assert router.route_mask(sample_questions, threshold=0.0).all()
    assert not router.route_mask(sample_questions, threshold=1.0).any()
    for bad_th in (-0.1, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            router.set_threshold(bad_th)  # type: ignore[arg-type]

    # Empty list & empty question handling
    assert router.route([]) == []
    empty_dec = router.route_single("   ")
    assert empty_dec.use_small_model is False
    assert empty_dec.routing_reason == "empty_question_escalate_to_large"

    # Reject inverted label convention in metadata
    bad_meta = tmp_path / "bad_meta.json"
    bad_meta.write_text(json.dumps({"label_convention": "0=route_to_small"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible label convention"):
        IntelligentRouter.from_artifacts(model_path=result.model_path, metadata_path=bad_meta)

    with pytest.raises(FileNotFoundError):
        IntelligentRouter.from_artifacts(model_path=tmp_path / "does_not_exist.joblib")

    # Optimization helper check
    opt = optimize_threshold_on_validation(df.iloc[:12], np.linspace(0.2, 0.9, 12), allowed_accuracy_loss=0.0)
    assert 0.0 <= opt["selected_threshold"] <= 1.0


def test_step6_held_out_evaluation_and_outcome_breakdown(tmp_path: Path) -> None:
    train_df = _make_mock_comparison_df(50)
    test_df = _make_mock_comparison_df(25)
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

    derived_df = analyze_routing_outcomes(
        df=test_df.drop(columns=["routing_outcome_category"]),
        route_to_small=np.ones(len(test_df), dtype=bool),
        small_probs=np.full(len(test_df), 0.9),
    )
    assert int(derived_df["count"].sum()) == 25


def test_live_inference_dispatch_and_web_ui() -> None:
    import httpx
    from adaptive_router.inference import OpenAICompatibleBackend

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

    router = IntelligentRouter.from_artifacts(prefer_improved=True)
    res_small = router.route_and_infer(
        "Tom has 3 pens and buys 2 more. How many pens?",
        backend=backend,
        threshold=0.0,
    )
    assert res_small.decision.selected_model == SMALL_MODEL_NAME
    assert "Mock answer from Qwen/Qwen3-4B" in res_small.response.answer_text
    assert res_small.flops_reduction_pct > 0.0

    res_large = router.route_and_infer(
        "Tom has 3 pens and buys 2 more. How many pens?",
        backend=backend,
        threshold=1.0,
    )
    assert res_large.decision.selected_model == LARGE_MODEL_NAME

    # Short heuristic disabled by default; never fabricates 0.95 calibrated probability
    short_hard = router.route_single("Prove the prime number theorem.")
    assert short_hard.heuristic_applied is False
    assert is_elementary_arithmetic_expression("Prove the prime number theorem.") is False
    assert is_elementary_arithmetic_expression("1+1") is True

    # Explicit arithmetic fast path only hits elementary arithmetic and preserves real model score
    fast_router = IntelligentRouter.from_artifacts(prefer_improved=True, enable_arithmetic_fast_path=True)
    arith_dec = fast_router.route_single("What is 25 * 4?")
    assert arith_dec.heuristic_applied is True
    assert arith_dec.use_small_model is True
    assert arith_dec.calibrated_probability is None

    # Web UI API checks
    web = RouterWebApp()
    code, _, html_bytes = web.handle_get("/")
    assert code == 200 and b"Adaptive LLM Routing" in html_bytes
    code, _, health_bytes = web.handle_get("/api/health")
    assert code == 200 and json.loads(health_bytes)["status"] == "ok"
    code, _, ex_bytes = web.handle_get("/api/examples")
    assert code == 200 and len(json.loads(ex_bytes)["examples"]) > 0
    code, _, analytics_bytes = web.handle_get("/api/analytics")
    analytics = json.loads(analytics_bytes)
    assert code == 200
    assert len(analytics["original_vs_improved"]) == 2
    assert len(analytics["available_plots"]) == 17

    # Simulated custom question must report is_simulated=True and is_correct=None
    code, _, infer_bytes = web.handle_post(
        "/api/infer",
        json.dumps({"question": "Bob has 4 apples and eats 1.", "backend_mode": "benchmark_replay"}).encode("utf-8"),
    )
    assert code == 200
    infer_payload = json.loads(infer_bytes)
    assert infer_payload["response"]["is_simulated"] is True
    assert infer_payload["response"]["is_correct"] is None

    # URL validation
    normalized = OpenAICompatibleBackend(base_url="localhost:11434/v1")
    assert normalized.base_url == "http://localhost:11434/v1"
    with pytest.raises(ValueError, match="http://"):
        OpenAICompatibleBackend(base_url="not_a_url")
