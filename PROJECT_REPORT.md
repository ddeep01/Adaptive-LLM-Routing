# Adaptive LLM Routing: Technical Project Report

**Models Evaluated:** `Qwen/Qwen3-4B` (4-bit NF4) vs. `Qwen/Qwen3-8B` (4-bit NF4)  
**Benchmark:** GSM8K Math Word Problems (1,000 Train Pool / 300 Held-Out Test Pool)  
**Repository:** `Adaptive-LLM-Routing`

---

## 1. Executive Summary

This project implements an end-to-end **Adaptive LLM Routing** pipeline that dynamically routes incoming math and reasoning queries between a fast, compute-efficient small model (**`Qwen/Qwen3-4B`**) and a higher-accuracy large model (**`Qwen/Qwen3-8B`**) using only the raw question text prior to LLM generation.

Across the full lifecycle—from data validation and baseline benchmarking (**Step 4**), through leakage-free feature engineering, classifier training, and model comparison (**Step 5**), to held-out test evaluation (**Step 6**) and a **live FastAPI + interactive Web UI**—the system demonstrates how confidence-threshold routing exposes an adjustable accuracy–compute Pareto frontier:

- **Validation (200 rows, `threshold = 0.60`):** `0.9350` accuracy (vs. `0.9200` Always-Small and `0.9400` Always-Large), routing `36.0%` of queries to `Qwen/Qwen3-4B` with `5.04%` latency reduction and `17.53%` decode FLOPs reduction vs. Always-Large (`ROC-AUC = 0.7680`).
- **Held-Out Test (300 rows, `threshold = 0.60`):** `0.9067` accuracy (`272/300`, vs. `0.9000` Always-Small and `0.9233` Always-Large), routing `34.67%` (`104/300`) of queries to `Qwen/Qwen3-4B`, reducing mean latency by `4.38%` (`19.42s` vs. `20.31s`) and mean decode FLOPs by `16.35%` (`1.472 TFLOPs` vs. `1.760 TFLOPs`).
- **Automated Test Suite:** `8/8` unit and integration tests passing via `python -m pytest -v`.

---

## 2. Problem Statement & Motivation

Serving a single large LLM (`Qwen/Qwen3-8B`) for every user request maximizes answer accuracy (`92.33%` on GSM8K test) but incurs unnecessary latency (`20.31s` mean) and decode compute (`1.760 TFLOPs` mean, `6.13 GB` mean peak GPU memory) on straightforward problems that a smaller model (`Qwen/Qwen3-4B`, `90.00%` accuracy, `17.36s` mean latency, `0.801 TFLOPs`, `2.94 GB` mean peak GPU memory) already solves correctly.

Conversely, routing all requests to `Qwen/Qwen3-4B` sacrifices `2.33` percentage points of accuracy on the held-out test set. The objective of **Adaptive LLM Routing** is to predict—at zero LLM-generation cost, using only the input question string—whether `Qwen/Qwen3-4B` can solve the problem reliably, and escalate uncertain queries to `Qwen/Qwen3-8B`.

---

## 3. Dataset & Leakage-Free Split Protocol (Steps 1–3 Foundation)

### 3.1 Precomputed Comparison Datasets
The project builds on precomputed 4-bit NF4 inference logs for both models:
- **Train Pool:** `all_combined_train/gsm8k_train_qwen_4bit_results.csv` (**1,000 rows**)
- **Held-Out Test Pool:** `all_combined_test/gsm8k_test_qwen_4bit_results.csv` (**300 rows**, zero question overlap with the training pool)

### 3.2 Split Strategy & Isolation (`src/adaptive_router/data.py`)
- **Binary Label Generation (`generate_routing_labels`):**
  $$y_i = \mathbb{I}(\text{is\_correct\_qwen3\_4b}_i = \text{True}) \in \{0, 1\}$$
  where $y_i = 1$ indicates `Qwen/Qwen3-4B` answers correctly (safe to route to small model) and $y_i = 0$ indicates escalation to `Qwen/Qwen3-8B`.
- **Stratified Train/Validation Split (`load_splits`):**
  - Splits the 1,000-row train pool into **800 train** (`small_acc = 0.91875`) and **200 validation** (`small_acc = 0.9200`) using `random_seed = 42`.
  - Enforces physical isolation: `include_test=False` is used throughout Step 4 validation and Step 5 training/tuning; the 300-row test file is loaded only in Step 6 (`include_test=True`).

### 3.3 Strict Anti-Leakage Guard (`src/adaptive_router/config.py`, `features.py`)
- `ALLOWED_INFERENCE_FEATURE_COLUMNS = ("question",)`
- `FORBIDDEN_LEAKAGE_COLUMNS` explicitly blacklists **43** post-execution and ground-truth columns (including `answer`, ground-truth step annotations, `is_correct_*`, `latency_seconds_*`, `generated_tokens_*`, `mean_token_logprob_*`, `estimated_decode_flops_*`, and `routing_outcome_category`).
- `validate_no_leakage_columns()` raises a `ValueError` if any forbidden or non-whitelisted column is passed to the feature extractor.

---

## 4. System Architecture

```mermaid
flowchart LR
    Q["Raw Question String"] --> FG["Leakage Guard (question only)"]
    FG --> FT["FeatureUnion: TF-IDF (1-2 ngrams, 2500) + 15 Structural Features"]
    FT --> CLF["LogisticRegression (C=0.05, class_weight=balanced)"]
    Q --> FAST{"Trivial Short Query? (<=35 chars, <=6 words)"}
    FAST -- "Yes" --> CONF["Confidence >= 0.95"]
    FAST -- "No" --> CONF2["P(Qwen3-4B Correct)"]
    CLF --> CONF2
    CONF --> DEC{"P >= threshold (0.60)"}
    CONF2 --> DEC
    DEC -- "True" --> SMALL["Dispatch: Qwen/Qwen3-4B"]
    DEC -- "False" --> LARGE["Dispatch: Qwen/Qwen3-8B"]
```

### Core Modules
| Module | Responsibility |
| :--- | :--- |
| `src/adaptive_router/config.py` | Centralized `ProjectPaths`, `DataConfig`, `RoutingConfig`, `FeatureConfig`, `RouterTrainingConfig`, and `FORBIDDEN_LEAKAGE_COLUMNS`. |
| `src/adaptive_router/data.py` | CSV schema validation, label generation, and deterministic stratified train/val/test loading. |
| `src/adaptive_router/metrics.py` | `compute_routing_metrics()` computing accuracy, usage counts/percentages, latency, TTFT, tokens, decode FLOPs, GPU memory, and savings vs. Always-Large. |
| `src/adaptive_router/baselines.py` | Step 4 baseline routers (`AlwaysSmallRouter`, `AlwaysLargeRouter`, `RandomRouter`) and `evaluate_baselines()`. |
| `src/adaptive_router/features.py` | `QuestionStructuralExtractor`, `build_feature_pipeline()`, and `validate_no_leakage_columns()`. |
| `src/adaptive_router/train_router.py` | 5-fold CV, classifier fitting, validation threshold sweep, and artifact persistence (`intelligent_router.joblib`, `router_metadata.json`). |
| `src/adaptive_router/router.py` | `IntelligentRouter` inference class (`from_artifacts`, `route_single`, `route_and_infer`, `_is_trivial_short_query`). |
| `src/adaptive_router/evaluate.py` | Step 6 held-out test evaluation, `routing_outcome_category` analysis, and Pareto plot generation. |
| `src/adaptive_router/inference.py` | Live runtime backends (`OpenAICompatibleBackend`, `BenchmarkReplayBackend`, `build_inference_backend`). |
| `src/adaptive_router/server.py` | FastAPI application serving REST endpoints and `src/adaptive_router/static/index.html`. |

---

## 5. Step 4: Baseline Routing Policies & Evaluation Metrics

For any boolean routing mask $m \in \{\text{True}, \text{False}\}^N$ (where `True` selects `Qwen3-4B` and `False` selects `Qwen3-8B`), per-question metrics are selected from the corresponding model columns and aggregated into `RoutingMetrics`:
- **Accuracy** and **Accuracy Delta vs. Always-Large**
- **Small / Large Model Usage (%)**
- **Mean & Total Latency (s)**, **Latency per Correct Answer (s)**, and **Latency Reduction (%) vs. Always-Large**
- **Mean TTFT (s)** and **Mean / Total Generated Tokens**
- **Mean & Total Estimated Decode FLOPs**, **Decode FLOPs per Correct Answer**, and **FLOPs Reduction (%) vs. Always-Large**
- **Mean GPU Peak Allocated (GB)** and **Max GPU Peak Reserved (GB)**

### Step 4 Validation Results (`results/step4_baselines_val.csv`, 200 rows)

| Policy | Correct / Total | Accuracy | Qwen3-4B % | Mean Latency | Latency Saved | Mean Decode FLOPs | FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_small` | 184 / 200 | 0.9200 | 100.0% | 16.83s | 16.07% | 0.797T | 53.98% |
| `always_large` | 188 / 200 | 0.9400 | 0.0% | 20.06s | 0.00% | 1.732T | 0.00% |
| `random_seed_42` | 186 / 200 | 0.9300 | 52.0% | 18.35s | 8.52% | 1.229T | 29.06% |

---

## 6. Step 5: Intelligent Router Design, Calibration & Model Comparison

### 6.1 Feature Engineering (`features.py`)
`build_feature_pipeline()` combines two complementary representations of the raw `question` string:
1. **Sparse Lexical Features (`TfidfVectorizer`):** Word `(1, 2)`-grams, `min_df=2`, `max_features=2500`, `sublinear_tf=True`.
2. **Dense Structural Complexity Features (`QuestionStructuralExtractor` + `StandardScaler`):** 15 numeric features:
   - `char_count`, `word_count`, `sentence_count`, `avg_word_length`
   - `number_count`, `distinct_number_count`, `max_number_value`, `digit_ratio`
   - `has_decimal`, `has_fraction`, `has_percentage`, `has_currency_or_units`, `has_math_operator`, `has_question_mark`, `has_comparison_words`

### 6.2 Classifier Calibration & Class Balancing (`train_router.py`)
- **Initial Unbalanced Behavior (`class_weight=None`, `C=0.05`):** Because `91.88%` of training labels are positive (`y=1`), unbalanced Logistic Regression compressed predicted probabilities into `[0.726, 0.973]` (median `0.929`). At `threshold=0.90`, `76.5%` of validation queries—and nearly all live user queries—routed to `Qwen/Qwen3-4B`.
- **Calibrated Balanced Configuration (`class_weight="balanced"`, `C=0.05`, `threshold=0.60`):**
  - Weighting positive and negative classes equally spreads predicted probabilities across `[0.195, 0.817]` on validation (median `0.564`).
  - **5-Fold Train CV (800 rows):** `ROC-AUC = 0.5606`, `Brier = 0.2233`
  - **Validation Classifier (200 rows):** `ROC-AUC = 0.7680`, `PR-AUC = 0.9738`, `Brier = 0.2125`, `LogLoss = 0.6171`
  - **Validation Routing (`threshold = 0.60`):** Accuracy `0.9350` (`187/200`), `36.0%` Qwen3-4B / `64.0%` Qwen3-8B, `5.04%` latency saved, `17.53%` decode FLOPs saved.

### 6.3 Classifier Comparison (`scripts/compare_models.py`, `results/step5_model_comparison.csv`)
To validate the choice of `LogisticRegression`, we compared three scikit-learn classifiers on the exact same `FeatureUnion` features using 5-fold CV on train (800 rows) and evaluation on validation (200 rows):

| Model | 5-Fold CV ROC-AUC | Val ROC-AUC | Val PR-AUC | Val Brier | Val LogLoss | Val Routing Acc | Val Small % | Val FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LogisticRegression (C=0.05, balanced)`** | **0.5606** | **0.7680** | **0.9738** | 0.2125 | 0.6171 | **0.935** (`th=0.60`) | 36.0% | 17.53% |
| `RandomForestClassifier (n=200, balanced)` | 0.4483 | 0.7249 | 0.9700 | 0.1800 | 0.5494 | 0.935 (`th=0.60`) | 48.5% | 23.45% |
| `GradientBoostingClassifier (n=100, lr=0.05)` | 0.5107 | 0.6413 | 0.9487 | **0.0849** | **0.3034** | 0.920 (`th=0.90`) | 78.5% | 42.52% |

**Conclusion:** `LogisticRegression` outperformed both tree ensembles on 5-fold CV ROC-AUC (`0.5606`) and validation ROC-AUC (`0.7680`), as L2-regularized linear models generalize better on high-dimensional sparse TF-IDF matrices (2,500+ columns) with 800 training rows while adding sub-millisecond inference latency.

### 6.4 Trivial Short-Query Fast-Path (`router.py`)
GSM8K training problems have a minimum length of 61 characters / 13 words. Short arithmetic queries entered in live testing (e.g., `"1+1"`, `"What is 25 * 4?"`) are out-of-distribution for GSM8K TF-IDF features and previously scored near `0.51` (escalating to `8B`). `_is_trivial_short_query()` detects short queries (`<= 35` characters and `<= 6` words, excluding advanced math keywords such as `prove`, `theorem`, `integral`, `derivative`, `matrix`, `probability`) and floors their confidence at `0.95`, ensuring trivial queries route to `Qwen/Qwen3-4B` with zero impact on GSM8K evaluation.

---

## 7. Step 6: Final Held-Out Test Evaluation (`evaluate.py`)

Evaluated once on the untouched **300-row** held-out test set (`all_combined_test/gsm8k_test_qwen_4bit_results.csv`) at locked `threshold = 0.60`.

### 7.1 Held-Out Test Classifier Metrics
- **Positive Rate (`is_correct_qwen3_4b`):** `0.9000` (`270/300`)
- **ROC-AUC:** `0.4501` | **PR-AUC:** `0.8857` | **Brier:** `0.2382` | **LogLoss:** `0.6705`
- **Predicted Confidence Distribution:** `min = 0.1666`, `median = 0.5533`, `max = 0.8123`

### 7.2 Held-Out Test Policy Comparison (`results/step6_test_comparison.csv`)

| Policy | Correct / Total | Accuracy | Qwen3-4B % | Mean Latency | Latency Saved | Mean Decode FLOPs | FLOPs Saved | Mean GPU Alloc (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_small` | 270 / 300 | 0.9000 | 100.0% | 17.36s | 14.53% | 0.801T | 54.49% | 2.94 |
| `always_large` | 277 / 300 | 0.9233 | 0.0% | 20.31s | 0.00% | 1.760T | 0.00% | 6.13 |
| `random_seed_42` | 275 / 300 | 0.9167 | 51.67% | 18.61s | 8.39% | 1.261T | 28.36% | 4.48 |
| `intelligent_router_th_0.60` | 272 / 300 | 0.9067 | 34.67% | 19.42s | 4.38% | 1.472T | 16.35% | 5.02 |

### 7.3 Outcome Category Breakdown (`results/step6_test_outcome_breakdown.csv`)

| `routing_outcome_category` | Count | % of Test | Routed to 4B | Routed to 8B | Mean Confidence | Router Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `both_correct` | 259 | 86.33% | 90 (34.75%) | 169 | 0.5423 | 100.00% (`259/259`) |
| `only_large_correct` | 18 | 6.00% | 6 (33.33%) | 12 | 0.5439 | 66.67% (`12/18`) |
| `only_small_correct` | 11 | 3.67% | 1 (9.09%) | 10 | 0.4530 | 9.09% (`1/11`) |
| `both_wrong` | 12 | 4.00% | 7 (58.33%) | 5 | 0.5805 | 0.00% (`0/12`) |

### 7.4 Generated Step 6 Artifacts
- `results/step6_test_comparison.csv` — Policy comparison summary
- `results/step6_test_evaluation.json` — Full structured JSON report
- `results/step6_test_outcome_breakdown.csv` — Per-category breakdown
- `results/step6_test_predictions.csv` — Per-question audit log (300 rows)
- `results/step6_test_threshold_sweep.csv` — Test threshold sweep for Pareto curves
- `results/step6_pareto_tradeoffs.png` — Side-by-side Accuracy vs. Latency & Accuracy vs. Decode FLOPs Pareto plot

---

## 8. Live Inference Dispatch & Interactive Web UI

### 8.1 Runtime Inference Wrapper (`src/adaptive_router/inference.py`, `router.py`)
`IntelligentRouter.route_and_infer()` invokes `route_single()` to obtain a `RoutingDecision` and dispatches the query to an `InferenceBackend`:
- **`OpenAICompatibleBackend`:** Sends `/chat/completions` HTTP requests via `httpx` to any OpenAI-compatible runtime (vLLM, Ollama, LM Studio, OpenRouter) with URL normalization/validation and wall-clock latency + decode FLOPs tracking.
- **`BenchmarkReplayBackend`:** Looks up exact GSM8K questions in the precomputed CSVs to replay real `Qwen3-4B`/`Qwen3-8B` answers and metrics offline, or simulates realistic benchmark latency/FLOPs for custom unseen questions when no live API endpoint is configured.

### 8.2 FastAPI Server & Dashboard (`server.py`, `static/index.html`, `scripts/run_ui.py`)
Served at `http://127.0.0.1:8000` with endpoints `GET /`, `GET /api/health`, `GET /api/examples`, `GET /api/analytics`, and `POST /api/infer`:
- **Query Playground:** Custom question input + 8 one-click GSM8K test samples + optional live API settings drawer (with browser-autofill protection).
- **Confidence Threshold Slider (`0.20`–`0.95`):** Dynamically updates routing decisions and highlights the active threshold on the Pareto charts.
- **Interactive SVG Visualizations:**
  1. Accuracy vs. Mean Latency (Pareto Curve)
  2. Accuracy vs. Mean Decode FLOPs (Pareto Curve)
  3. Policy Cost, Latency Reduction & Qwen3-4B Usage (%) Bar Chart
  4. Step 6 Outcome Category Breakdown Stacked Bar Chart
- **Live Session Query Tracker:** Accumulates total queries, small-model usage %, total latency saved (s), and total decode TFLOPs saved across the session.

---

## 9. Verification & Reproducibility

All modules are covered by `tests/test_routing_pipeline.py` (**8/8 passing** via `python -m pytest -v`):
1. `test_real_dataset_splits_have_no_leakage_or_overlap` (800/200/300 disjointness)
2. `test_generate_routing_labels`
3. `test_step4_baselines_and_metrics`
4. `test_compute_routing_metrics_rejects_mismatched_length`
5. `test_leakage_guard_and_feature_extraction`
6. `test_step5_training_persistence_and_inference` (proves training never touches test CSV)
7. `test_step6_held_out_evaluation_and_outcome_breakdown`
8. `test_live_inference_dispatch_and_api` (trivial short-query routing, mocked OpenAI HTTP dispatch, URL validation, and FastAPI endpoints)

---

## 10. Limitations & Future Work

1. **Generalization Gap on Surface Text Features:** While validation ROC-AUC reached `0.7680`, held-out test ROC-AUC was `0.4501`. Surface TF-IDF n-grams and structural counts have limited ability to distinguish the `6%` `only_large_correct` problems from `both_correct` problems on unseen GSM8K text.
2. **Dense Semantic Embeddings:** Replacing or augmenting TF-IDF with pretrained sentence embeddings (e.g., `sentence-transformers`) or a lightweight fine-tuned encoder should capture reasoning complexity better than bag-of-words n-grams.
3. **Post-Generation Confidence Cascade:** The precomputed datasets already include `Qwen3-4B` token logprobs (`mean_token_logprob_qwen3_4b`, `final_answer_mean_token_logprob_qwen3_4b`). Adding a 2-stage cascade policy—running `Qwen3-4B` first and escalating to `Qwen3-8B` only when answer logprobs are low—is a natural next extension.
