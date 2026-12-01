# Adaptive LLM Routing — Complete Project Guide (Steps 1–6 + Live UI)

This document explains the entire **Adaptive LLM Routing** project from start to finish: the problem statement, datasets, code architecture, every step implemented (Steps 4, 5, 6, model comparison, and Live Inference + Web UI), exact metrics, and how to run everything.

---

## 1. Problem Statement & Core Idea

When serving Large Language Models (LLMs), there is a direct tradeoff between **accuracy** and **latency/compute cost**:

- **Small Model (`Qwen/Qwen3-4B`, 4-bit NF4):**
  - Fast (`17.36s` mean latency on GSM8K held-out test) and compute-efficient (`0.801 TFLOPs` mean decode FLOPs).
  - Solves **90.00%** (`270/300`) of held-out GSM8K test questions correctly.
- **Large Model (`Qwen/Qwen3-8B`, 4-bit NF4):**
  - Higher accuracy (**92.33%**, `277/300` on GSM8K held-out test).
  - Slower (`20.31s` mean latency) and **2.2× more compute-intensive** (`1.760 TFLOPs` mean decode FLOPs).

### Goal of Adaptive Routing
Instead of sending every query to `Qwen/Qwen3-8B`, an **intelligent router** inspects **only the raw question text** *before* any LLM runs, predicts `P(Qwen3-4B will answer correctly | question)`, and decides at runtime:

- If `P >= threshold` → dispatch to **`Qwen/Qwen3-4B`** (save latency and decode FLOPs)
- If `P < threshold` → escalate to **`Qwen/Qwen3-8B`** (preserve accuracy on harder questions)

---

## 2. Repository Structure

```text
Adaptive-LLM-Routing/
├── all_combined_train/
│   └── gsm8k_train_qwen_4bit_results.csv   # Step 1–3 precomputed train pool (1,000 rows)
├── all_combined_test/
│   └── gsm8k_test_qwen_4bit_results.csv    # Step 1–3 held-out test pool (300 rows, zero overlap)
├── src/adaptive_router/
│   ├── config.py           # Paths, model IDs, split/feature/training configs, leakage guard list
│   ├── logging_utils.py    # Structured console logging setup
│   ├── data.py             # CSV schema validation, label generation, stratified train/val split
│   ├── metrics.py          # Accuracy, latency, model usage %, decode FLOPs, tokens, GPU memory
│   ├── baselines.py        # Step 4: Always-Small, Always-Large, Random (fixed seed) routers
│   ├── features.py         # Step 5: Leakage-free TF-IDF + structural features + leakage guard
│   ├── train_router.py     # Step 5: Train LogisticRegression, 5-fold CV, val sweep, save artifacts
│   ├── router.py           # Step 5: IntelligentRouter inference class + trivial short-query fast-path
│   ├── evaluate.py         # Step 6: Held-out test evaluation, outcome breakdown, Pareto plots
│   ├── inference.py        # Live runtime backends (OpenAI-compatible HTTP API + Benchmark Replay)
│   ├── server.py           # FastAPI REST API + Web UI server
│   ├── static/index.html   # Interactive dashboard (playground, threshold slider, 4 SVG charts)
│   └── __init__.py         # Package exports
├── scripts/
│   ├── run_step4_baselines.py  # CLI: Step 4 baseline evaluation
│   ├── run_step5_train.py      # CLI: Step 5 training & artifact persistence
│   ├── run_step5_infer.py      # CLI: Step 5 batch/single question routing
│   ├── compare_models.py       # CLI: LogisticRegression vs RandomForest vs GradientBoosting
│   ├── run_step6_evaluate.py   # CLI: Step 6 held-out test evaluation & Pareto plots
│   └── run_ui.py               # CLI: Launch FastAPI Web UI server
├── artifacts/
│   ├── intelligent_router.joblib   # Trained scikit-learn Pipeline (features + classifier)
│   └── router_metadata.json        # Config, default threshold (0.60), CV & validation metrics
├── results/
│   ├── step4_baselines_val.csv / .json
│   ├── step5_val_threshold_sweep.csv
│   ├── step5_model_comparison.csv
│   ├── step6_test_comparison.csv
│   ├── step6_test_evaluation.json
│   ├── step6_test_outcome_breakdown.csv
│   ├── step6_test_predictions.csv
│   ├── step6_test_threshold_sweep.csv
│   └── step6_pareto_tradeoffs.png
├── tests/
│   └── test_routing_pipeline.py    # 8 unit + integration tests (all passing)
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 3. Step-by-Step Breakdown

### Steps 1–3: Precomputed Benchmark Datasets (Existing Data)
Both models (`Qwen/Qwen3-4B` and `Qwen/Qwen3-8B`, 4-bit NF4) were previously evaluated on GSM8K math word problems, producing two comparison CSVs:
- `all_combined_train/gsm8k_train_qwen_4bit_results.csv` (**1,000 rows**)
- `all_combined_test/gsm8k_test_qwen_4bit_results.csv` (**300 rows**, zero question overlap with train)

Each row records for both models:
- Correctness (`is_correct_qwen3_4b`, `is_correct_qwen3_8b`)
- Latency (`latency_seconds_*`, `time_to_first_token_seconds_*`)
- Token & compute cost (`generated_tokens_*`, `estimated_decode_flops_*`, `gpu_peak_allocated_gb_*`, `gpu_peak_reserved_gb_*`)
- `routing_outcome_category`: `both_correct`, `only_large_correct`, `only_small_correct`, or `both_wrong`.

---

### Foundation: Configuration, Data Splits & Leakage Prevention
- **`src/adaptive_router/config.py`**:
  - Defines `ProjectPaths`, `DataConfig`, `RoutingConfig`, `FeatureConfig`, and `RouterTrainingConfig`.
  - Defines `ALLOWED_INFERENCE_FEATURE_COLUMNS = ("question",)` and `FORBIDDEN_LEAKAGE_COLUMNS` (43 columns including `answer`, ground-truth solution annotations, correctness flags, latencies, token counts, FLOPs, and logprobs) so the router can never cheat using post-generation signals.
- **`src/adaptive_router/data.py`**:
  - `generate_routing_labels()`: Binary target `y = 1` if `is_correct_qwen3_4b` is True (safe to route to small model), `0` otherwise.
  - `load_splits(include_test=False)`: Splits the 1,000-row train CSV into a deterministic **stratified 80/20 split** (**800 train** / **200 validation**, `random_seed=42`). The 300-row test CSV is never loaded during training or validation.

---

### Step 4: Baseline Routing Policies
Implemented in `src/adaptive_router/metrics.py`, `src/adaptive_router/baselines.py`, and `scripts/run_step4_baselines.py`.

1. **`AlwaysSmallRouter` (`always_small`):** Routes 100% of questions to `Qwen/Qwen3-4B`.
2. **`AlwaysLargeRouter` (`always_large`):** Routes 100% of questions to `Qwen/Qwen3-8B` (the accuracy & latency/compute reference).
3. **`RandomRouter` (`random_seed_42`):** Randomly routes 50% to `Qwen/Qwen3-4B` and 50% to `Qwen/Qwen3-8B` using a fixed seed (`42`).

`compute_routing_metrics()` selects per-question metrics from either the 4B or 8B columns according to the boolean `route_to_small` mask and computes accuracy, model usage %, mean/total latency, latency per correct answer, TTFT, generated tokens, decode FLOPs, GPU memory, and % savings vs. Always-Large.

**Step 4 Validation Results (200 rows, `results/step4_baselines_val.csv`):**

| Policy | Accuracy | Qwen3-4B % | Mean Latency | Latency Saved | Mean Decode FLOPs | FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_small` | 0.9200 | 100.0% | 16.83s | 16.07% | 0.797T | 53.98% |
| `always_large` | 0.9400 | 0.0% | 20.06s | 0.00% | 1.732T | 0.00% |
| `random_seed_42` | 0.9300 | 52.0% | 18.35s | 8.52% | 1.229T | 29.06% |

---

### Step 5: Intelligent Router (Features, Training, Calibration & Inference)

#### 1. Leakage-Free Feature Extraction (`src/adaptive_router/features.py`)
`validate_no_leakage_columns()` enforces that only `"question"` is passed into the pipeline. `build_feature_pipeline()` uses a scikit-learn `FeatureUnion` combining:
1. **`TfidfVectorizer`**: Word n-grams `(1, 2)`, `min_df=2`, `max_features=2500`, `sublinear_tf=True`.
2. **`QuestionStructuralExtractor` + `StandardScaler`**: 15 deterministic complexity features extracted from raw text:
   - Character count, word count, sentence count, average word length
   - Number count, distinct number count, max number value, digit ratio
   - Binary flags: `has_decimal`, `has_fraction`, `has_percentage`, `has_currency_or_units`, `has_math_operator`, `has_question_mark`, `has_comparison_words`.

#### 2. Training & Class-Balanced Calibration (`src/adaptive_router/train_router.py`)
- Pipeline: `FeatureUnion -> LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42)`.
- **Why `class_weight="balanced"` and `threshold=0.60`:**
  - In the training data, `Qwen3-4B` is correct **91.9%** of the time. Without class balancing (`class_weight=None`), Logistic Regression compressed predicted probabilities into `[0.73, 0.97]` (median `0.929`), causing almost every query to pass a `0.90` threshold and route to the small model.
  - Using `class_weight="balanced"` spreads predicted probabilities across `[0.195, 0.817]` on validation (median `0.564`), allowing `default_threshold = 0.60` to meaningfully separate lower-confidence queries (`Qwen3-8B`) from higher-confidence queries (`Qwen3-4B`).
- **Training Metrics (5-fold CV on 800 train rows & 200 val rows):**
  - 5-fold Train CV: `ROC-AUC = 0.5606`, `Brier = 0.2233`
  - Validation Classifier: `ROC-AUC = 0.7680`, `PR-AUC = 0.9738`, `Brier = 0.2125`, `LogLoss = 0.6171`
  - Validation Routing (`threshold = 0.60`): Accuracy `0.9350` (`187/200`), `36.0%` Qwen3-4B / `64.0%` Qwen3-8B, `5.04%` latency saved, `17.53%` decode FLOPs saved.

#### 3. Model Comparison (`scripts/compare_models.py`)
We compared `LogisticRegression`, `RandomForestClassifier`, and `GradientBoostingClassifier` on the exact same 800-row 5-fold CV and 200-row validation split (`results/step5_model_comparison.csv`):

| Model | 5-Fold CV ROC-AUC | Val ROC-AUC | Val PR-AUC | Val Routing Acc | Val Small Usage | Val FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LogisticRegression (C=0.05, balanced)`** | **0.5606** | **0.7680** | **0.9738** | **0.935** (`th=0.60`) | 36.0% | 17.53% |
| `RandomForestClassifier (n=200, balanced)` | 0.4483 | 0.7249 | 0.9700 | 0.935 (`th=0.60`) | 48.5% | 23.45% |
| `GradientBoostingClassifier (n=100, lr=0.05)` | 0.5107 | 0.6413 | 0.9487 | 0.920 (`th=0.90`) | 78.5% | 42.52% |

`LogisticRegression` achieved the highest 5-fold CV and validation ROC-AUC because L2-regularized linear models generalize better than tree ensembles on 2,500+ sparse TF-IDF n-gram features with 800 training samples, and adds sub-millisecond inference overhead.

#### 4. Inference & Trivial Short-Query Fast-Path (`src/adaptive_router/router.py`)
- `IntelligentRouter.from_artifacts()` loads `artifacts/intelligent_router.joblib` and `artifacts/router_metadata.json`.
- `_is_trivial_short_query()` handles out-of-distribution short queries (e.g., `"1+1"`, `"What is 25 * 4?"`, `<= 35` chars and `<= 6` words without advanced math keywords like `prove`, `integral`, `theorem`, `matrix`, `probability`) by flooring confidence at `0.95` so trivial arithmetic routes to `Qwen/Qwen3-4B` without affecting GSM8K benchmarks (where minimum question length is 61 characters / 13 words).
- `route_single()` produces a `RoutingDecision`; `route_and_infer()` calls `route_single()` and dispatches to the live inference backend.

---

### Step 6: Final Held-Out Test Evaluation
Implemented in `src/adaptive_router/evaluate.py` and `scripts/run_step6_evaluate.py` on the untouched **300-row** held-out test set (`threshold = 0.60`).

**Held-Out Test Policy Comparison (`results/step6_test_comparison.csv`):**

| Policy | Accuracy | Qwen3-4B % | Qwen3-8B % | Mean Latency | Latency Saved | Mean Decode FLOPs | FLOPs Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_small` | 0.9000 | 100.0% | 0.0% | 17.36s | 14.53% | 0.801T | 54.49% |
| `always_large` | 0.9233 | 0.0% | 100.0% | 20.31s | 0.00% | 1.760T | 0.00% |
| `random_seed_42` | 0.9167 | 51.7% | 48.3% | 18.61s | 8.39% | 1.261T | 28.36% |
| `intelligent_router_th_0.60` | 0.9067 | 34.7% | 65.3% | 19.42s | 4.38% | 1.472T | 16.35% |

**Held-Out Test Outcome Category Breakdown (`results/step6_test_outcome_breakdown.csv`):**

| Outcome Category | Count | % of Test | Routed to 4B | Routed to 8B | Router Accuracy in Category |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `both_correct` | 259 | 86.33% | 90 (34.7%) | 169 | 100.0% |
| `only_large_correct` | 18 | 6.00% | 6 (33.3%) | 12 | 66.7% |
| `only_small_correct` | 11 | 3.67% | 1 (9.1%) | 10 | 9.1% |
| `both_wrong` | 12 | 4.00% | 7 (58.3%) | 5 | 0.0% |

**Key Analytical Insight:**
While validation ROC-AUC was `0.7680`, held-out test ROC-AUC was `0.4501`. This shows that surface question-only TF-IDF + structural features have limited generalization when separating the 6% `only_large_correct` cases from `both_correct` on unseen GSM8K problems—motivating future upgrades such as dense sentence embeddings or post-generation logprob cascading.

---

### Live Inference Wrapper & Interactive Web UI
- **`src/adaptive_router/inference.py`**:
  - `OpenAICompatibleBackend`: Dispatches live `/chat/completions` requests via `httpx` to vLLM, Ollama, LM Studio, or any OpenAI-compatible API.
  - `BenchmarkReplayBackend`: Replays exact precomputed `Qwen3-4B` / `Qwen3-8B` outputs and metrics for GSM8K questions, or simulates realistic latency/FLOPs offline for custom questions.
- **`src/adaptive_router/server.py` & `src/adaptive_router/static/index.html`**:
  - FastAPI app serving the interactive dashboard (`http://127.0.0.1:8000`) with:
    - Live question playground + 8 one-click GSM8K test samples
    - Real-time Confidence Threshold slider (`0.20`–`0.95`)
    - Per-query model decision, confidence bar, latency saved, and FLOPs reduction KPIs
    - 4 interactive SVG charts (Accuracy vs. Latency Pareto, Accuracy vs. FLOPs Pareto, Policy Reduction Bars, and Outcome Category Breakdown)
    - Live Session Query Tracker accumulating total latency and TFLOPs saved.

---

## 4. Quick Command Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Run automated test suite (8 tests)
python -m pytest -v

# Step 4: Evaluate baselines on validation split
python scripts/run_step4_baselines.py --split val --seed 42

# Step 5: Train router & save artifacts
python scripts/run_step5_train.py

# Compare LogisticRegression vs RandomForest vs GradientBoosting
python scripts/compare_models.py

# Step 5: CLI inference on raw questions
python scripts/run_step5_infer.py --question "Tom has 3 pens and buys 2 more. How many pens?"

# Step 6: Final held-out test evaluation & Pareto plots
python scripts/run_step6_evaluate.py

# Launch Interactive Web UI (http://127.0.0.1:8000)
python scripts/run_ui.py --host 127.0.0.1 --port 8000
```
