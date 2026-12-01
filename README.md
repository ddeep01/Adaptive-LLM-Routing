# Adaptive LLM Routing (`Qwen/Qwen3-4B` ↔ `Qwen/Qwen3-8B`)

An end-to-end **Adaptive LLM Routing** project that routes GSM8K math word problems between a fast, compute-efficient small model (**`Qwen/Qwen3-4B`**, 4-bit NF4) and a higher-accuracy large model (**`Qwen/Qwen3-8B`**, 4-bit NF4) using **only raw question text** available prior to LLM inference.

---

## 1. Project Objective & Core Idea

- **`Qwen/Qwen3-4B` (Small, 4-bit NF4):** `90.00%` (`270/300`) accuracy on the 300-row GSM8K benchmark, `17.36s` mean latency, `0.801 TFLOPs` mean decode FLOPs (`54.49%` lower compute than 8B).
- **`Qwen/Qwen3-8B` (Large, 4-bit NF4):** `92.33%` (`277/300`) accuracy, `20.31s` mean latency, `1.760 TFLOPs` mean decode FLOPs.

Before any LLM runs, the router inspects **only `"question"`** (`ALLOWED_INFERENCE_FEATURE_COLUMNS = ("question",)`), outputs a score $s(x) \in [0, 1]$ under the unified label convention **`1 = route_to_small (Qwen3-4B)`, `0 = escalate_to_large (Qwen3-8B)`**, and dispatches:
- $s(x) \ge \tau \rightarrow$ **`Qwen/Qwen3-4B`** (save latency and decode FLOPs)
- $s(x) < \tau \rightarrow$ **`Qwen/Qwen3-8B`** (preserve accuracy on harder questions)

> **Metric Clarification:** Throughout this project, **Estimated Decode FLOPs** (`2 * active_parameters * generated_tokens`) are distinct from total prefill+decode FLOPs and FLOP/s throughput. Offline benchmark metrics replay recorded 4-bit NF4 inference telemetry alongside measured CPU router overhead (`0.050 ms/query` batch, `0.198 ms/query` single), distinct from live OpenAI-compatible API execution.

---

## 2. System Architecture & Steps 1–6 Overview

```text
Raw Question String ("question" only — validated by validate_no_leakage_columns)
        │
        ▼
Feature Pipeline (E1–E9 configurable: Word/Char TF-IDF + Structural + Math Complexity)
  └─ Selected v2: 15 standardized QuestionStructuralExtractor features (no TF-IDF)
        │
        ▼
Classifier (LogisticRegression, penalty="l1", C=0.1, class_weight=None, escalation_benefit)
        │
        ▼
Decision Rule (s(x) >= 0.933936 -> Qwen/Qwen3-4B; else -> Qwen/Qwen3-8B)
        │
        ▼
Runtime Dispatch (OpenAICompatibleBackend | BenchmarkReplayBackend) + Web UI
```

### Pipeline Stages
- **Steps 1–3 (Precomputed Benchmark Pools):** Precomputed 4-bit NF4 evaluation logs for `Qwen/Qwen3-4B` and `Qwen/Qwen3-8B` (`all_combined_train/gsm8k_train_qwen_4bit_results.csv`, 1,000 rows; `all_combined_test/gsm8k_test_qwen_4bit_results.csv`, 300 rows).
- **Step 4 (Baseline Policies):** Always-Small, Always-Large, Random (`seed=42` + 30-seed distribution), Matched-Random (30 seeds at identical small-model count), Length-Based, Structural Complexity, and Oracle (theoretical non-deployable upper bound).
- **Step 5 (Feature Engineering, Target Design, Training, Calibration & Threshold Optimization):** Leakage-free feature pipelines, target formulation (`small_correct`, `escalation_benefit`, `cost_sensitive`), 5-fold stratified CV & validation model selection, calibration comparison, and validation-only constrained threshold optimization.
- **Step 6 (Evaluation, Error Analysis & Web UI):** Frozen model evaluation on the 300-row benchmark, paired bootstrap / McNemar statistical tests, per-question error analysis, 17 diagnostic plots, CLI inference, and local Web UI.

---

## 3. Dataset Audit & Leakage Prevention

### 3.1 Strict Leakage Guard (`src/adaptive_router/config.py`, `features.py`)
- `ALLOWED_INFERENCE_FEATURE_COLUMNS = ("question",)`
- `FORBIDDEN_LEAKAGE_COLUMNS` blacklists **43** ground-truth and post-generation columns (`answer`, solution annotations, `is_correct_*`, `latency_seconds_*`, `generated_tokens_*`, `mean_token_logprob_*`, `estimated_decode_flops_*`, `routing_outcome_category`, etc.).
- `validate_no_leakage_columns()` rejects any non-whitelisted input column; `normalize_boolean_series()` explicitly parses boolean strings/numbers (`"True"`, `"False"`, `"0"`, `"1"`) rather than using unsafe `astype(bool)` coercion.

### 3.2 Data Quality Audit (`results_improved/data_quality_report.json`, `class_distribution.csv`)
- **Integrity Checks:** `0` exact or normalized duplicate questions in train or test; `0` exact or normalized question overlap between train and test; `0` non-positive latencies, FLOPs, or token counts; `0` missing model answers; `0` `routing_outcome_category` mismatches.
- **Deterministic Stratified Split (`random_seed=42`, `val_size=0.20`):**

| Split | Rows | `both_correct` | `only_large_correct` | `only_small_correct` | `both_wrong` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Train (`train_800`) | 800 | 716 (89.50%) | 40 (5.00%) | 19 (2.38%) | 25 (3.12%) |
| Validation (`val_200`) | 200 | 180 (90.00%) | 8 (4.00%) | 4 (2.00%) | 8 (4.00%) |
| Full Train (`train_full_1000`) | 1,000 | 896 (89.60%) | 48 (4.80%) | 23 (2.30%) | 33 (3.30%) |
| Benchmark Test (`test_300`) | 300 | 259 (86.33%) | 18 (6.00%) | 11 (3.67%) | 12 (4.00%) |

---

## 4. Limitations Identified in the Original Implementation (v1)

Reproducing the original v1 router (`results/` & `artifacts/`) exposed six concrete issues:
1. **Severe Lexical Overfitting:** `TfidfVectorizer(max_features=2500)` on 800 training rows memorized spurious prose tokens (`5-fold CV ROC-AUC = 0.5607`, `Val ROC-AUC = 0.7677`, **`Test ROC-AUC = 0.4501`** — worse than random).
2. **Suboptimal Routing Target:** Training on `is_correct_qwen3_4b` (`small_correct`) placed `both_wrong` (`3.12%`) in the escalation class (`y=0`) alongside `only_large_correct` (`5.00%`), even though `Qwen3-8B` also fails on `both_wrong`.
3. **Uncalibrated Balanced Scores & Manual Threshold:** `class_weight="balanced"` inflated `Val Brier = 0.2124` without probability calibration and used a hardcoded `threshold = 0.60`.
4. **Underperformed Random Baseline:** On the 300-row benchmark, v1 achieved `90.67%` accuracy, `4.38%` latency savings, and `16.35%` FLOPs savings — worse than `random_seed_42` (`91.67%`, `8.39%`, `28.36%`).
5. **Unsafe Short-Query Heuristic & Boolean Casting:** `_is_trivial_short_query()` artificially floored confidence at `0.95` for any query $\le 35$ chars / $\le 6$ words, and `astype(bool)` risked misparsing `"False"`/`"0"` strings.
6. **Cross-Version Artifact Fragility:** `artifacts/intelligent_router.joblib` pickled under `scikit-learn 1.9.1` raised `AttributeError: 'LogisticRegression' object has no attribute 'multi_class'` under `scikit-learn 1.7.2`.

---

## 5. Improved Routing Methodology (Experiments 0–11)

All target, feature, classifier, calibration, and threshold decisions were made **strictly on the 800-train (5-fold CV) and 200-val splits**.

### 5.1 Routing Label Strategies (`results_improved/routing_label_comparison.csv`)
All strategies preserve the unified convention **`1 = route_to_small`, `0 = escalate_to_large`**:
- **Strategy A (`small_correct`):** $y_i = \mathbb{I}(\text{is\_correct\_4b}_i)$.
- **Strategy B (`escalation_benefit`, selected):** $\text{escalation\_needed}_i = (\neg \text{is\_correct\_4b}_i) \land \text{is\_correct\_8b}_i$, so $y_i = 1 - \text{escalation\_needed}_i$ (`0` iff `only_large_correct`). Removing `both_wrong` from the escalation class raised 5-fold CV ROC-AUC on E2 features from `0.5580` to `0.6063` (LR) and `0.6424` (GBDT).
- **Strategy C (`cost_sensitive`):**
  $$\text{utility}_{\text{small}} = \text{acc}_{\text{small}} - \lambda \cdot \frac{\text{cost}_{\text{small}}}{\bar{C}_{\text{train,large}}}, \quad \text{utility}_{\text{large}} = \text{acc}_{\text{large}} - \lambda \cdot \frac{\text{cost}_{\text{large}}}{\bar{C}_{\text{train,large}}}$$
  $$\text{routing\_benefit} = \text{utility}_{\text{large}} - \text{utility}_{\text{small}}, \quad y_i = \mathbb{I}(\text{routing\_benefit}_i \le 0), \quad w_i \propto |\text{routing\_benefit}_i|$$
  Evaluated across $\lambda \in \{0.01, 0.05, 0.10, 0.20\}$ for both FLOPs and latency (`cost_scale` derived from training data only). Sample-weighted fits showed higher CV variance on the 40 minority-class examples than unweighted `escalation_benefit`.

### 5.2 Feature Engineering & E1–E9 Ablation (`results_improved/feature_ablation_results.csv`)
Implemented 26 overflow-safe improved structural features (character/word/sentence counts, avg sentence/word length, number counts, unique numbers, number/digit ratios, signed `log1p` magnitudes/ranges, decimals, fractions, percentages, currency, operators, parentheses, commas, conjunctions, comparatives, conditionals, time/unit expressions), 52 math complexity cue/regex features, and word/character TF-IDF sweeps (`max_features` $\in \{250, 500, 1000, 1500, 2500\}$).

**E1–E9 Feature Ablation (`escalation_benefit`, `LogisticRegression(C=0.05, balanced)`):**

| Experiment | Features | 5-Fold CV ROC-AUC | Val ROC-AUC | Val FLOPs Saved (@1pp loss) |
| :--- | :--- | :---: | :---: | :---: |
| `E1_existing_structural` | 15 structural features | **0.5860** | 0.7643 | 41.24% |
| `E2_improved_structural` | 26 improved structural features | **0.5805** | 0.6595 | 48.28% |
| `E3_word_tfidf_only` | Word TF-IDF (500) | 0.4841 | 0.6777 | 52.07% |
| `E4_char_tfidf_only` | Char TF-IDF (500) | 0.5661 | 0.7676 | 51.17% |
| `E5_word_and_char_tfidf` | Word + Char TF-IDF | 0.5264 | 0.7383 | 52.22% |
| `E6_existing_tfidf_and_structural` | Legacy Word TF-IDF (2500) + E1 | 0.5822 | 0.7695 | 41.51% |
| `E7_improved_structural_and_math` | E2 + 52 math complexity features | 0.4346 | 0.7813 | 51.27% |
| `E8_word_tfidf_and_improved_structural` | Word TF-IDF (500) + E2 | 0.5754 | 0.6615 | 27.66% |
| `E9_combined_all_features` | Word + Char TF-IDF + E2 + Math | 0.4334 | 0.7819 | 51.27% |

TF-IDF and 52-feature keyword indicators overfit 800 GSM8K prompts on 5-fold CV, whereas compact structural representations generalized best.

### 5.3 Classifier Comparison, Calibration & Threshold Selection
Evaluated **198** configurations across 6 model families (`results_improved/hyperparameter_search_results.csv`, `classifier_comparison.csv`). Best per family on `escalation_benefit`:

| Classifier Family | Best Configuration | 5-Fold CV ROC-AUC | Val ROC-AUC | Val Brier | Val FLOPs Saved (@1pp) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `gradient_boosting` | `E2`, `n=50, lr=0.05, d=3, sub=0.8` | **0.6615** | 0.6458 | 0.0381 | 50.41% |
| `random_forest` | `E2`, `n=100, d=8, msl=5, cw=None` | 0.6461 | 0.6361 | 0.0396 | 33.25% |
| `logistic_regression` | **`E1`, `C=0.1, penalty=l1, cw=None` (Selected)** | **0.6419** | **0.7109** | **0.0387** | **34.14%** |
| `extra_trees` | `E2`, `n=200, d=8, msl=5, cw=None` | 0.6189 | 0.6582 | 0.0382 | 44.90% |
| `linear_svc_calibrated` | `E1`, `C=0.5, cw=balanced, sigmoid` | 0.5855 | 0.7376 | 0.0384 | 44.12% |
| `dummy_prior` | Constant prevalence (`0.95`) | 0.5000 | 0.5000 | 0.0385 | — |

- **Why `E1_existing_structural__LR_C0.1_l1_None` was selected (`results_improved/selected_router_config.json`):** It achieved the highest composite Train CV + Val ROC-AUC (`0.65 * 0.6419 + 0.35 * 0.7109 = 0.6661`), and L1 regularization pruned 14 noisy structural features down to a single parsimonious feature (`structural__word_count`, coef `-0.1951`).
- **Probability Calibration (`results_improved/calibration_comparison.csv`):** Uncalibrated native LR (`CV Brier = 0.0474`, `Val Brier = 0.0387`, `CV ROC-AUC = 0.6419`) vs. Platt `sigmoid` (`CV Brier = 0.0475`, `Val Brier = 0.0387`, `CV ROC-AUC = 0.6389`) vs. `isotonic` (`Val Brier = 0.0402`) vs. constant prevalence baseline (`CV Brier = 0.0475`, `Val Brier = 0.0385`). Uncalibrated probabilities were retained since sigmoid calibration did not meaningfully improve Brier or CV ROC-AUC.
- **Automatic Threshold Optimization (`results_improved/threshold_tolerance_comparison.csv`):**

| Allowed Val Acc Loss | Selected Threshold | Val Accuracy | Val Small % | Val Latency Saved | Val FLOPs Saved |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0 pp` | `0.941786` | `94.00%` | `43.0%` | `5.48%` | `18.69%` |
| `0.5 pp` | `0.936656` | `93.50%` | `61.0%` | `8.55%` | `29.54%` |
| **`1.0 pp` (Primary)** | **`0.933936`** | **`93.00%`** | **`70.0%`** | **`9.72%`** | **`34.14%`** |
| `1.5 pp` | `0.927034` | `92.50%` | `82.0%` | `12.19%` | `41.11%` |
| `2.0 pp` | `0.000000` | `92.00%` | `100.0%` | `16.07%` | `53.98%` |

---

## 6. Final Evaluation Results (300-Row GSM8K Benchmark)

> **Benchmark Disclosure:** The 300-row benchmark (`all_combined_test/gsm8k_test_qwen_4bit_results.csv`) was previously evaluated in earlier iterations of this project and should be viewed as a previously observed benchmark rather than a fresh unseen test set. All model, feature, calibration, and threshold selections were strictly isolated to the 800-train / 200-val splits.

### 6.1 Original (v1) vs. Improved (v2) Router (`results_improved/original_vs_improved_comparison.csv`)

| Metric | Original Router (v1) | Improved Router (v2) | Change |
| :--- | :---: | :---: | :---: |
| Target Strategy | `small_correct` | `escalation_benefit` | Cleaner escalation target |
| Selected Threshold | `0.6000` (manual) | `0.9339` (val-optimized) | 1.0pp val budget |
| **Benchmark Accuracy** | `90.67%` (`272/300`) | **`91.00%` (`273/300`)** | **+0.33 pp** |
| **Qwen3-4B Usage** | `34.67%` (`104/300`) | **`65.33%` (`196/300`)** | **+30.66 pp** |
| **Mean Latency** | `19.42s` | **`18.72s`** | **-0.70s** |
| **Latency Savings vs. 8B** | `4.38%` | **`7.84%`** | **+78.9% relative** |
| **Decode FLOPs Savings vs. 8B** | `16.35%` | **`30.05%`** | **+83.8% relative** |
| **Test ROC-AUC (Target / 4B-Correct)** | `0.4501` / `0.4501` | **`0.5747` / `0.5562`** | **+0.1246 / +0.1061** |
| **Validation Brier Score** | `0.2124` | **`0.0387`** | **-0.1737** |
| **Router Inference Overhead** | — | **`0.050 ms` batch / `0.198 ms` single** | CPU sub-millisecond |

### 6.2 Policy Comparison Across Baselines (`results_improved/final_policy_comparison.csv`)

- **Always-Small / Always-Large:** Route 100% of queries to `Qwen3-4B` or `Qwen3-8B`.
- **Random (`random_seed_42` & 30-seed 50% mean):** `random_seed_42` routes ~50% (`51.7%`) to 4B; across 30 seeds (`random_seed_evaluation.csv`), 50% random routing averages `91.19%` accuracy (`std = 1.00%`).
- **Matched Random (`matched_random_k196_30seed_mean`):** Randomly routes exact `k = 196` queries (`65.33%`) to 4B across 30 seeds (`mean = 90.59%`, `std = 0.86%`, 95% CI `[90.28%, 90.90%]`).
- **Length-Based (`length_router_le_270`) & Structural Complexity (`structural_complexity_router`):** Deterministic baselines tuned on validation only.
- **Oracle (`oracle_upper_bound_non_deployable`):** Theoretical non-deployable upper bound using ground-truth correctness.

| Policy | Accuracy | Small % | Mean Latency | Latency Saved | Mean TFLOPs | FLOPs Saved | Delta vs. 8B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `always_small` | `90.00%` | `100.0%` | `17.36s` | `14.53%` | `0.801T` | `54.49%` | `-2.33pp` |
| `always_large` | `92.33%` | `0.0%` | `20.31s` | `0.00%` | `1.760T` | `0.00%` | `0.00pp` |
| `random_seed_42` | `91.67%` | `51.7%` | `18.61s` | `8.39%` | `1.261T` | `28.36%` | `-0.67pp` |
| `matched_random_k196_30seed_mean` | `90.59%` | `65.3%` | `18.41s` | `9.36%` | `1.137T` | `35.39%` | `-1.74pp` |
| `length_router_le_270` | `90.67%` | `66.0%` | `18.64s` | `8.23%` | `1.217T` | `30.85%` | `-1.67pp` |
| `structural_complexity_router` | `91.00%` | `74.7%` | `18.36s` | `9.63%` | `1.111T` | `36.89%` | `-1.33pp` |
| `original_router_th_0.60` | `90.67%` | `34.7%` | `19.42s` | `4.38%` | `1.472T` | `16.35%` | `-1.67pp` |
| **`intelligent_router_th_0.93`** | **`91.00%`** | **`65.3%`** | **`18.72s`** | **`7.84%`** | **`1.231T`** | **`30.05%`** | **`-1.33pp`** |
| `oracle_upper_bound_non_deployable` | `96.00%` | `94.0%` | `17.44s` | `14.16%` | `0.856T` | `51.34%` | `+3.67pp` |

### 6.3 Outcome Breakdown, Error Analysis & Statistical Tests (`results_improved/final_outcome_breakdown.csv`, `routing_error_analysis.csv`, `statistical_comparison.csv`)

| Outcome Category | Count | % of Test | Routed to 4B | Routed to 8B | Answer Accuracy in Category | Mean Latency | Mean TFLOPs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `both_correct` | 259 | `86.33%` | `173 (66.8%)` | `86 (33.2%)` | `100.0%` (`259/259`) | `17.67s` | `1.148T` |
| `only_large_correct` | 18 | `6.00%` | `10 (55.6%)` | `8 (44.4%)` | `44.4%` (`8/18`) | `22.55s` | `1.577T` |
| `only_small_correct` | 11 | `3.67%` | `6 (54.5%)` | `5 (45.5%)` | `54.5%` (`6/11`) | `30.98s` | `2.183T` |
| `both_wrong` | 12 | `4.00%` | `7 (58.3%)` | `5 (41.7%)` | `0.0%` (`0/12`) | `24.43s` | `1.640T` |

- **Error Analysis Insights:**
  - `10` missed escalations (`only_large_correct` routed to 4B) occurred on shorter questions (`mean number_count = 3.00`) containing subtle multi-step logic traps not captured by word count.
  - `5` `only_small_correct` questions were escalated to 8B because they were longer (`mean number_count = 4.40`).
  - `86` `both_correct` questions were conservatively escalated to 8B to satisfy the `1.0pp` validation accuracy-loss constraint.
- **Statistical Comparison (Paired Bootstrap 5,000 resamples & Exact McNemar Test):**
  - Improved (`91.00%`) vs. Always-Large (`92.33%`): `-1.33pp` (`95% CI [-4.00pp, +1.33pp]`, $p = 0.4545$).
  - Improved (`91.00%`) vs. Always-Small (`90.00%`): `+1.00pp` (`95% CI [-1.33pp, +3.33pp]`, $p = 0.5811$).
  - Improved (`91.00%`) vs. Original v1 (`90.67%`): `+0.33pp` (`95% CI [-2.00pp, +2.67pp]`, $p = 1.000$).
  - Improved (`91.00%`) vs. Matched Random 30-seed mean (`90.59%`): `+0.41pp` higher accuracy at identical `65.33%` small usage (vs. representative seed 114: `+0.33pp`, `95% CI [-1.67pp, +2.67pp]`, $p = 1.000$).
  - **Scientific Takeaway:** None of the pairwise accuracy differences on 300 questions are statistically significant ($p > 0.45$). Notably, matched random shows slightly lower mean latency (`18.41s` vs. `18.72s`) and higher FLOPs savings (`35.39%` vs. `30.05%`) at the same `65.33%` small usage because the router selectively sends **longer, token-heavy questions** to `Qwen3-8B` and shorter questions to `Qwen3-4B`.

### 6.4 Key Evaluation Plots (`results_improved/plots/`)
All 17 presentation plots are saved in `results_improved/plots/` (`01_original_vs_improved_accuracy.png` through `17_cross_validation_stability.png`).

![Original vs Improved Accuracy](results_improved/plots/01_original_vs_improved_accuracy.png)
![Accuracy vs Decode FLOPs Pareto Frontier](results_improved/plots/07_pareto_accuracy_vs_flops.png)
![Matched Random vs Intelligent Routing](results_improved/plots/16_matched_random_vs_intelligent.png)

---

## 7. Quick Commands

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated test suite (10 unit & integration tests)
python3 -m pytest -v

# 3. Run the complete improvement pipeline (Experiments 0-11, artifacts_improved/, results_improved/)
python3 scripts/run_improved_pipeline.py

# 4. CLI routing inference (uses artifacts_improved/ by default; pass --original for v1)
python3 scripts/run_step5_infer.py --question "Tom has 3 pens and buys 2 more. How many pens?"

# 5. Launch Interactive Web UI (http://127.0.0.1:8000, zero extra web-framework dependencies)
python3 scripts/run_ui.py --host 127.0.0.1 --port 8000

# Original Steps 4-6 scripts (preserved for baseline reproducibility)
python3 scripts/run_step4_baselines.py --split val --seed 42
python3 scripts/run_step5_train.py
python3 scripts/run_step6_evaluate.py
```

---

## 8. Repository Structure

```text
Adaptive-LLM-Routing/
├── all_combined_train/             # Precomputed 1,000-row GSM8K train pool (untouched)
├── all_combined_test/              # Precomputed 300-row GSM8K test pool (untouched)
├── artifacts/                      # Original v1 router artifacts (preserved)
├── artifacts_improved/             # Frozen v2 improved router + metadata
├── backups/original/               # Snapshot backup of original artifacts & results
├── results/                        # Original v1 Step 4-6 outputs (preserved)
├── results_improved/               # All 24 improved CSV/JSON outputs & 17 PNG plots
│   └── plots/                      # 01_... through 17_... presentation plots
├── scripts/
│   ├── run_improved_pipeline.py    # End-to-end Experiments 0-11 CLI runner
│   ├── run_step4_baselines.py      # Step 4 baseline evaluation
│   ├── run_step5_train.py          # Step 5 original training CLI
│   ├── run_step5_infer.py          # Single/batch CLI routing (--original optional)
│   ├── run_step6_evaluate.py       # Step 6 evaluation CLI
│   ├── compare_models.py           # Step 5 model comparison CLI
│   └── run_ui.py                   # Launch local Web UI dashboard
├── src/adaptive_router/
│   ├── config.py                   # Paths, label convention, leakage guard, configs
│   ├── data.py                     # Strict boolean normalization, audit, target strategies
│   ├── features.py                 # TF-IDF, legacy & 26 improved structural + 52 math features
│   ├── baselines.py                # Always-Small/Large, Random, Matched Random, Length, Complexity, Oracle
│   ├── metrics.py                  # RoutingMetrics, extended latency/overhead, paired bootstrap & McNemar
│   ├── train_router.py             # Multi-classifier training, calibration, val threshold optimization
│   ├── router.py                   # Fixed IntelligentRouter (batch=single, no 0.95 floor)
│   ├── evaluate.py                 # Step 6 evaluation & enriched outcome breakdown
│   ├── experiments.py              # Controlled Experiments 0-11 runner
│   ├── plots.py                    # 17 evaluation & diagnostic PNG plots
│   ├── inference.py                # OpenAICompatibleBackend & BenchmarkReplayBackend
│   ├── server.py                   # Zero-dep HTTP server & testable RouterWebApp
│   └── static/index.html           # Interactive dashboard UI
└── tests/
    └── test_routing_pipeline.py    # 10 unit & integration tests
```
