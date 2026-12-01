# Adaptive LLM Routing

### Accuracy–Efficiency Optimization for Mathematical Reasoning using Qwen3-4B and Qwen3-8B

![Python](https://img.shields.io/badge/Python-ML-blue) ![Dataset](https://img.shields.io/badge/Dataset-GSM8K-orange) ![Quantization](https://img.shields.io/badge/Quantization-4bit%20NF4-purple) ![Router](https://img.shields.io/badge/Router-Logistic%20Regression-blue)

## 1. Project Overview

Large language models provide strong reasoning capabilities but incur computational cost and inference latency. Smaller models are cheaper, yet may fail on questions requiring more complex reasoning. This project investigates whether a lightweight machine learning router can choose the appropriate model **before either LLM generates an answer**.

The system accepts a raw mathematical question, extracts question-only features, predicts whether escalation to the larger model is beneficial, and dispatches the question to one of two quantized Qwen models.

### Key results at a glance

| Metric | Improved router |
|---|---:|
| Answer accuracy | **91.00% (273/300)** |
| Questions routed to 4B | **65.33% (196/300)** |
| Mean latency | **18.72 s** |
| Latency savings vs. always 8B | **7.84%** |
| Estimated decode FLOPs savings vs. always 8B | **30.05%** |
| CPU routing overhead | **0.198 ms/query (single)** |

> These results are based on replay of recorded model inference telemetry on a previously observed 300-question benchmark. The improved router outperforms the original router on the reported accuracy and efficiency metrics, but does not establish superiority over all simple baselines.

## 2. Problem Statement and Objectives

Always using a large model wastes computation on questions that a small model can answer correctly. Always using a small model sacrifices accuracy on some questions. The objective is to find a useful trade-off between answer accuracy, latency and computational cost.

The project aims to:

- Route each question without requiring ground-truth answers, generated responses or LLM confidence at inference time.
- Compare learned routing with random, length-based and structural-complexity policies.
- Optimize the routing threshold using validation data under an accuracy-loss budget.
- Quantify compute savings, latency, routing overhead and statistical uncertainty.
- Provide reproducible experiments, CLI inference and a web dashboard.

## 3. Model Selection and Quantization

| Property | Small model | Large model |
|---|---|---|
| Model | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` |
| Quantization | 4-bit NF4 | 4-bit NF4 |
| Benchmark accuracy | 90.00% | 92.33% |
| Correct answers | 270/300 | 277/300 |
| Mean latency | 17.36 s | 20.31 s |
| Mean estimated decode FLOPs | 0.801 trillion | 1.760 trillion |

NF4 (NormalFloat4) compresses model weights using a 4-bit representation designed for approximately normally distributed weights. This reduces weight storage requirements relative to higher-precision weights. It does not imply that all computations or activations use four bits, or that arithmetic FLOPs fall proportionally with weight precision.

The 4B model is the economical option, while the 8B model has higher aggregate accuracy. However, the larger model does not necessarily answer every question that the smaller model answers correctly.

## 4. System Architecture

```mermaid
flowchart TD
    A[Raw GSM8K question] --> B[Question-only leakage guard]
    B --> C[Structural feature extraction]
    C --> D[Standardization]
    D --> E[L1 Logistic Regression]
    E --> F{Score >= 0.933936?}
    F -->|Yes| G[Qwen3-4B NF4]
    F -->|No| H[Qwen3-8B NF4]
    G --> I[Answer and inference telemetry]
    H --> I
    I --> J[CLI / Web UI / Evaluation]
```

The router is a CPU-based classifier, not a third LLM. It makes a single pre-inference decision; this is not a cascade that first runs the small model and then retries with the large model.

### Offline training versus runtime inference

```mermaid
flowchart LR
    A[Recorded 4B and 8B outputs] --> B[Correctness labels and costs]
    B --> C[Train and validation experiments]
    C --> D[Frozen router and threshold]
    E[New raw question] --> D
    D --> F[Selected LLM]
```

Ground-truth information is used to construct supervised training labels and evaluate predictions, never as a runtime input feature.

## 5. Dataset and Experimental Setup

GSM8K contains grade-school mathematical word problems that often require multiple arithmetic reasoning steps. The repository contains precomputed inference records for both Qwen models.

| Split | Questions | Both correct | Only 8B correct | Only 4B correct | Both wrong |
|---|---:|---:|---:|---:|---:|
| Training | 800 | 716 | 40 | 19 | 25 |
| Validation | 200 | 180 | 8 | 4 | 8 |
| Full training pool | 1,000 | 896 | 48 | 23 | 33 |
| Benchmark | 300 | 259 | 18 | 11 | 12 |

The 1,000-row pool is split deterministically using stratification, seed 42 and a 20% validation fraction. Five-fold stratified cross-validation is performed on the 800 training questions. Model and threshold selection use training and validation only.

### Data integrity and leakage prevention

- Only `question` is whitelisted by `ALLOWED_INFERENCE_FEATURE_COLUMNS`.
- The leakage guard rejects non-whitelisted columns, including answers, correctness, generated tokens, latency, FLOPs and token log probabilities (43 forbidden column names are listed in configuration).
- Boolean normalization explicitly handles strings such as `False` and `0`, avoiding unsafe `astype(bool)` conversion.
- The reported audit found no exact or normalized duplicate questions, no train–benchmark question overlap, missing model answers, non-positive recorded costs or outcome-category mismatches.

> The 300-question benchmark was already observed during earlier iterations. It is not a fresh independent test set. A new untouched benchmark is required to establish stronger generalization claims.

## 6. End-to-End Implementation: Steps 1–6

| Step | Purpose | Output |
|---|---|---|
| 1–3 | Prepare paired 4-bit NF4 model benchmark records | Training and benchmark CSV pools |
| 4 | Establish baseline routing policies | Accuracy, usage, latency and FLOPs comparisons |
| 5 | Engineer features, train classifiers, compare calibration and optimize threshold | Frozen classifier, metadata and threshold |
| 6 | Evaluate routing, analyze errors and expose inference interfaces | Metrics, statistical comparisons, plots, CLI and UI |

### Step 4 — Baseline policies

| Policy | Routing logic |
|---|---|
| Always Small | Every question goes to 4B |
| Always Large | Every question goes to 8B |
| Random | Random model assignment, evaluated across seeds |
| Matched Random | Randomly assigns exactly the same number of questions to 4B as the learned router |
| Length-based | Uses a validation-tuned question-length cutoff (270 characters in the reported policy) |
| Structural Complexity | Uses a validation-tuned structural heuristic |
| Oracle | Uses known model correctness to select a correct model whenever possible; not deployable |

Matched random is particularly important: it controls the model usage rate, so a router cannot claim improvement merely by sending more questions to the small model. Equal usage does not guarantee equal cost because question-specific generated token counts differ.

## 7. Step 5 — Routing Target Design

Let $a_s$ and $a_l$ denote binary correctness of the small and large models for a training question.

The unified label convention is **1 = route to small**, **0 = escalate to large**.

### Strategy A — Small-model correctness (original)

$$
y=a_s
$$

This escalates every question the small model answers incorrectly, even if the large model is also wrong.

### Strategy B — Escalation benefit (selected)

$$
y=1-(1-a_s)a_l
$$

| 4B correct? | 8B correct? | Label | Preferred route | Reason |
|---|---|---:|---|---|
| Yes | Yes | 1 | 4B | Both work; save cost |
| No | Yes | 0 | 8B | Escalation improves correctness |
| Yes | No | 1 | 4B | Small model is correct |
| No | No | 1 | 4B | Escalation offers no correctness benefit |

On 800 training questions, Strategy A creates 65 escalation labels; Strategy B creates only 40. It targets cases where the large model actually helps.

**Important:** the resulting score is an estimate of the chosen routing label, not the probability that the 4B answer will be correct. Both-wrong questions also receive label 1.

### Strategy C — Cost-sensitive utility

$$
U_m=a_m-\lambda\frac{C_m}{\overline C_{l,train}}
$$

$$
B=U_l-U_s,\qquad y=\mathbb{I}(B\leq0),\qquad w_i\propto |B_i|
$$

Here $C_m$ is latency or estimated decode FLOPs, and the denominator is the mean large-model cost on training data. The experiment evaluates lambda values 0.01, 0.05, 0.10 and 0.20. Cost-sensitive sample weighting showed higher cross-validation variance and was not selected.

## 8. Feature Engineering and Ablation

The project uses question-only features, without semantic embeddings or a separate reasoning LLM.

- Existing structural features: 15 features, including question length, word count and numerical/text structure.
- Improved structural features: 26 features covering sentence lengths, number density, unique numbers, signed log-scaled magnitudes, fractions, percentages, operators, currency, punctuation and related cues.
- Math complexity features: 52 keyword/regex indicators.
- Word and character TF-IDF: tested vocabulary limits of 250, 500, 1,000, 1,500 and 2,500.

TF-IDF measures the relative importance of terms using their frequency in a question and rarity across training documents. Feature scaling and vocabulary learning must be fitted within the training pipeline to avoid leakage.

### Feature ablation (E1–E9)

The following results use escalation-benefit labels and logistic regression with C=0.05 and balanced class weights.

| Experiment | Feature set | CV ROC-AUC | Validation ROC-AUC | Val. FLOPs saved (1 pp budget) |
|---|---|---:|---:|---:|
| E1 | 15 existing structural | **0.5860** | 0.7643 | 41.24% |
| E2 | 26 improved structural | 0.5805 | 0.6595 | 48.28% |
| E3 | Word TF-IDF | 0.4841 | 0.6777 | 52.07% |
| E4 | Character TF-IDF | 0.5661 | 0.7676 | 51.17% |
| E5 | Word + character TF-IDF | 0.5264 | 0.7383 | 52.22% |
| E6 | Legacy TF-IDF + E1 | 0.5822 | 0.7695 | 41.51% |
| E7 | E2 + math cues | 0.4346 | 0.7813 | 51.27% |
| E8 | Word TF-IDF + E2 | 0.5754 | 0.6615 | 27.66% |
| E9 | All feature groups | 0.4334 | 0.7819 | 51.27% |

E1 achieves the highest training CV AUC in this ablation. The divergence between CV and validation results for larger feature sets suggests unstable generalization with limited training data. These are not the final tuned classifier results.

## 9. Classifier Training and Selection

A total of 198 configurations across six classifier families were evaluated.

| Classifier | Best CV AUC | Validation AUC | Validation Brier | Val. FLOPs saved |
|---|---:|---:|---:|---:|
| Gradient Boosting | **0.6615** | 0.6458 | 0.0381 | 50.41% |
| Random Forest | 0.6461 | 0.6361 | 0.0396 | 33.25% |
| Logistic Regression (selected) | 0.6419 | 0.7109 | 0.0387 | 34.14% |
| Extra Trees | 0.6189 | 0.6582 | 0.0382 | 44.90% |
| Calibrated Linear SVC | 0.5855 | 0.7376 | 0.0384 | 44.12% |
| Dummy Prior | 0.5000 | 0.5000 | 0.0385 | — |

Model selection balances training CV and validation ranking performance:

$$
S=0.65\,AUC_{CV}+0.35\,AUC_{val}
$$

For the selected logistic regression, the reported composite is 0.6661 (approximately 0.6661–0.6662 using rounded inputs). Gradient boosting has higher CV AUC, but logistic regression has a better composite among the reported configurations.

### Final classifier configuration

```python
LogisticRegression(C=0.1, penalty="l1", class_weight=None)
```

- Feature set: E1, 15 standardized structural features.
- Target: `escalation_benefit`.
- L1 regularization penalizes the sum of absolute coefficients, encouraging sparse weights.
- Only `structural__word_count` remains nonzero, with coefficient −0.1951.

$$
z_j=\frac{x_j-\mu_j}{\sigma_j},\qquad s(x)=\frac{1}{1+e^{-(b+\sum_j w_jz_j)}}
$$

The final score therefore decreases with standardized word count. Despite exploring many features, the deployed classifier effectively behaves like a learned word-count threshold. It does not understand mathematical semantics. This is a key finding rather than a hidden limitation.

### Probability calibration

| Method | CV Brier | Validation Brier | CV AUC |
|---|---:|---:|---:|
| Native logistic regression | 0.0474 | 0.0387 | 0.6419 |
| Platt sigmoid | 0.0475 | 0.0387 | 0.6389 |
| Isotonic | — | 0.0402 | — |
| Constant prior | 0.0475 | 0.0385 | 0.5000 |

Brier score measures mean squared error between predicted label probabilities and actual labels. Lower is better. Native probabilities were retained because calibration did not improve the reported metrics meaningfully. The constant-prior baseline has comparable Brier performance, so the results do not establish strong calibration quality.

## 10. Threshold Optimization and Runtime Routing

The router sends a question to 4B if its score is at least the threshold; otherwise it selects 8B.

$$
r(x)=\begin{cases}4B & s(x)\geq\tau\\8B & s(x)<\tau\end{cases}
$$

Rather than choosing a threshold manually, the improved pipeline searches validation thresholds to reduce estimated decode FLOPs subject to an allowed accuracy loss relative to always-large.

$$
A_{router,val}\geq A_{large,val}-\delta
$$

| Allowed loss | Threshold | Val. accuracy | 4B usage | Latency saved | FLOPs saved |
|---|---:|---:|---:|---:|---:|
| 0 pp | 0.941786 | 94.00% | 43% | 5.48% | 18.69% |
| 0.5 pp | 0.936656 | 93.50% | 61% | 8.55% | 29.54% |
| **1 pp** | **0.933936** | **93.00%** | **70%** | **9.72%** | **34.14%** |
| 1.5 pp | 0.927034 | 92.50% | 82% | 12.19% | 41.11% |
| 2 pp | 0.000000 | 92.00% | 100% | 16.07% | 53.98% |

For the chosen budget, always-large validation accuracy is 94%; therefore the minimum allowed accuracy is 93% (186/200 correct). The selected threshold routes 140/200 validation questions to 4B.

Illustrative runtime examples (scores are hypothetical, not measured predictions):

| Router score | Comparison | Selected model |
|---:|---|---|
| 0.960 | Above threshold | 4B |
| 0.933936 | Equal to threshold | 4B |
| 0.900 | Below threshold | 8B |

The validation accuracy-loss constraint is not a guarantee on future data; the observed benchmark loss is 1.33 pp.

## 11. Evaluation Metrics and Formulas

For N questions, let $r_i$ be the selected model, $a_{i,r_i}$ its correctness, $t_{i,r_i}$ its recorded latency and $f_{i,r_i}$ its estimated decode FLOPs.

| Metric | Formula / interpretation |
|---|---|
| Answer accuracy | $100\times\sum_i a_{i,r_i}/N$ |
| Small-model usage | $100\times N_{4B}/N$ |
| Mean latency | $\sum_i t_{i,r_i}/N$, with router overhead included where measured |
| Estimated decode FLOPs | $2\times P_{active}\times T_{generated}$ per answer |
| Latency savings | $100\times(1-L_{router}/L_{8B})$ |
| FLOPs savings | $100\times(1-F_{router}/F_{8B})$ |
| Accuracy difference | $A_{router}-A_{8B}$ in percentage points |
| ROC-AUC | Ranking quality for routing labels across thresholds; 0.5 is random ranking |
| Brier score | $\frac1N\sum_i(s_i-y_i)^2$ |

**Worked examples:**

- Accuracy: 273 / 300 × 100 = 91.00%.
- Small usage: 196 / 300 × 100 = 65.33%.
- Latency savings: (20.31 − 18.72) / 20.31 × 100 ≈ 7.83% (reported 7.84% using unrounded values).
- FLOPs savings: (1.760 − 1.231) / 1.760 × 100 ≈ 30.06% (reported 30.05% using unrounded values).
- For a nominal 4-billion-parameter dense model generating 100 tokens, estimated decode compute is 2 × 4 billion × 100 = 0.8 trillion FLOPs.

Estimated decode FLOPs are an arithmetic proxy, not measured GPU throughput (FLOP/s), energy, GPU utilization or total prefill-plus-decode cost. NF4 quantization does not directly alter this parameter/token-based estimate.

## 12. Final Benchmark Results

### 12.1 Comparison with all baseline policies

| Policy | Accuracy | 4B usage | Mean latency (s) | Latency saved | Mean decode FLOPs (T) | FLOPs saved |
|---|---:|---:|---:|---:|---:|---:|
| Always Small | 90.00% | 100.0% | 17.36 | 14.53% | 0.801 | 54.49% |
| Always Large | 92.33% | 0.0% | 20.31 | 0.00% | 1.760 | 0.00% |
| Random (seed 42) | 91.67% | 51.7% | 18.61 | 8.39% | 1.261 | 28.36% |
| Matched Random (30-seed mean) | 90.59% | 65.3% | 18.41 | 9.36% | 1.137 | 35.39% |
| Length-based | 90.67% | 66.0% | 18.64 | 8.23% | 1.217 | 30.85% |
| Structural Complexity | 91.00% | 74.7% | 18.36 | 9.63% | 1.111 | 36.89% |
| Original Router v1 | 90.67% | 34.7% | 19.42 | 4.38% | 1.472 | 16.35% |
| **Improved Router v2** | **91.00%** | **65.3%** | **18.72** | **7.84%** | **1.231** | **30.05%** |
| Oracle (non-deployable) | 96.00% | 94.0% | 17.44 | 14.16% | 0.856 | 51.34% |

T denotes trillion estimated floating-point operations per answer. All savings are relative to always-large. The oracle achieves 288/300 correct because at least one model succeeds on 259 + 18 + 11 questions.

### 12.2 Original versus improved router

| Metric | v1 | v2 | Change |
|---|---:|---:|---:|
| Accuracy | 90.67% | 91.00% | +0.33 pp |
| 4B usage | 34.67% | 65.33% | +30.66 pp |
| Latency | 19.42 s | 18.72 s | −0.70 s |
| Latency savings | 4.38% | 7.84% | +3.46 pp |
| Decode FLOPs savings | 16.35% | 30.05% | +13.70 pp |
| Benchmark AUC (own target) | 0.4501 | 0.5747 | Different target definitions |
| Benchmark AUC (4B correctness) | 0.4501 | 0.5562 | +0.1061 |
| Validation Brier (own target) | 0.2124 | 0.0387 | Different target definitions |

The improved router sends 92 additional questions to 4B and answers one additional question correctly. Relative to v1, the percentage of FLOPs saved versus 8B increases by approximately 83.8%; this is not an 83.8% reduction in actual compute.

![Original versus improved accuracy](results_improved/plots/01_original_vs_improved_accuracy.png)

### 12.3 Accuracy–efficiency trade-off

![Accuracy versus estimated decode FLOPs](results_improved/plots/07_pareto_accuracy_vs_flops.png)

The structural-complexity baseline matches v2 accuracy while using less compute and latency. Random seed 42 also has higher accuracy and lower latency, although slightly less FLOPs savings. Therefore v2 is an improvement over v1, not the best policy across every metric.

### 12.4 Matched random comparison

![Matched random versus intelligent routing](results_improved/plots/16_matched_random_vs_intelligent.png)

Across 30 matched-random seeds with exactly 196 questions assigned to 4B, mean accuracy is 90.59%, standard deviation is 0.86 pp and the reported interval for the mean is [90.28%, 90.90%]. The learned router achieves +0.41 pp mean accuracy, but matched random saves more compute (35.39% versus 30.05%). The learned policy tends to send longer, token-heavy questions to the expensive model. A separate 50% random-routing experiment averages 91.19% accuracy across 30 seeds (SD 1.00 pp).

## 13. Error Analysis and Statistical Significance

| Outcome | Total | Routed to 4B | Routed to 8B | Correct routed answers | Mean latency (s) | Mean decode FLOPs (T) |
|---|---:|---:|---:|---:|---:|---:|
| Both correct | 259 | 173 | 86 | 259 | 17.67 | 1.148 |
| Only 8B correct | 18 | 10 | 8 | 8 | 22.55 | 1.577 |
| Only 4B correct | 11 | 6 | 5 | 6 | 30.98 | 2.183 |
| Both wrong | 12 | 7 | 5 | 0 | 24.43 | 1.640 |
| Total | 300 | 196 | 104 | 273 | — | — |

The router captures 8/18 beneficial escalations (44.44%). It misses 10 such opportunities and unnecessarily sends 86 both-correct questions to the expensive model. Five questions that only 4B answers correctly are sent to 8B. The 12 both-wrong questions cannot be fixed by selecting between these recorded answers.

Compared to always-large, the router gains six correct answers from the only-small group but loses ten correct answers from the only-large group: a net loss of four answers. Compared to always-small, it gains eight and loses five: a net gain of three.

### Statistical comparison

Paired bootstrap confidence intervals (5,000 resamples) and exact McNemar tests assess the uncertainty of paired answer-accuracy differences.

| Comparison (v2 minus baseline) | Difference | 95% bootstrap CI | McNemar p-value |
|---|---:|---|---:|
| Always Large | −1.33 pp | [−4.00, +1.33] pp | 0.4545 |
| Always Small | +1.00 pp | [−1.33, +3.33] pp | 0.5811 |
| Original v1 | +0.33 pp | [−2.00, +2.67] pp | 1.000 |
| Matched random representative seed 114 | +0.33 pp | [−1.67, +2.67] pp | 1.000 |

None of these paired accuracy differences is statistically significant at the 5% level. A non-significant result is not proof that the policies are equivalent. The random-seed mean comparison and representative-seed paired test are distinct analyses.

## 14. Problems Identified in v1 and Improvements in v2

| Original problem | Implemented improvement |
|---|---|
| High-dimensional TF-IDF overfit 800 training questions | Feature ablation and sparse structural logistic regression |
| Small-correct target escalated both-wrong questions | Escalation-benefit labels |
| Balanced class weights produced inflated scores | Compare class weighting and calibration; retain native unweighted LR |
| Hardcoded threshold 0.60 | Validation-only constrained threshold search |
| Short-question heuristic forced a 0.95 score floor | Remove heuristic; use consistent batch and single inference |
| Unsafe boolean casting | Explicit boolean normalization |
| Pickled artifacts incompatible across scikit-learn versions | Preserve original artifacts and provide a reproducible retraining pipeline; use compatible dependency versions |
| Limited baseline comparisons | Add matched random, multi-seed evaluation and statistical tests |

## 15. Deployment and Runtime Interfaces

The frozen router supports two backends:

| Backend | Purpose |
|---|---|
| `BenchmarkReplayBackend` | Replay previously recorded results for benchmark evaluation; not new model generation |
| `OpenAICompatibleBackend` | Dispatch to a configured OpenAI-compatible inference service for live generation |

The local Web UI provides an interactive interface, while CLI commands support routing and reproducibility. Live inference requires an available backend serving the configured models. Reported CPU router overhead is 0.050 ms/query in batch mode and 0.198 ms/query in single mode; live API latency is not established by replay results.

## 16. Installation and Reproduction

```bash
git clone https://github.com/ddeep01/Adaptive-LLM-Routing.git
cd Adaptive-LLM-Routing
pip install -r requirements.txt
python -m pytest -v
```

Run the full improvement pipeline (Experiments 0–11):

```bash
python scripts/run_improved_pipeline.py
```

Run a question through the router:

```bash
python scripts/run_step5_infer.py --question "Tom has 3 pens and buys 2 more. How many pens?"
```

Start the dashboard:

```bash
python scripts/run_ui.py --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 in a browser.

Original experiment commands (preserved for reproducibility):

```bash
python scripts/run_step4_baselines.py --split val --seed 42
python scripts/run_step5_train.py
python scripts/run_step6_evaluate.py
```

Use `--original` with `run_step5_infer.py` to select the original router. The repository reports 10 unit/integration tests; run the test command in your environment to confirm.

## 17. Repository Structure and File Responsibilities

```text
Adaptive-LLM-Routing/
├── all_combined_train/       # 1,000 paired benchmark records
├── all_combined_test/        # 300 paired benchmark records
├── artifacts/                # Original router artifacts
├── artifacts_improved/       # Improved frozen router and metadata
├── backups/original/         # Original results/artifact backup
├── results/                  # Original evaluation outputs
├── results_improved/         # Improved CSV/JSON outputs
│   └── plots/                # 17 diagnostic plots
├── scripts/                  # Training, evaluation, inference and UI entry points
├── src/adaptive_router/      # Core implementation
└── tests/                    # Automated tests
```

| Core module | Responsibility |
|---|---|
| `config.py` | Paths, settings, label convention and leakage configuration |
| `data.py` | Data audit, boolean parsing, splitting and routing targets |
| `features.py` | Structural, math cue and TF-IDF extraction; leakage validation |
| `baselines.py` | Baseline routing policies |
| `train_router.py` | Training, classifier selection, calibration and threshold optimization |
| `router.py` | Frozen classifier inference and model selection |
| `metrics.py` | Accuracy, compute, latency and statistical comparisons |
| `evaluate.py` | Benchmark evaluation and outcome analysis |
| `experiments.py` | Experiments 0–11 orchestration |
| `plots.py` | Diagnostic plots |
| `inference.py` | Live API and benchmark replay backends |
| `server.py` | Local HTTP server and web application |
| `static/index.html` | Dashboard front end |

### Important experiment outputs

| File under `results_improved/` | What it explains |
|---|---|
| `data_quality_report.json` | Dataset integrity and leakage audit |
| `class_distribution.csv` | Outcome frequencies and imbalance |
| `routing_label_comparison.csv` | Alternative supervised targets |
| `feature_ablation_results.csv` | E1–E9 feature experiments |
| `hyperparameter_search_results.csv` | Classifier configurations |
| `classifier_comparison.csv` | Model family comparison |
| `selected_router_config.json` | Final selection rationale |
| `calibration_comparison.csv` | Probability calibration experiments |
| `threshold_tolerance_comparison.csv` | Accuracy budget versus efficiency |
| `final_policy_comparison.csv` | Benchmark policy comparison |
| `original_vs_improved_comparison.csv` | v1 versus v2 |
| `random_seed_evaluation.csv` | Random-policy variability |
| `final_outcome_breakdown.csv` | Routing by outcome category |
| `routing_error_analysis.csv` | Per-question errors |
| `statistical_comparison.csv` | Bootstrap intervals and McNemar tests |
| `plots/` | 17 presentation and diagnostic charts |

## 18. Limitations and Future Work

- The minority escalation class contains only 40 training and eight validation examples, limiting the reliability of model and threshold selection.
- The benchmark was previously observed and is not a fresh independent test.
- The final learned router effectively uses word count only; short questions may still be difficult and long questions may be simple.
- The structural baseline is more efficient at equal observed accuracy, and the learned router does not significantly outperform matched random in accuracy.
- Offline replay cannot establish live GPU latency, memory consumption, energy use or throughput under concurrent requests.
- Future experiments should use a larger independent dataset, evaluate a directly matched word-count baseline, optimize expected incremental cost and correctness jointly, and measure live serving behavior under identical hardware and generation settings. These are proposed extensions, not implemented results.

## 19. Conclusion

This project demonstrates a complete pre-inference routing workflow: paired model benchmarking, leakage-free supervised target design, feature ablation, classifier selection, validation-constrained threshold optimization, and statistical evaluation. The improved system achieves **91% answer accuracy with 30.05% estimated decode FLOPs savings and 7.84% latency savings relative to always-large**, while routing 65.33% of questions to the small model.

The main research finding is that routing must be evaluated against strong simple baselines, not only against always-large or an earlier router. Although v2 improves the original implementation, its limited discrimination and cost trade-offs leave room for further work.

## 20. Presentation and Viva Guide

| Question | Short explanation |
|---|---|
| Why use two models? | To balance answer quality and inference cost per question. |
| Why route before generation? | To avoid running both LLMs or spending compute on a failed first attempt. |
| Why use escalation-benefit labels? | Escalate only where the large model succeeds and the small model fails. |
| Why not use answer confidence? | It becomes available after inference, violating pre-inference routing. |
| Why logistic regression? | Good combined CV/validation AUC, low overhead and interpretable sparse coefficients. |
| Why threshold 0.933936? | It was selected on validation under a one-percentage-point accuracy-loss budget. |
| Is the score answer correctness probability? | No. It predicts the escalation-benefit routing label. |
| Why matched random? | To compare policies at identical small-model usage. |
| Is v2 better than every baseline? | No. Structural complexity matches its accuracy with better efficiency on this benchmark. |
| Why is the oracle not deployable? | It requires knowledge of correctness before choosing the model. |
| What is the key contribution? | A reproducible, leakage-aware experimental framework for evaluating accuracy–efficiency routing trade-offs. |

## References

- [Project repository](https://github.com/ddeep01/Adaptive-LLM-Routing)
- [GSM8K dataset](https://github.com/openai/grade-school-math)
- [Qwen3-4B model](https://huggingface.co/Qwen/Qwen3-4B)
- [Qwen3-8B model](https://huggingface.co/Qwen/Qwen3-8B)
- [Scikit-learn documentation](https://scikit-learn.org/stable/)
