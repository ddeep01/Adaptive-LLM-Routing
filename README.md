# Adaptive LLM Routing

**Sending each math question to a small or a large LLM, decided before either model runs.**

Models: `Qwen3-4B` (small) and `Qwen3-8B` (large), both 4-bit NF4 · Dataset: GSM8K · Router: L1 logistic regression

---

## Contents

1. [Introduction](#1-introduction)
2. [Dataset: GSM8K](#2-dataset-gsm8k)
3. [The two models](#3-the-two-models)
4. [Building the routing dataset](#4-building-the-routing-dataset)
5. [Baselines](#5-baselines)
6. [The intelligent router](#6-the-intelligent-router)
7. [Threshold selection](#7-threshold-selection)
8. [Test-set results](#8-test-set-results)
9. [Weaknesses](#9-weaknesses)
10. [Future improvements](#10-future-improvements)
11. [Conclusion](#11-conclusion)
12. [How to reproduce the results](#12-how-to-reproduce-the-results)
13. [Project structure](#13-project-structure)

---

## 1. Introduction

Large language models are more accurate than small ones, but they are also slower and cost more to run. On easy questions a small model is often just as good. Sending every question to the large model wastes compute, and sending every question to the small model loses accuracy.

**Goal:** build a small, fast **router** that reads a question and decides, *before any LLM runs*, whether to send it to:

- the **small model** (Qwen3-4B), which is cheap and fast, or
- the **large model** (Qwen3-8B), which is more accurate but costs more.

The router is not another LLM. It is a lightweight scikit-learn classifier running on CPU that takes about **0.2 ms per question**. It only looks at the question text. It never sees the answer, the model outputs or any other information that only exists after generation.

**What we want to show:** that a router can keep accuracy close to "always use the large model" while saving a meaningful share of compute.

---

## 2. Dataset: GSM8K

[GSM8K](https://huggingface.co/datasets/openai/gsm8k) (Grade School Math 8K) is a dataset from OpenAI of **8,792 grade-school math word problems** (7,473 train / 1,319 test). Each problem:

- is written in natural language,
- needs **2 to 8 steps** of basic arithmetic (+, −, ×, ÷) to solve,
- comes with a worked solution whose final line is `#### <number>`.

Example:

> *Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?*
> Answer: `... #### 72`

**Why GSM8K?**

- **Exact correctness check.** Every answer is a single number, so we can automatically tell whether a model was right or wrong. That gives us a clean training label for the router.
- **Difficulty varies.** Some problems take one step and others take many. That spread is exactly what a router needs: some questions are fine for the small model and some need the large one.
- **Well known.** It is a standard reasoning benchmark, so the results are easy to put in context.

**Why only a subset?** Every question has to be answered by *both* LLMs on a GPU. Each answer takes about 15–20 s on a Colab GPU, so the full dataset would take days. Because of these compute limits we sampled at random (seed 42):

| Split | Source | Questions | Used for |
|---|---|---:|---|
| Training pool | GSM8K train | **1,000** | Router training (800) + validation (200) |
| Test set | GSM8K test | **300** | Final evaluation only |

The 1,000-question pool is split into **800 train / 200 validation** using a stratified split (seed 42). The 300 test questions come from GSM8K's own test split, so no test question appears in training. This is checked automatically.

---

## 3. The two models

| | Small model | Large model |
|---|---|---|
| Model | [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) |
| Parameters | ~4 billion | ~8 billion |
| Precision | 4-bit NF4 | 4-bit NF4 |
| Peak GPU memory (measured) | ~2.9 GB | ~6.1–6.4 GB |

Both are open-weight models from Alibaba's Qwen3 family. We picked two models **from the same family** so the only real difference is size: same tokenizer, same training recipe, same prompt format. The 8B model has roughly twice the parameters, so each token costs about twice as much compute to generate.

Both models were run the same way: **greedy decoding** (deterministic), **non-thinking mode** (`enable_thinking=False`), at most 512 new tokens, and this system prompt:
`"Solve the math problem. Return a concise final answer in the form #### <number>."`

### Why 4-bit quantization, and which format?

An 8B model stored in 16-bit precision needs about **16 GB just for its weights**, which does not fit on a free Colab T4 GPU (16 GB total). We therefore loaded both models in **4-bit NF4 (NormalFloat-4)** using `bitsandbytes`:

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # NormalFloat-4
    bnb_4bit_use_double_quant=True,     # also quantize the scaling constants
    bnb_4bit_compute_dtype=torch.bfloat16,  # or float16 if bf16 is not supported
)
```

- **NF4** stores each weight in 4 bits using 16 levels spaced for normally distributed values, which is how neural-network weights are roughly distributed. This loses less accuracy than plain 4-bit integers.
- **Double quantization** also compresses the per-block scaling factors, which saves a little more memory.
- Weights are stored in 4 bits but **computation runs in bf16/fp16**: weights are de-quantized on the fly.
- The result is about a **4× smaller memory footprint**, so both models fit on a single Colab GPU. Using the same precision for both keeps the comparison fair.

---

## 4. Building the routing dataset

Notebook: [`build_dataset/build_gsm8k_routing_dataset.ipynb`](build_dataset/build_gsm8k_routing_dataset.ipynb) (runs on Google Colab with a GPU)

```mermaid
flowchart LR
    A["GSM8K parquet files"] --> B["Sample 1000 train / 300 test"]
    B --> C["Run Qwen3-4B on every question"]
    B --> D["Run Qwen3-8B on every question"]
    C --> E["Compare each answer with ground truth"]
    D --> E
    E --> F["Merge into one row per question"]
    F --> G["all_combined_train/ and all_combined_test/ CSVs"]
```

For **every** question, both models generate an answer, and we record:

| Recorded per model | Description |
|---|---|
| `model_answer`, `predicted_numeric` | Generated text and the extracted final number |
| `is_correct` | Whether the predicted number matches the ground-truth number |
| `latency_seconds`, `time_to_first_token_seconds` | Generation time |
| `generated_tokens`, `prompt_tokens` | Token counts |
| `estimated_decode_flops` | `2 × parameters × generated_tokens` (a rough compute estimate) |
| `gpu_peak_allocated_gb` | Peak GPU memory |
| `mean_token_logprob` etc. | Model confidence signals (kept for analysis only, never given to the router) |

### Model results on the data

| Split | Model | Accuracy | Mean latency | Mean decode FLOPs |
|---|---|---:|---:|---:|
| Train pool (1,000) | Qwen3-4B | 91.9% | 15.79 s | 0.75 T |
| Train pool (1,000) | Qwen3-8B | 94.4% | 18.73 s | 1.61 T |
| Test (300) | Qwen3-4B | 90.0% | 17.36 s | 0.80 T |
| Test (300) | Qwen3-8B | 92.3% | 20.31 s | 1.76 T |

*T = trillion floating-point operations per answer.*

The 8B model is about **2.3 percentage points more accurate**, but it takes **~17% longer** and uses **~2.2× more compute** per answer.

### Routing outcome categories and the target label

Comparing the two models on each question gives one of four outcomes:

| Outcome | Train pool (1,000) | Test (300) | Best choice |
|---|---:|---:|---|
| `both_correct` | 896 | 259 | **4B** (same answer, cheaper) |
| `only_large_correct` | 48 | 18 | **8B** (the only case where escalation helps) |
| `only_small_correct` | 23 | 11 | **4B** |
| `both_wrong` | 33 | 12 | **4B** (8B doesn't help, so save cost) |

From this we build the **routing target label** that the router learns to predict:

> **label = 0 (send to 8B)** only when the 4B model is wrong *and* the 8B model is right.
> **label = 1 (send to 4B)** in every other case.

In other words, we only escalate when the larger model actually fixes the answer. This is called the **"escalation benefit"** label. An **oracle** that always picks correctly would reach **96.0%** on the test set (288/300), which is the best any router could do with these two models.

Note how imbalanced the problem is: only **~5%** of questions (48 of 1,000) actually need the large model.

---

## 5. Baselines

Before building anything clever, we measure three simple policies that need no learning:

| Baseline | Rule |
|---|---|
| **Always Small** | Send every question to Qwen3-4B |
| **Always Large** | Send every question to Qwen3-8B |
| **Random** | Flip a fair coin for each question (seed 42) |

"Saved" columns are measured relative to Always Large.

### Validation set (200 questions)

| Policy | Correct | Accuracy | Sent to 4B | Mean latency | Latency saved | FLOPs saved |
|---|---:|---:|---:|---:|---:|---:|
| Always Small | 184 / 200 | 92.0% | 100% | 16.83 s | 16.1% | 54.0% |
| Always Large | 188 / 200 | 94.0% | 0% | 20.06 s | 0.0% | 0.0% |
| Random (seed 42) | 186 / 200 | 93.0% | 52% | 18.35 s | 8.5% | 29.1% |

### Test set (300 questions)

| Policy | Correct | Accuracy | Sent to 4B | Mean latency | Latency saved | FLOPs saved |
|---|---:|---:|---:|---:|---:|---:|
| Always Small | 270 / 300 | 90.0% | 100% | 17.36 s | 14.5% | 54.5% |
| Always Large | 277 / 300 | 92.3% | 0% | 20.31 s | 0.0% | 0.0% |
| Random (seed 42) | 275 / 300 | 91.7% | 51.7% | 18.61 s | 8.4% | 28.4% |

The two "always" baselines are the ends of the trade-off: Always Large is the accuracy ceiling for a single model, and Always Small is the cheapest option. A router is only useful if it lands at a better point between them than random routing does.

---

## 6. The intelligent router

### Why a learned router?

Random routing saves compute but chooses blindly, so it is just as likely to send a hard question to the small model as an easy one. A learned router can look at the question (its length, how many numbers it contains, whether it has fractions or percentages, and so on) and estimate whether the small model is enough.

**Options we considered for the router:**

| Option | Pros | Cons | Used? |
|---|---|---|---|
| Hand-written rules (e.g. "long question → 8B") | Simple, transparent | Thresholds are guesses | Tested as an extra baseline |
| Run 4B first, escalate if unsure (cascade) | Uses model confidence | Pays for the 4B run on every question, which adds latency | No |
| Another LLM as the judge | Understands meaning | Expensive, which defeats the purpose | No |
| **Small ML classifier on question features** | **Microseconds on CPU, trainable, explainable** | Limited understanding of meaning | **Yes** |

**Features.** The router only sees the question text. From it we extract 15 structural features: character length, word count, sentence count, number of numbers, size of the largest number, decimals, fractions, percentages, currency/units, arithmetic keywords, commas and question marks. We also tried TF-IDF words, character n-grams and extra math keyword features. They did not generalize better on this small dataset (see `results/feature_ablation_results.csv`).

### System architecture: from question to LLM

```mermaid
flowchart TD
    Q["New math question (text only)"] --> F["Extract 15 structural features<br/>(length, numbers, fractions, %…)"]
    F --> S["Standardize features"]
    S --> C["Logistic regression<br/>score = P(small model is enough)"]
    C --> D{"score ≥ 0.9339 ?"}
    D -- Yes --> SM["Qwen3-4B (small, cheap)"]
    D -- No --> LG["Qwen3-8B (large, accurate)"]
    SM --> A["Answer"]
    LG --> A
```

The router makes **one decision per question**: only the chosen LLM runs.

### Validation results for the three classifier variants

We compared three classifier families. For each one we tried several hyper-parameters and feature sets (198 configurations in total) and kept the best by the selection score described below. Every model was trained on the 800 training questions with 5-fold cross-validation, then scored on the 200 validation questions. Each model's own threshold was tuned on validation with the same rule as in [Section 7](#7-threshold-selection), keeping accuracy within 1 point of Always Large.

| Classifier | Best configuration | CV ROC-AUC | Val ROC-AUC | Selection score | Val accuracy | Sent to 4B | Val FLOPs saved |
|---|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** ✅ | 15 structural features, L1, C = 0.1 | 0.642 | **0.711** | **0.666** | 93.0% | 70.0% | 34.1% |
| Random Forest | extended structural, 200 trees, depth 8 | 0.642 | 0.667 | 0.651 | 93.0% | 70.0% | 35.5% |
| Gradient Boosting | extended structural, 50 trees, depth 2 | 0.636 | 0.695 | 0.657 | 93.0% | 94.5% | 50.3% |

*Selection score = 0.65 × CV ROC-AUC + 0.35 × Validation ROC-AUC. ROC-AUC measures how well the router ranks "needs 8B" questions below "4B is fine" questions; 0.5 is random guessing and 1.0 is perfect.*

**Why logistic regression?** It has the best selection score, meaning it ranks questions most consistently across both cross-validation and validation. It is also the simplest and fastest model and is fully explainable. Gradient boosting saved more FLOPs on validation, but it did so by sending 94.5% of questions to 4B, which makes it close to Always Small. Its ranking quality was lower, so we did not trust that saving to hold on new data.

Interesting finding: because of the L1 penalty, the final logistic regression keeps **only one non-zero weight, `word_count`** (coefficient −0.195). In practice, the router learned that **longer questions are more likely to need the large model**.

---

## 7. Threshold selection

The router outputs a score between 0 and 1, an estimate of "the small model is enough for this question". A **threshold τ** turns that score into a decision:

```
score ≥ τ  →  Qwen3-4B (small)
score <  τ  →  Qwen3-8B (large)
```

Because 95% of training labels are "4B is enough", all scores fall in a narrow band (about 0.86 to 0.95 on validation). A default threshold such as 0.5 would send *everything* to 4B, so the threshold has to be tuned.

### How the threshold is chosen (validation set only)

1. **Score** all 200 validation questions with the trained router.
2. **List candidate thresholds**: every distinct validation score, the midpoints between neighbouring scores, and a 0–1 grid (161 candidates in total).
3. For each candidate, **simulate routing** on validation and compute accuracy, % sent to 4B, latency and FLOPs.
4. **Accuracy rule:** keep only thresholds whose accuracy is **at most 1 percentage point below Always Large**. Always Large gets 94.0% on validation, so the router must reach **≥ 93.0% (≥ 186/200 correct)**.
5. From the thresholds that pass, **pick the one with the largest FLOPs saving**. Ties are broken by higher accuracy, then lower latency.

The test set is never used for this choice.

### Validation sweep (selected rows)

| Threshold τ | Correct | Val accuracy | Sent to 4B | Latency saved | FLOPs saved | Passes ≥ 93%? |
|---:|---:|---:|---:|---:|---:|:---:|
| 0.0000 (= Always Small) | 184 | 92.0% | 100.0% | 16.1% | 54.0% | ✗ |
| 0.9199 | 183 | 91.5% | 88.5% | 13.8% | 45.8% | ✗ |
| 0.9270 | 185 | 92.5% | 82.0% | 12.2% | 41.1% | ✗ |
| 0.9300 | 185 | 92.5% | 78.0% | 11.1% | 38.6% | ✗ |
| **0.9339** ✅ | **186** | **93.0%** | **70.0%** | **9.7%** | **34.1%** | ✓ |
| 0.9367 | 187 | 93.5% | 61.0% | 8.6% | 29.5% | ✓ |
| 0.9399 | 186 | 93.0% | 50.5% | 6.5% | 23.0% | ✓ |
| 0.9418 | 188 | 94.0% | 43.0% | 5.5% | 18.7% | ✓ |
| 0.9451 | 188 | 94.0% | 28.0% | 3.8% | 12.3% | ✓ |
| 0.9500 | 188 | 94.0% | 6.0% | 0.7% | 2.4% | ✓ |
| 1.0000 (= Always Large) | 188 | 94.0% | 0.0% | 0.0% | 0.0% | ✓ |

**Chosen threshold: τ = 0.933936.** It is the lowest threshold that still meets the 93% accuracy floor, so it sends as many questions to 4B as possible (70%) while staying within the accuracy budget. Below it, accuracy drops to 92.5%. Above it, accuracy stays similar but less compute is saved.

### Effect of the accuracy budget

We repeated the selection with different allowed accuracy losses to show the trade-off. We use **1 point** as our main setting:

| Allowed accuracy loss | Chosen τ | Val accuracy | Sent to 4B | Latency saved | FLOPs saved |
|---:|---:|---:|---:|---:|---:|
| 0 pp | 0.9418 | 94.0% | 43% | 5.5% | 18.7% |
| 0.5 pp | 0.9367 | 93.5% | 61% | 8.6% | 29.5% |
| **1 pp** ✅ | **0.9339** | **93.0%** | **70%** | **9.7%** | **34.1%** |
| 1.5 pp | 0.9270 | 92.5% | 82% | 12.2% | 41.1% |
| 2 pp | 0.0000 | 92.0% | 100% | 16.1% | 54.0% |

At 2 pp the budget is loose enough that Always Small already qualifies, so the router stops adding value. At 0 pp it saves very little. **1 pp** sits in the useful middle.

---

## 8. Test-set results

The router and threshold were frozen after validation, then evaluated **once** on the 300 unseen test questions.

| Policy | Correct | Accuracy | Sent to 4B | Mean latency | Latency saved | Mean FLOPs | FLOPs saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always Small | 270 | 90.0% | 100% | 17.36 s | 14.5% | 0.80 T | 54.5% |
| Always Large | 277 | 92.3% | 0% | 20.31 s | 0.0% | 1.76 T | 0.0% |
| Random (seed 42) | 275 | 91.7% | 51.7% | 18.61 s | 8.4% | 1.26 T | 28.4% |
| **Intelligent Router (τ = 0.934)** | **273** | **91.0%** | **65.3%** | **18.72 s** | **7.8%** | **1.23 T** | **30.0%** |
| *Oracle (upper bound, not deployable)* | *288* | *96.0%* | *94.0%* | *17.44 s* | *14.2%* | *0.86 T* | *51.3%* |

Router overhead: **0.20 ms per question** (single query on CPU), which is negligible next to ~18 s of LLM generation.

**How to read this:**

- **vs Always Large:** the router saves **30% of decode compute** and **7.8% latency**, at a cost of **1.3 points** of accuracy (4 fewer correct answers out of 300). That is close to the 1-point budget set on validation.
- **vs Always Small:** the router answers **3 more questions correctly** (+1.0 point).
- **vs Random:** on this test set, random routing with seed 42 was slightly more accurate and about as cheap. Averaged over 30 random seeds, a random router that sends the **same number** of questions to 4B (196) scores **90.6%**, so the learned router (91.0%) beats it by only **+0.4 points**. None of these accuracy differences is statistically significant (paired bootstrap and McNemar tests, p > 0.05; see `results/statistical_comparison.csv`).

**Where the router's choices went (test set):**

| Outcome | Questions | Sent to 4B | Sent to 8B | Answered correctly |
|---|---:|---:|---:|---:|
| both_correct | 259 | 173 | 86 | 259 |
| only_large_correct | 18 | 10 | **8** ✓ | 8 |
| only_small_correct | 11 | **6** ✓ | 5 | 6 |
| both_wrong | 12 | 7 | 5 | 0 |

The router caught 8 of the 18 questions that really needed the 8B model, but it also sent 86 "easy" questions to 8B that 4B could have answered.

---

## 9. Weaknesses

1. **The router only uses question length.** After L1 regularization, the only feature with a non-zero weight is `word_count`. Long questions are not always hard and short questions are not always easy, so its ranking ability on test is weak (ROC-AUC 0.57).
2. **Very few "needs 8B" examples.** Only 40 training and 8 validation questions have the label "send to 8B". With so few examples, the classifier and the chosen threshold are noisy: the 1-point validation budget became a 1.3-point loss on test, and the gain over random routing is not statistically significant.
3. **Costs are replayed, not measured live.** Latency and FLOPs come from the recorded Colab runs. Decode FLOPs are an estimate (`2 × params × tokens`), not real GPU throughput or energy use.

---

## 10. Future improvements

1. **More data, especially hard questions.** Run both models on the full GSM8K set (or harder datasets such as MATH) so the router sees hundreds of "needs 8B" examples instead of 40.
2. **Richer question understanding.** Use sentence embeddings from a small encoder model, or signals such as the number of reasoning steps, so the router can recognize difficulty beyond length.
3. **Cascade routing.** Run 4B first and escalate to 8B only when its own confidence (token log-probabilities, which we already record) is low. Then compare that cost against our pre-generation router.

---

## 11. Conclusion

We built a complete, leakage-free pipeline that routes GSM8K questions between Qwen3-4B and Qwen3-8B **before either model runs**. We collected paired results for both models, defined an "escalation benefit" label, compared three classifier families, and chose a threshold on validation data only under a 1-point accuracy budget.

On the 300 unseen test questions, the router reaches **91.0% accuracy** while sending **65% of questions to the small model**, which saves **30% of decode compute** and **7.8% of latency** compared with always using the large model. Its routing decision costs only 0.2 ms.

The main lesson is that **simple question features carry only a weak difficulty signal**: the router mostly learned "long question → large model", and its advantage over random routing is small. The pipeline, baselines and evaluation are ready for richer features and larger datasets, which is where the remaining gap to the oracle (96%) lies.

---

## 12. How to reproduce the results

### Step 0: Requirements

- Python **3.10+**
- Steps 2–6 run on a normal **CPU** (no GPU needed).
- Step 1 (optional) needs a **GPU**, e.g. Google Colab.

### Step 1 (optional): Rebuild the model-results dataset on a GPU

The repository already contains the results of this step in `all_combined_train/` and `all_combined_test/`, so you can skip it. To regenerate them:

1. Download the GSM8K parquet files (`train-00000-of-00001.parquet`, `test-00000-of-00001.parquet`) from [huggingface.co/datasets/openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (`main` config).
2. Upload them to Google Drive under `MyDrive/MLSE_Project/`.
3. Open `build_dataset/build_gsm8k_routing_dataset.ipynb` in Colab and pick a **GPU runtime**.
4. Run all cells. The notebook samples 1,000 train and 300 test questions (seed 42), runs Qwen3-4B and Qwen3-8B on each one, and saves checkpoints so it can resume after a disconnect. This takes several hours.
5. Copy the output files into the repository:
   - `gsm8k_train_qwen_4bit_results.csv` → `all_combined_train/`
   - `gsm8k_test_qwen_4bit_results.csv` → `all_combined_test/`

### Step 2: Get the code and install dependencies

```bash
git clone https://github.com/ddeep01/Adaptive-LLM-Routing.git
```

```bash
cd Adaptive-LLM-Routing
```

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` instead.

```bash
pip install -r requirements.txt
```

### Step 3: Run the tests

```bash
python -m pytest -v
```

All 10 tests should pass. They check data loading, leakage protection, labels, baselines, metrics, threshold selection, the saved router and the web API.

### Step 4: Run the full pipeline

```bash
python scripts/run_pipeline.py
```

This one command runs every experiment in order and takes a few minutes on a laptop:

| Experiment | What it does | Main output in `results/` |
|---|---|---|
| 1 | Data audit (duplicates, train/test overlap, label checks) | `data_quality_report.json`, `class_distribution.csv` |
| 0 | Re-trains the project's first router (TF-IDF, threshold 0.60) for comparison | `original_vs_improved_comparison.csv` |
| 2 | Compares routing label definitions | `routing_label_comparison.csv` |
| 3–5 | Feature ablation (structural, TF-IDF, math features) | `feature_ablation_results.csv` |
| 6–7 | Classifier and hyper-parameter search (198 configs) | `classifier_comparison.csv`, `hyperparameter_search_results.csv` |
| 8 | Probability calibration check | `calibration_comparison.csv` |
| 9 | **Threshold selection on validation** | `validation_threshold_sweep.csv`, `threshold_tolerance_comparison.csv` |
| 10 | Freezes the chosen router | `artifacts/intelligent_router.joblib`, `artifacts/router_metadata.json` |
| 11 | **One-time evaluation on the 300 test questions** + baselines and statistics | `final_policy_comparison.csv`, `final_outcome_breakdown.csv`, `statistical_comparison.csv`, `plots/*.png` |

The run is deterministic (seed 42), so it reproduces the numbers in this README. The final router, threshold and test results are identical on any machine. Tree-model rows in the search tables (random forest, gradient boosting) can shift in the third decimal between scikit-learn versions. Use `--allowed-accuracy-loss 0.005` to try a different accuracy budget.

### Step 5: Route your own questions

```bash
python scripts/route_question.py --question "Tom has 3 pens and buys 2 more. How many pens does he have?"
```

The output is a JSON object with the router score and the selected model (`Qwen/Qwen3-4B` or `Qwen/Qwen3-8B`).

### Step 6 (optional): Open the web dashboard

```bash
python scripts/run_ui.py --port 8000
```

Then open <http://127.0.0.1:8000>. The dashboard shows routing decisions, results tables and all plots. It answers questions in **benchmark-replay** mode, which uses the recorded answers. Live generation needs an OpenAI-compatible server (for example vLLM or Ollama) serving both Qwen models.

---

## 13. Project structure

```text
Adaptive-LLM-Routing/
├── build_dataset/
│   └── build_gsm8k_routing_dataset.ipynb   # Colab notebook: runs both LLMs on GSM8K (Section 4)
├── all_combined_train/                     # 1,000-question pool with both models' results
│   ├── gsm8k_train_qwen_4bit_results.csv   #   ← main training data
│   ├── gsm8k_routing_outcome_counts_4bit.csv
│   └── gsm8k_run_summary_4bit.csv          #   raw per-chunk summary written by the notebook
├── all_combined_test/                      # 300-question test set with both models' results
│   └── (same three files for the test split)
├── artifacts/
│   ├── intelligent_router.joblib           # final frozen router
│   └── router_metadata.json                # its threshold, features and validation metrics
├── results/                                # every table and plot from scripts/run_pipeline.py
│   └── plots/
├── scripts/
│   ├── run_pipeline.py                     # runs all experiments end-to-end
│   ├── route_question.py                   # route a question from the command line
│   └── run_ui.py                           # start the web dashboard
├── src/adaptive_router/
│   ├── config.py        # paths, model names, leakage blacklist, default settings
│   ├── data.py          # loading, validation, train/val split, routing labels
│   ├── features.py      # question-only feature extraction (+ leakage guard)
│   ├── baselines.py     # Always Small/Large, Random and other baseline policies
│   ├── train_router.py  # classifier building, training, threshold optimization
│   ├── experiments.py   # Experiments 0–11 (called by run_pipeline.py)
│   ├── metrics.py       # accuracy, latency, FLOPs and statistical tests
│   ├── evaluate.py      # per-outcome breakdown of routing decisions
│   ├── plots.py         # result plots
│   ├── router.py        # IntelligentRouter: load the artifact and route questions
│   ├── inference.py     # LLM back-ends (benchmark replay / OpenAI-compatible API)
│   ├── server.py        # web dashboard back-end
│   └── static/index.html
├── tests/test_routing_pipeline.py
├── requirements.txt
└── pyproject.toml
```

---

## References

- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021: <https://arxiv.org/abs/2110.14168>
- Qwen3 models: <https://huggingface.co/Qwen/Qwen3-4B>, <https://huggingface.co/Qwen/Qwen3-8B>
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4 and double quantization), 2023: <https://arxiv.org/abs/2305.14314>
- scikit-learn: <https://scikit-learn.org>
