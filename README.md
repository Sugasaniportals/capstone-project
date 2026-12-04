# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end analytics, machine learning, and LLM support system built on synthetic subscriber, recharge, ticket, and policy data (all monetary values in INR). It connects four stages into one reproducible pipeline:

- **Part A (Data Foundation):** Audits messy raw CSV exports, cleans and standardises subscriber and recharge records without leaking imputation across splits, stores them in SQLite (`data/tataplay.db`), and executes analytical SQL queries (`sql/queries.sql`).
- **Part B (Churn Prediction):** Builds leak-free point-in-time features (`features.py`), demonstrates target leakage, evaluates baselines and depth-swept trees, tunes Logistic Regression and Random Forest with 5-fold Stratified CV, selects cost-optimal thresholds on validation data (`INR 1,200` FN / `INR 300` FP), and persists the selected pipeline (`outputs/churn_model.joblib`) and test scores (`outputs/test_scores.csv`).
- **Part C (Segmentation, Spend & Revenue at Risk):** Clusters subscribers with K-means (`outputs/segments.csv`), analyses collinearity among viewing features with Ridge and Lasso spend models, and ranks the top 15 test subscribers by expected revenue at risk (`outputs/retention_priority.csv`).
- **Part D (Support & Retention Copilot):** Implements a retry-capable LLM client (`llm_client.py`) backed by `mock_llm.py` (with an env-configured live switch), compares classification prompts (`outputs/ticket_classification.csv`), enforces Pydantic schema validation with self-correction retries (`outputs/ticket_extractions.jsonl`), evaluates a ChromaDB policy RAG assistant (`policy_rag.py`, `outputs/rag_eval.csv`), and generates validated, policy-grounded retention briefs (`copilot.py`, `outputs/retention_briefs.jsonl`).

**Environment & Package Versions:** Python `3.11.18`, `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9` (using Chroma's built-in `ONNXMiniLM_L6_V2` embedding function), `requests==2.34.2`.

---

## Reproduce

Run the following commands from the repository root in order:

1. `python3.11 -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d.py`
9. `python copilot.py`

> **Optional Live LLM Mode:** By default, `llm_client.py` routes requests to the deterministic offline `mock_llm.py`. Setting `LLM_MODE=live` and providing `OPENROUTER_API_KEY` (and optionally `LLM_API_URL`) in a `.env` file (excluded via `.gitignore`) switches `call_llm` to live `requests.post` calls without code changes.

---

## Part A

### 1. Raw Data Audit

#### `data/raw/subscribers.csv` — Shape: `2,415` rows × `17` columns

| Column | Dtype | Missing Count | Missing % |
|---|---:|---:|---:|
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

#### `data/raw/recharges.csv` — Shape: `13,055` rows × `6` columns

| Column | Dtype | Missing Count | Missing % |
|---|---:|---:|---:|
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

#### Key Audit Checkpoints

- **Subscribers (`subscribers.csv`):** `2,415` rows, `15` exact duplicate rows, `2,400` distinct `subscriber_id`, `99` blank `age`, `6` `age` values outside 10–100, `116` blank `payment_mode`, `22` distinct raw `city` spellings, `6` distinct raw `auto_renew` spellings, `516` blank `next_cycle_recharge_inr`.
- **Recharges (`recharges.csv`):** `13,055` rows, `60` exact duplicate rows, `12,995` distinct `recharge_id`, `366` `amount_inr` values that are not plain numbers, `6` distinct raw `status` spellings, `10` rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 2. Cleaning Rules & Counts

- **Missing-value policy:** No missing values (`age`, `payment_mode`, `next_cycle_recharge_inr`) were filled in Part A because imputation parameters (medians/modes) must be learned strictly on the training split in Part B so that validation and test rows never influence preprocessing.
- **Subscribers cleaning (`data/clean/subscribers.csv`):**
  - Removed `15` exact duplicate rows (`2,400` remain).
  - Trimmed whitespace, lower-cased, and mapped `city` aliases (`Bangalore -> Bengaluru`, `Bombay -> Mumbai`, `Madras -> Chennai`, `Calcutta -> Kolkata`, `New Delhi -> Delhi`, `Hyd -> Hyderabad`): `892` rows changed. Final counts: **Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156**.
  - Standardised `auto_renew` (`y/yes -> Yes`, `n/no -> No`): `695` rows changed. Final counts: **No 1,355, Yes 1,045**.
  - Turned `6` impossible `age` values outside `[10, 100]` into `NaN`: **104 missing `age`** and **114 missing `payment_mode`** remain after deduplication.
  - Churned subscribers: **514 of 2,400 (21.42%)**.
- **Recharges cleaning (`data/clean/recharges.csv`):**
  - Removed `60` exact duplicate rows, then removed `10` orphan rows with unknown `subscriber_id` (`12,985` remain).
  - Lower-cased `status`: `5,099` rows changed. Final counts: **success 11,442, failed 1,422, pending 121**.
  - Converted `amount_inr` to integer, rebuilding `364` non-numeric text entries (such as `"INR 498"`) from each subscriber's `monthly_recharge_inr`.
  - Parsed `recharge_date` as ISO date `YYYY-MM-DD`.
  - Total successful recharge amount: **INR 6,457,573**.
- **Plans (`data/clean/plans.csv`):** Copied unchanged (`6` plans).

### 3. SQLite Storage & Queries (`data/tataplay.db`, `sql/queries.sql`)

#### Q1 — Revenue by plan (successful recharges only)

| Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` confirmation on the top row (`Premium`): total `1,471,199`, average `860.35`, distinct subscribers `339`.

#### Q2 — Subscribers who never successfully recharged

- **Result:** `76` subscribers have zero successful recharges, of whom **`68` have `tenure_months = 0`**.
- **Why `INNER JOIN` hides them:** An `INNER JOIN` between `subscribers` and successful `recharges` keeps only rows with a matching `subscriber_id` on both sides, silently dropping all subscribers who have no successful recharge records. A `LEFT JOIN` filtered by `WHERE r.recharge_id IS NULL` preserves the subscriber table as the anchor and exposes those `76` un-recharged accounts.

#### Q3 — Spending rank within a city (successful recharges only)

- **Subscribers with `RANK() = 1` per city:** Bengaluru `10`, Chennai `10`, Delhi `5`, Hyderabad `5`, Kolkata `2`, Mumbai `6`, Pune `4` (while `ROW_NUMBER() = 1` is always `1` per city).
- **Kolkata first four rows:**

| `subscriber_id` | `city` | `total_amount_inr` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
|---|---|---:|---:|---:|---:|
| TP00074 | Kolkata | 6,876 | 1 | 1 | 1 |
| TP00917 | Kolkata | 6,876 | 1 | 1 | 2 |
| TP00143 | Kolkata | 6,582 | 3 | 2 | 3 |
| TP01355 | Kolkata | 6,582 | 3 | 2 | 4 |

- **Choice of ranking function:** Use `RANK()` when returning "the top spender(s) per city" because `RANK() = 1` preserves all tied co-leaders (e.g., both `TP00074` and `TP00917` in Kolkata at INR 6,876), whereas `ROW_NUMBER()` arbitrarily drops tied co-winners and `DENSE_RANK()` matches `RANK()` at rank 1 but compresses subsequent rank positions so it hides how many subscribers actually sit ahead of rank 2+.

#### Q4 — Running total for `TP00010`

| `recharge_id` | `recharge_date` | `amount_inr` | `running_total_inr` |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

---

## Part B

### 1. Problem Framing

| Framing Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers should receive a proactive retention intervention before the April 2026 billing cycle begins. |
| Who acts and what do they do differently? | The retention desk targets flagged high-risk subscribers with policy-approved outreach (offers or auto-renew setup calls) instead of sending untargeted offers or taking no action. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = retained). |
| Target type | Binary category (`0` or `1`). |
| Cost of wrong predictions | False Negative (missed churner) = **INR 1,200** lost revenue; False Positive (needless offer to a stayer) = **INR 300** offer cost. |

- **Class balance:** `514` churned out of `2,400` subscribers (**21.42%**).

### 2. Modelling Table, Three-Way Split & Leakage Experiment

- **Features (`features.py`):** 12 numeric (`tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`) and 4 categorical (`city`, `plan_id`, `payment_mode`, `auto_renew`). `recency_days` is missing for **`76`** subscribers who have no successful recharges as of `2026-03-31`.
- **Stratified three-way split (`random_state=42`):**
  - **Train (`1,440` rows, `308` churners):** Used to fit imputers, scalers, encoders, models, and 5-fold cross-validated grid searches.
  - **Validation (`480` rows, `103` churners):** Used to compare candidate architectures, sweep depth, tune the probability alert threshold by business cost, and select the final model.
  - **Test (`480` rows, `103` churners):** Held untouched until the very end and evaluated exactly once using the validation-chosen threshold to estimate unbiased out-of-sample performance.
- **Leakage columns:** `closure_request_logged` (recorded while a subscriber is already leaving in the label window) and `next_cycle_recharge_inr` (known only after the April 2026 cycle completes).
- **Leakage proof (`RandomForestClassifier(n_estimators=100, random_state=42)` on validation):**

| Feature Set | Validation Accuracy | Validation Churn F1 |
|---|---:|---:|
| **With leakage** (`+ closure_request_logged, next_cycle_recharge_inr`) | 0.9833 | 0.9612 |
| **Without leakage** (point-in-time features only) | 0.8229 | 0.5087 |

The leaky model cannot be shipped because it relies on future outcomes (`closure_request_logged` and `next_cycle_recharge_inr`) that do not exist on `2026-03-31` when the retention desk must act. In production those columns would be blank or unavailable before churn happens, causing accuracy to collapse.

### 3. Preprocessing Without Leakage

- `ColumnTransformer` (fit on the `1,440` training rows only):
  - **Output columns:** `31`
  - **Learned median `age` (train imputer):** `38.0`
  - **Learned mean `tenure_months` (train scaler):** `22.65` vs full-data mean `22.46` — they differ because the training subset is a random 60% sample whose empirical mean fluctuates slightly around the full-population mean, and keeping test/validation rows out prevents test-set distribution leakage.
  - Verified in code (`assert not np.isnan(...).any()`) that `0` missing values remain after transformation across train, validation, and test splits.

### 4. Baselines, Simple Models & Depth Sweep (Validation Set)

| Model | Train Accuracy | Val Accuracy | Val Precision | Val Recall | Val Churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority-class baseline (always stays) | — | 0.785 | 0.000 | 0.000 | 0.000 |
| `LogisticRegression(max_iter=1000)` | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted `DecisionTreeClassifier` | 1.000 | — | — | — | 0.459 |
| Default `RandomForestClassifier(n_estimators=100)` | 1.000 | — | — | — | 0.509 |

#### Decision Tree `max_depth` Sweep

| `max_depth` | Train Accuracy | Val Churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| **6** | **0.883** | **0.545** |
| 7 | 0.908 | 0.502 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.461 |
| 10 | 0.957 | 0.440 |

The widening gap between training accuracy (`0.815` → `0.957`) and validation F1 (peaking at `0.545` at depth 6 then dropping to `0.440` at depth 10) demonstrates classic overfitting. A greedy decision tree keeps splitting on training-set noise once genuine signal is exhausted, creating overly specific leaves that fail to generalise to unseen subscribers.

### 5. Cross-Validated Tuning (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)

- **Random Forest grid:** `3 × 5 × 3 = 45` hyperparameter combinations × `5` folds = **`225` model fits** (`n_estimators` ∈ `{50, 100, 150}`, `max_depth` ∈ `{3, 4, 5, 6, 8}`, `max_features` ∈ `{3, 4, 5}`).
  - Best parameters: `max_depth=8, max_features=5, n_estimators=100`
  - Best CV F1: **`0.434` (std `0.060`)**
- **Logistic Regression grid:** `5` values of `C` ∈ `{0.01, 0.1, 1, 10, 100}` × `5` folds = **`25` model fits**.
  - Best parameters: `C=100`
  - Best CV F1: **`0.507` (std `0.035`)** (every `C >= 0.1` is within `0.01` of `0.507`: `C=0.1 -> 0.500`, `C=1 -> 0.503`, `C=10 -> 0.505`).
- **Consistency:** Logistic Regression is noticeably more consistent across folds (`std = 0.035` vs `0.060`), which matters operationally because lower variance across data folds gives higher confidence that performance will hold up on future monthly cohorts.

### 6. Cost-Optimal Thresholds & Final Test Evaluation

- **Validation cost-optimal thresholds** (`cost = 1,200 × FN + 300 × FP`):
  - **Random Forest:** `threshold = 0.30`, validation cost = **INR 51,900**
  - **Logistic Regression:** `threshold = 0.20`, validation cost = **INR 56,400**
- **Single test-set evaluation (`480` subscribers, `103` churners):**

| Policy / Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No action | — | 377 | 0 | 103 | 0 | — | 0.000 | 0.000 | 123,600 |
| Offer everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| **Random Forest (Selected)** | **0.30** | **311** | **66** | **29** | **74** | **0.529** | **0.718** | **0.609** | **54,600** |
| Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Model selection justification:** Using validation cost as our selection rule (without peeking at the test set), we selected the **tuned Random Forest** (`INR 51,900` validation cost vs `INR 56,400` for Logistic Regression). On the test set it achieves **recall `0.718`** (bar `>= 0.55`), **F1 `0.609`** (bar `>= 0.50`), and **cost `INR 54,600`** (`44.2%` of the no-action baseline, well under the `60%` / `INR 74,160` bar). While Logistic Regression is marginally simpler to explain through linear log-odds coefficients, the Random Forest delivers higher precision (`0.529` vs `0.457`) and avoids `36` unnecessary retention calls while still surfacing intuitive feature importances for the retention desk.

### 7. Feature Interpretation, Persistence & Leakage Discipline

- **Top 5 Random Forest features (`feature_importances_`):**
  1. `num__support_calls_90d` (`0.1984`): Frequent support calls are the single strongest warning sign of subscriber frustration and imminent cancellation.
  2. `num__recency_days` (`0.0896`): Longer gaps since the last successful recharge signal payment drop-off or disengagement.
  3. `num__tenure_months` (`0.0815`): Newer subscribers churn at substantially higher rates than established long-tenure households.
  4. `num__n_success_6m` (`0.0787`): Consistent successful monthly recharges reflect habitual retention.
  5. `num__hd_hours_per_week` (`0.0671`): Higher HD viewing engagement anchors subscribers to the service.
- **Logistic Regression coefficient signs:**
  - `num__support_calls_90d` (`+1.0747`, positive): More support calls raise predicted churn odds.
  - `num__tenure_months` (`-0.5112`, negative): Longer tenure lowers predicted churn odds.
  - `num__n_failed_6m` (`+0.2111`, positive): Failed recharge attempts increase churn risk.
- **Persistence & verification:** Saved selected pipeline to `outputs/churn_model.joblib`, reloaded via `joblib.load`, and verified exact (`atol=0, rtol=0`) match on all `480` test probabilities written to `outputs/test_scores.csv`.
- **Split discipline:** No imputer, scaler, encoder, hyperparameter search, or cost-threshold search ever saw test rows. Execution order: **Train (`1,440`)** fitted preprocessing and tuned CV grids → **Validation (`480`)** chose depth, alert threshold, and final model → **Test (`480`)** evaluated once at the end.

---

## Part C

### 1. K-Means Clustering (`tenure_months`, `hours_watched_per_week`, `monthly_recharge_inr`)

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- **Chosen `K = 4`:** Inertia drops steeply from `K=2` (`3,728.2`) to `K=3` (`2,813.0`) and `K=4` (`2,193.9`) before the elbow flattens (`K=5` drops by `412.8`, `K=6` by `278.6`), while silhouette stays steady around `0.34` and four segments match actionable retention personas.
- **Why neither metric alone picks K:** Adding centroids (`K=8` vs `K=2`) always shrinks within-cluster sum-of-squares inertia because points sit closer to more centroids, even if splits become arbitrary. Meanwhile, `K=2` scores the highest silhouette (`0.420`) simply by splitting heavy vs light users into two coarse halves that are too broad for targeted retention offers.

### 2. Segment Profiles & Hand Assignment (`outputs/segments.csv`)

> Note: Cluster IDs (`0`–`3`) are arbitrary unordered labels assigned by K-means; business names and actions come from the cluster profiles below (churn rate was used only to profile clusters, never to fit them).

| Cluster ID | Segment Name | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Monthly (INR) | Churn Rate | Recommended Action |
|---:|---|---:|---:|---:|---:|---:|---|
| 2 | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 10.63% | Prioritise white-glove support & loyalty perks to protect high ARPU. |
| 1 | **Steady Core** | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Cross-sell HD or regional add-on packs and encourage auto-renew. |
| 0 | **Budget Casual** | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Keep billing friction low; avoid expensive discounts unless risk is High. |
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Run early onboarding check-ins, payment auto-renew setup, and targeted saves. |

- **Hand assignment for new subscriber (`tenure=4`, `hours=15`, `monthly_recharge=520`):**
  - Standardised vector: `[-1.2063, -0.3226, -0.1429]`
  - Euclidean distances to centroids: Cluster 3 (`At-Risk`) = **`0.1529`**, Cluster 0 (`Budget Casual`) = `1.7083`, Cluster 1 (`Steady Core`) = `2.0937`, Cluster 2 (`Premium`) = `3.1170`.
  - Nearest centroid is **Cluster 3 (`At-Risk`)**, confirmed to match `kmeans.predict` (`3`).

### 3. Collinearity & Spend Model (`churned == 0`, `1,508` train / `378` test)

- **Viewing correlation matrix & pairs with `|r| > 0.9`:**
  - `hours_watched_per_week` – `hd_hours_per_week`: **`0.979`**
  - `hours_watched_per_week` – `sports_hours_per_week`: **`0.947`**
  - `hours_watched_per_week` – `channels_watched`: **`0.938`**
  - `hd_hours_per_week` – `sports_hours_per_week`: **`0.927`**
  - `hd_hours_per_week` – `channels_watched`: **`0.921`**
  - (`sports_hours_per_week` – `channels_watched`: `0.891`, below `0.9`)

| Pipeline | Best `alpha` | 5-Fold CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| `LinearRegression` | — | — | 0.99300 | 20.16 | 24.70 |
| `Ridge` | `0.01` | 0.99411 | 0.99300 | 20.16 | 24.70 |
| `Lasso(max_iter=10000)` | `0.1` | 0.99412 | 0.99303 | 20.11 | 24.65 |

- **Lasso zeroed features:** **`tenure_months`**, **`hours_watched_per_week`**, **`channels_watched`** (`0.0000`). Because `hours_watched_per_week` and `channels_watched` share `0.92`–`0.98` correlation with `hd_hours_per_week` and `sports_hours_per_week` (which directly drive the spend formula), L1 regularisation shrinks redundant collinear predictors to exact zero while keeping the informative subset.
- **Coefficient stability across five 80% training subsamples (`hours_watched_per_week`):**
  - `LinearRegression` population std (`ddof=0`): **`1.9451`** (sample std `ddof=1`: `2.1747`)
  - `Ridge(alpha=30)` population std (`ddof=0`): **`0.8955`** (sample std `ddof=1`: `1.0012`)
  - When features are strongly collinear, unregularised OLS coefficients swing widely across slight data perturbations and cannot be interpreted individually as causal drivers; L2 shrinkage stabilises coefficient estimates.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)

- **Top 15 sum of `revenue_at_risk_inr`:** **INR 8,689.90**
- **Actual churners among top 15:** **`12` of `15`** (80.0%, vs `21.42%` base rate).
- **Important caveat:** This priority list is built from held-out test-set subscribers whose true churn outcomes are already known, so it illustrates the ranking method and is not a forward-looking evaluation.

---

## Part D

### 1. Reliable LLM Client (`llm_client.py`)

- **(a) Auth & URL errors (no retries):** Missing `Authorization` header returns HTTP **`401`** (`LLMError`); an invalid endpoint URL returns HTTP **`404`** (`LLMError`).
- **(b) Truncation check (`max_tokens=3`):** Returns partial reply `'I am'` with `finish_reason="length"` and triggers a truncation warning.
- **(c) Stateless API demonstration:** Sending `"What is my name?"` alone yields `"I do not know your name."`; sending `"My name is Asha."` plus an assistant turn before `"What is my name?"` yields `"Your name is Asha."`.
- **(d) Rate-limit recovery:** After `mock_llm.reset()`, `30` sequential `call_llm` requests trigger **`3`** HTTP `429` responses (every 9th call), all recovered via `0.05 * 2**n` backoff using **`33`** total `post` calls.

### 2. Ticket Classification (`outputs/ticket_classification.csv`, `146` readable tickets)

| Prompt Strategy | Valid Labels | Correct | Accuracy | Rate Limits Recovered |
|---|---:|---:|---:|---:|
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong Zero-Shot (`only the label`, 4 allowed labels) | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-Shot (Strong + 13 `Ticket:`/`Label:` examples) | 146 / 146 | 142 / 146 | 97.26% | 18 |

- **Four tickets misclassified by few-shot:**
  - `T0041` (`true=plan_change`, `pred=billing`): *"Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan."*
  - `T0094` (`true=cancellation`, `pred=signal`): *"I want to cancel my subscription because the picture keeps freezing."*
  - `T0110` (`true=signal`, `pred=cancellation`): *"Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night."*
  - `T0136` (`true=signal`, `pred=cancellation`): *"Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help."*
- **Common pattern & fix:** Every error occurs on a **mixed-intent ticket** that mentions keywords from two categories (or negates one intent like *"I do not want to cancel"*). Adding explicit contrastive few-shot examples covering negated or multi-intent tickets—and instructing the model to classify by primary requested action rather than isolated keywords—would resolve these edge cases.
- **Chain-of-thought note:** Chain-of-thought prompting is worth its extra token cost on multi-step reasoning, arithmetic, or complex policy disambiguation where intermediate reasoning reduces errors; here, single-label triage maps short complaints directly to four categories, so outputting bare labels is faster, cheaper, and achieves `97.26%` accuracy.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`, `150` tickets)

- **Hand-made Pydantic `TicketRecord` tests:**
  1. `urgency="3"` → coerced automatically to integer `3` (`int`).
  2. `urgency=9` → `ValidationError` on field `('urgency',)` (`type=less_than_equal`).
  3. `category="refund"` → `ValidationError` on field `('category',)` (`type=literal_error`).
- **Batch extraction results (`150` tickets):**
  - **Valid on 1st attempt:** `118`
  - **Valid after 1 retry:** `28`
  - **Failed (`manual_review` after 2 retries):** `4` (the four unreadable `"..."` tickets)
  - **First-attempt failures (`32` total):** `16` non-JSON replies (`12` wrapped in chatty prose + `4` unreadable tickets) and `16` valid JSON replies failing schema validation (`6` with `urgency=7`, `10` with invalid `category="Billing Issue"`).
  - **Rate limits recovered:** `23`
  - **Field summary across `146` valid records:** `31` have `wants_refund=True`; `75` have `subscriber_id=null`.
- **Production handling of `manual_review`:** Tickets that still fail schema validation after retries are routed to a human triage queue with the raw text and last validation error attached so an agent can verify intent or request clarification from the subscriber without blocking automated pipelines.

### 4. Policy RAG Assistant (`policy_rag.py`, `outputs/rag_eval.csv`)

- **Embedding model used:** ChromaDB's built-in `ONNXMiniLM_L6_V2` (`all-MiniLM-L6-v2` via ONNX Runtime, cosine space, similarity `1 - distance`).
- **Chunk counts (`size=400, overlap=60`):** **`13` chunks** total — `cancellation_policy.txt` (`2`), `plan_change_policy.txt` (`3`), `recharge_and_refund_policy.txt` (`3`), `retention_offers_policy.txt` (`3`), `technical_support_policy.txt` (`2`).
- **Retrieval evaluation (`policy_eval.csv`):**
  - **Answerable (`12`):** Top-3 file hits **`12 / 12`**, Top-1 file hits **`12 / 12`**; Keyword baseline (`mock_llm.STOP` excluded) **`9 / 12`**.
  - **Answerable top-1 cosine similarity:** **`0.334` to `0.637`** (mean **`0.514`**).
  - **Unanswerable (`4`) top-1 cosine similarity:** `0.069` (*cricket world cup*), `-0.047` (*paneer butter masala*), `0.295` (*student discount*), `0.304` (*international roaming on mobile app*).
  - **Why semantic search beats keywords & closest unanswerable:** Meaning-based embeddings bridge paraphrases across questions and policies (e.g., matching *"top-up money"* to *"recharge amount"* or *"cheaper pack"* to *"downgrade"*), whereas exact keyword overlap misses synonyms (`9/12`). The international roaming question (`0.304`) comes closest to being mistaken for answerable because domain terms like *"mobile app"* and *"available"* overlap semantically with Tata Play's plan-change and app-related policy wording.
- **Threshold calibration & grounded vs ungrounded QA:**
  - Chosen rejection threshold: **`0.319`** (midpoint between `0.304` and `0.334`). **Honest margin note:** the separation window between the highest unanswerable (`0.304`) and lowest answerable (`0.334`) score is only **`0.030`** wide, so minor wording or embedding-build shifts could move borderline queries across the cutoff.
  - **Grounded (`threshold=0.319`):** **`12 / 12`** answerable questions contain the expected fact; **`4 / 4`** unanswerable questions return the exact fallback `"I don't have enough information to answer that."` without calling the LLM.
  - **Ungrounded (no threshold):** Every single one of the `16` questions receives the identical hallucinated claim (`"As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."`).
- **Chunk size comparison (`size=200, overlap=30`):**
  - Produces **`25` chunks** (`cancellation` `4`, `plan_change` `5`, `recharge_and_refund` `6`, `retention_offers` `5`, `technical_support` `5`).
  - Expected fact appears in top-3 chunks for **`11 / 12`** questions (`400/60`: `12/12`), and grounded answers contain the expected fact for **`8 / 12`** questions (`400/60`: `12/12`).
  - **Why smaller chunks lose information:** Splitting into `200`-character windows cuts multi-clause policy rules mid-sentence and separates conditions from their timeframes or fees, causing retrieval to miss scattered facts and leaving fragments too incomplete for accurate answer extraction.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

- **Validation & consistency:** **`15 / 15`** briefs generated, parsed with `RetentionBrief`, and passed all consistency checks (re-scored `churn_model.joblib` probability matches `retention_priority.csv` within `1e-4`, `subscriber_id` and `risk_band` match inputs, and `policy_source` is `retention_offers_policy.txt` for all `15` briefs; `1` rate-limit retry recovered).
- **Counts by `risk_band`:** **High: `13`**, **Medium: `2`**, **Low: `0`**.
- **Counts by distinct `recommended_action`:**
  - `"Offer a free add-on pack for 2 months."` — **`5`**
  - `"Offer an auto-renew setup call and a 7 day grace extension."` — **`4`**
  - `"Offer a loyalty discount of 15 percent on the next three recharges."` — **`4`**
  - `"No retention offer applies; keep monitoring the account."` — **`2`**
- **Policy Rule Verification Table (`retention_offers_policy.txt`):**

| Condition | Policy-Specified Action | Observed Count |
|---|---|---:|
| `risk_band == "High"` and `failed_recharges_6m >= 3` | Auto-renew setup call + 7-day grace extension | 4 |
| `risk_band == "High"`, `< 3` fails, `tenure_months >= 12` | Loyalty discount of 15% on next 3 recharges | 4 |
| `risk_band == "High"`, `< 3` fails, `tenure_months < 12` | Free add-on pack for 2 months | 5 |
| `risk_band` in `{"Medium", "Low"}` | No retention offer applies; keep monitoring | 2 |

---

## Limitations and Next Steps

1. **Synthetic data assumptions:** All subscriber demographics, viewing habits, recharge histories, and churn log-odds come from a clean synthetic generator; real subscriber data will exhibit seasonal shocks, missing telemetry, and noisier causal relationships requiring recalibration.
2. **Single observation snapshot:** Features and churn labels cover only one window ending `2026-03-31` and one outcome month (April 2026); moving to production requires rolling out-of-time backtesting across multiple consecutive months to monitor concept and covariate drift.
3. **Deterministic mock LLM:** Part D runs against `mock_llm.py`, which follows fixed keyword, stem, and rule heuristics; switching `LLM_MODE=live` with a real hosted model will require re-benchmarking prompt adherence, latency, token budgets, and cost.
4. **Test-set-based priority list:** `outputs/retention_priority.csv` ranks held-out test subscribers whose actual churn is already known to demonstrate the revenue-at-risk method; operational deployment must score active live subscribers prospectively and track actual retention uplift via A/B holdouts.
5. **Thin RAG rejection margin:** The `0.030` similarity gap between the closest unanswerable query (`0.304`) and lowest answerable query (`0.334`) leaves little headroom; expanding policy coverage, adding a cross-encoder reranker, or tuning query reformulation would improve out-of-domain rejection safety.
