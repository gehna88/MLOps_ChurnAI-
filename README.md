# ChurnAI

[![CI](https://github.com/gehna88/MLOps_ChurnAI-/actions/workflows/ci.yml/badge.svg)](https://github.com/gehna88/MLOps_ChurnAI-/actions/workflows/ci.yml)

**An end-to-end MLOps pipeline for bank customer churn prediction.**

ChurnAI takes a churn classifier from raw CSV to a tested, explainable, monitored
prediction API. It predicts whether a bank customer will close their account, explains
*why* with SHAP, and watches live traffic for data drift. The focus is on the full loop
(reproducibility, testing, tracking, serving and monitoring) rather than squeezing out
the last point of accuracy.

**Project focus: A/B testing and data drift.** See [Project Focus](#project-focus) for what
it is, why it fits, what we built and how we demonstrate it.

> MLOps course project · BS Computer Science, Fall 2026 · Gehna Bhatia (29054), M. Zayed Nauman (29047)

---

> **Live service:** https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net
> ([/docs](https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net/docs) ·
> [/health](https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net/health) ·
> [/stats](https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net/stats)).
> It may be shut down after grading to save cloud credit; see [Deployment](#deployment).

## Contents

- [Milestone 2: what we built](#milestone-2-what-we-built)
- [Milestone 2 submission map](#milestone-2-submission-map)
- [Project Focus](#project-focus)
- [Milestone 1 submission map](#milestone-1-submission-map)
- [Results](#results)
- [Best MLflow run](#best-mlflow-run)
- [SHAP in MLflow](#shap-in-mlflow)
- [Hyperparameter tuning and A/B testing](#hyperparameter-tuning-and-ab-testing)
- [Data drift study](#data-drift-study)
- [Drift → retrain → A/B loop](#drift--retrain--ab-loop)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Run with Docker](#run-with-docker)
- [Deployment](#deployment)
- [Commands](#commands)
- [API](#api)
- [Project structure](#project-structure)
- [Key design decisions](#key-design-decisions)
- [Configuration](#configuration)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Contributors](CONTRIBUTION.md)

---

## Milestone 2: what we built

Milestone 1 delivered the model, the API and A/B testing on a laptop. Milestone 2 makes the same
project **run anywhere, check itself on every push, and serve from a public URL**, and starts the
Project Focus.

| Area | What we built | Where |
|---|---|---|
| **Containerisation** | Two-stage `python:3.11-slim` image (about 390 MB) that ships the trained model bundle, both A/B variant bundles (the live A/B test starts on) and the drift study results. Non-root user, port from `$PORT` (default 8000), `HEALTHCHECK` that passes only when a model is loaded, and the image tag reported by `/health` as `build`. Allow-list `.dockerignore`. | [Run with Docker](#run-with-docker), [`Dockerfile`](Dockerfile) |
| **Continuous integration** | Lint and test jobs on every pull request and push to `main`; the build job runs only if both pass. It trains the champion and runs the drift study from a clean clone, builds the image, runs it, smoke-tests `/health`, `/predict`, `/metrics` and the drift endpoints, and waits for the healthcheck. | [Continuous integration](#continuous-integration), [`ci.yml`](.github/workflows/ci.yml) |
| **Continuous delivery** | On a push to `main`: the image is pushed to GHCR as `sha-xxxxxxx` and `latest`, deployed to Azure, and CI waits until the live `/health` reports that exact build. | [Deployment](#deployment) |
| **Deployment** | Azure App Service (Web App for Containers), Basic B1, Central India, health check on `/health`. | [Deployment](#deployment) |
| **Monitoring** | `/stats`: request and error counts per route, average and p50/p95/p99 latency, live PSI drift, and per-variant numbers during an A/B test. One JSON log line per request, visible in Azure's Log stream. **Drift alerts:** a warning above PSI 0.1 and a drift alert above 0.2, logged as `event=drift_alert` and listed at `/drift/alerts`. | [Monitoring](#monitoring) |
| **Runbook and rollback** | `RUNBOOK.md` (health checks, redeploy, rollback, running an older image locally) and a **Rollback** workflow that redeploys any earlier tag. Drill on 2026-11-24: `sha-f93473e` → `sha-a27f762` → `sha-f93473e`, each run 1 m 28 s to 2 m 12 s, with the model rolling back together with the code. | [`RUNBOOK.md`](RUNBOOK.md) |
| **Project Focus: data drift** | The sequential drift study (slices, PSI and KS per step, retrained vs never-retrained model, graphs at every step), logged to the MLflow experiment `data-drift` and served by `/drift/...` endpoints. | [Data drift study](#data-drift-study) |
| **Project Focus: A/B testing** | Built in Milestone 1 (offline statistical comparison, simulated online test, live traffic split with `/feedback`); now live on Azure with both bundles in the image, `GET /ab/results` and `make ab-promote`. | [Hyperparameter tuning and A/B testing](#hyperparameter-tuning-and-ab-testing) |
| **Tests** | 201 tests: 45 new for the drift study and its API, 15 for drift alerts, 8 for API latency, 10 for live A/B results, promotion and the loop. | [Testing](#testing) |

---

## Milestone 2 submission map

Where to find each Milestone 2 requirement (tag `v2.0-milestone2`):

| Requirement | Where |
|---|---|
| Dockerfile: installs dependencies, copies model and code, exposed port, healthcheck on `/health` | [`Dockerfile`](Dockerfile) (multi-stage, port 8000, `HEALTHCHECK` runs [`scripts/healthcheck.py`](scripts/healthcheck.py)); how to run it in [Run with Docker](#run-with-docker) |
| CI: lint job, test job, build job building the image on every push to `main` | [`.github/workflows/ci.yml`](.github/workflows/ci.yml): jobs **Lint (ruff)**, **Test (pytest)**, **Build**; see [Continuous integration](#continuous-integration) |
| Deployed and reachable on a managed platform | **Azure Web App**, live at the URL above; see [Deployment](#deployment) |
| Monitoring: request count and average latency | `GET /stats` (also `/metrics`) and one JSON log line per request; see [Monitoring](#monitoring) |
| How to redeploy and roll back to a previous image tag | [`RUNBOOK.md`](RUNBOOK.md) and the [`Rollback`](.github/workflows/rollback.yml) workflow |
| Deployment steps, live endpoint, cURL examples | [Deployment](#deployment) |
| Names, ERP IDs, member-to-task table, reflections | [`CONTRIBUTION.md`](CONTRIBUTION.md#milestone-2-containerisation-cicd-and-deployment) |
| Project Focus: what, why, what we build or compare, how we demonstrate it | [Project Focus](#project-focus) |

---

## Project Focus

**Our focus is A/B testing and data drift**: deciding *fairly* whether a new model should replace
the champion, and noticing *when* the customers the model sees stop looking like the ones it was
trained on. The two meet in one loop: drift says when to retrain, and an A/B test decides
whether the retrained model is actually better.

| | A/B testing | Data drift |
|---|---|---|
| **What it is** | Comparing two model versions on the same task and deciding, with a statistical test fixed in advance, whether the challenger beats the champion or the difference is noise. | Detecting changes in incoming customers (data drift) and in the model's predictions (prediction drift), and measuring what they cost, so we know when to retrain. |
| **Why it suits ChurnAI** | Our top candidates are within 0.001 ROC-AUC of each other, so a single score cannot pick a winner. A churn model drives retention offers, so a wrong swap has a real cost: missed churners or wasted offers. | A bank's customers keep changing: they age, incomes rise, new markets open. A churn model trained once quietly goes stale, and the API never sees outcomes, so it has to watch its inputs. |
| **What we build or compare** | **Offline:** the champion against every candidate on 5×5 repeated CV with a corrected t-test and Holm adjustment, plus test-split confidence intervals and McNemar. **Online:** the API serves champion (A) and challenger (B), routes each customer by a hash of their ID, records which variant answered every request, takes real outcomes on `POST /feedback`, and reports per-variant stats. A power check and a pre-registered decision rule decide promotion. | **Live:** every model bundle carries a reference profile, and the API computes PSI per feature and on predictions over the last 500 requests (`drift` in `/stats`). **Offline:** the sequential study our instructor set: slice the data, train on slice 1, treat each next slice as new data, measure PSI and KS against slice 1 and the training data, score a retrained and a never-retrained model, retrain, repeat. A natural-order control is compared with a simulated gradual drift. |
| **How we demonstrate it** | `make compare` and `make ab-online` (MLflow experiment `churnai-ab`); results in [Hyperparameter tuning and A/B testing](#hyperparameter-tuning-and-ab-testing). Locally, `make ab-fetch` then `CHURNAI_AB_ENABLED=true make serve`: `/predict` with an `X-Customer-ID` header returns `model_variant`, and `/stats` splits by variant. | `make drift-study` (MLflow experiment `data-drift`); report and graphs in [Data drift study](#data-drift-study). On the live service: the `/drift/study` endpoints and the `drift` block of `/stats`. |

**Where it stands (Milestone 2):**

- **A/B testing:** offline and simulated online tests done. `lgbm_tuned` and `xgb_tuned` are
  statistically tied; the online replay is inconclusive because it is underpowered (it would need
  about 14,200 customers to detect a 5-point recall change).
- **Data drift:** live monitor and sequential study done. The natural-order control stays below
  PSI 0.02 (no false alarms); simulated drift is detected at step 3; retraining keeps ROC-AUC up
  while a never-retrained model falls 0.042 behind.

**Completed for the final presentation:**

1. ✅ **Drift alerts:** a WARNING log line above PSI 0.1 and an ERROR drift alert above 0.2
   (`event=drift_alert`), listed at `GET /drift/alerts`, with an Azure Monitor rule that emails
   the team. See [Drift alerts](#drift-alerts).
2. ✅ **A/B on the live service:** the image ships both variant bundles and starts with the A/B
   split on; `GET /ab/results` gives the live verdict and `make ab-promote` promotes the
   challenger only when it wins. See [On the live service](#4-on-the-live-service).
3. ✅ **The loop:** a drift alert triggers a retrained challenger, an A/B test on the following
   traffic decides, and the MLflow aliases swap only on a win (`make drift-loop`, and a weekly
   **Drift loop** workflow). See [Drift → retrain → A/B loop](#drift--retrain--ab-loop).

---

## Milestone 1 submission map

Where to find each Milestone 1 requirement (tag `v1.0-milestone1`):

| Requirement | Where |
|---|---|
| Pitch, architecture diagram, quick start, dataset and task | This README: [top](#churnai), [Architecture](#architecture), [Quickstart](#quickstart), [Dataset](#dataset-and-task) |
| Data preparation, separate from training, with validation | [`src/churnai/pipelines/prepare_data.py`](src/churnai/pipelines/prepare_data.py), [`src/churnai/data/validation.py`](src/churnai/data/validation.py) |
| Training script: held-out evaluation, versioned model artefact | [`src/churnai/pipelines/train.py`](src/churnai/pipelines/train.py) writes `models/<model>-v<version>-<run>.joblib` and `models/model.joblib` |
| MLflow: 3+ runs, params and metrics, best run justified | One run per candidate (7 per training); see [Best MLflow run](#best-mlflow-run) and [A/B testing](#hyperparameter-tuning-and-ab-testing) |
| FastAPI service with `/predict`, Pydantic validation, `/docs` | [`src/churnai/api/app.py`](src/churnai/api/app.py) (app factory), [`routes.py`](src/churnai/api/routes.py), [`schemas.py`](src/churnai/api/schemas.py) |
| pytest: data prep, model loading, prediction endpoint | [`tests/test_prepare_data.py`](tests/test_prepare_data.py), [`tests/test_training.py`](tests/test_training.py), [`tests/test_api.py`](tests/test_api.py); how to run in [Testing](#testing) |
| Names, ERP IDs and member-to-task table | [`CONTRIBUTION.md`](CONTRIBUTION.md) |
| AI tools used, for what, and our review | [`AI_USAGE.md`](AI_USAGE.md) |
| CI pipeline | [`.github/workflows/ci.yml`](.github/workflows/ci.yml): runs on Python 3.11 on every pull request and push to `main` (see [Continuous integration](#continuous-integration)) |

> The FastAPI app lives in the `churnai` package (`src/churnai/api/app.py`) rather than a
> loose `src/app.py`, so it is importable, installable and testable like the rest of the code.

---

## Dataset and task

- **Data:** [Bank Customer Churn](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn)
  by Radheshyam Kollipara (Kaggle). It covers 10,000 customers of a European bank in France,
  Germany and Spain, with 18 columns: demographics, balance, products, activity, card
  type, satisfaction and loyalty points. It is stored at `data/raw/Customer-Churn-Records.csv`.
- **Task:** binary classification. Predict `Exited` (1 means the customer closed their
  account). About 20% of customers churned.
- **Excluded columns:**
  - `RowNumber`, `CustomerId` and `Surname` are identifiers, dropped so the model cannot
    memorise customers.
  - `Complain` is target leakage (see [Results](#results)).
- **Primary metric:** ROC-AUC, because the classes are imbalanced and retention teams rank
  customers by risk. Recall, precision and F1 on the churn class are logged alongside it.

---

## Results

Seven candidates are compared with 5-fold stratified cross-validation on the training split:
four hand-picked settings plus three tuned with Optuna. The champion is chosen by
**CV ROC-AUC only**, and the held-out test set (20%) gives the final estimate. It is never used
to select the model or tune the threshold.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test recall | Test precision |
|---|---|---|---|---|---|
| **LightGBM tuned, champion** | **0.8642** | **0.8779** | 0.7279 | 0.647 | 0.630 |
| XGBoost tuned, challenger | 0.8636 | 0.8768 | 0.7260 | 0.677 | 0.601 |
| XGBoost (shallow) | 0.8610 | 0.8749 | 0.7253 | 0.679 | 0.589 |
| XGBoost (deep) | 0.8597 | 0.8713 | 0.7217 | 0.642 | 0.615 |
| LightGBM (default) | 0.8580 | 0.8680 | 0.7131 | 0.694 | 0.564 |
| Logistic Regression tuned | 0.7675 | 0.7786 | 0.4635 | 0.615 | 0.436 |
| Logistic Regression (baseline) | 0.7663 | 0.7771 | 0.4736 | 0.593 | 0.459 |

- **Trees beat the linear baseline** by about **0.10 AUC**, because churn depends on non-linear
  effects such as age and number of products.
- **The champion's threshold is 0.65,** tuned on out-of-fold predictions to maximise F1. At that
  threshold it catches 65% of churners, and 63% of the customers it flags really leave.
- **The estimates look reliable.** CV and test scores agree, and the champion's train-test
  accuracy gap is small: 86.9% vs 85.1%. Any test AUC above 0.95 would abort training as
  suspected leakage.
- **The top three are statistically tied.** See the
  [A/B testing results](#hyperparameter-tuning-and-ab-testing).

These numbers come from one run on macOS with Python 3.12. Results vary slightly by machine: the
Milestone 1 `xgb_shallow` run, on Windows, scored CV 0.8618 and test 0.8720.

**Data findings** (from `make profile`, see `reports/data_profile.md`):

- `Complain` predicts churn almost perfectly on its own (single-feature AUC **0.998**). It
  is a consequence of churn, not a cause, so it is excluded. A test guarantees it can never
  reach training.
- About 36% of customers hold a zero balance. That is a real behavioural segment, so it is
  kept and flagged as an engineered feature.
- Classes are imbalanced (about 20% churn). This is handled with a stratified split and
  class weights (`scale_pos_weight` / `class_weight`).

---

## Best MLflow run

Every `make train` logs **one MLflow run per candidate** (7 runs) to the `churnai` experiment.
Each run records:
- the model family and hyperparameters
- CV and test metrics: ROC-AUC, PR-AUC, F1, recall, precision, accuracy and Brier score
- the tuned threshold, the confusion matrix, the fitted model and SHAP plots

The champion is registered as `churnai-classifier` with the alias `champion`, and the runner-up
with the alias `challenger`.

**Best run: `lgbm_tuned`**

| | |
|---|---|
| MLflow run ID | `df37651df4af4ce59381be0ca5e992a1` |
| Registry version | `churnai-classifier` **v3** (`@champion`) |
| Served as | `lgbm_tuned-v3-df37651d` (returned in every `/predict` response) |
| Hyperparameters | `n_estimators=647, num_leaves=12, learning_rate=0.010355, subsample=0.872595, subsample_freq=1, colsample_bytree=0.87054, min_child_samples=38, class_weight=balanced` |
| CV ROC-AUC (selection metric) | **0.8642** |
| Test ROC-AUC (held-out) | **0.8779** |
| Decision threshold | 0.65 (tuned on out-of-fold predictions for F1) |

**Why this run wins:**

1. **It has the highest cross-validated ROC-AUC.** ROC-AUC is the primary metric because
   classes are imbalanced and retention teams rank customers by risk. Selection uses CV on
   the training split only.
2. **It ranks customers best on the held-out test,** with the highest test ROC-AUC (0.8779) and
   PR-AUC (0.7279) of the seven candidates.
3. **It overfits little.** Its train-test accuracy gap is 1.8 points, compared with 10.4 points
   for default LightGBM.
4. **It clearly beats the interpretable baseline.** Logistic Regression scores 0.7663, so the
   gain over a linear model is about 0.10 AUC.

The lead is small. The [A/B tests](#hyperparameter-tuning-and-ab-testing) find a statistical tie
with `xgb_tuned` and `xgb_shallow`, so `lgbm_tuned` is the best of a tied group, not a clear
winner.

**Reproduce and inspect:**

```bash
make data && make tune && make train   # logs the runs and registers new versions
make mlflow-ui                         # http://127.0.0.1:5000
```

Runs across the tuning, training and A/B experiments:

![MLflow runs across the churnai-tuning, churnai and churnai-ab experiments](docs/images/mlflow-runs.png)

Hyperparameters and metrics compared across candidates:

![MLflow comparison of candidate hyperparameters and metrics](docs/images/mlflow-compare.png)

Registry with the `champion` and `challenger` aliases:

![MLflow registry with churnai-classifier v3 as champion and v4 as challenger](docs/images/mlflow-registry.png)

> **Note on the MLflow requirement for LLM projects:** ChurnAI is a classical tabular ML
> project, so experiments compare *training runs* (model families and hyperparameters)
> rather than prompts, LLMs or temperature settings.

---

## SHAP in MLflow

Every candidate run in the `churnai` experiment has a `shap/` folder in its **Artifacts** tab:

| File | Shows |
|---|---|
| `shap_bar.png` | Average impact of each feature on the model's output |
| `shap_beeswarm.png` | How each feature's values push churn risk up or down, one dot per customer |
| `shap_importance.csv` | The mean absolute SHAP value of each feature |

`make train` logs these automatically. `make shap-backfill` adds them to older runs, and only
adds files: params, metrics, models and aliases stay the same. Runs that already have a report
are skipped. Tuning trials store no model, so they have no report.

Values are in log-odds and use up to 2,000 rows of the training split, so the test split stays
untouched. Text features such as `Geography` are grey in the beeswarm because they have no
low-to-high scale. For one customer's explanation, use `POST /explain`.

**What the champion (`lgbm_tuned`) relies on:** `NumOfProducts` (0.718) and `Age` (0.714) lead,
followed by `IsActiveMember` (0.351) and `Gender` (0.250). Customers with 3 or 4 products get by
far the largest push towards churn. Logistic regression gives `NumOfProducts` almost no weight
(0.039), because the effect is not linear; this helps explain why the tree models beat it.
SHAP shows what drives the model's predictions, not what causes customers to leave.

---

## Hyperparameter tuning and A/B testing

Three steps, all tracked in MLflow on the current dataset:

```bash
make tune        # MLflow experiment churnai-tuning
make train       # MLflow experiment churnai
make compare     # MLflow experiment churnai-ab (offline A/B)
make ab-online   # MLflow experiment churnai-ab (simulated online A/B)
```

**Result: `lgbm_tuned` is the champion, but it is statistically tied with `xgb_tuned` and
`xgb_shallow`.** It is significantly better than `xgb_deep`, `lgbm_default` and both logistic
regressions, so tuning did improve LightGBM. The numbers below come from one run on macOS with
Python 3.12; AUCs differ slightly from the Milestone 1 table above, which came from another
machine.

### 1. Tuning

`make tune` runs one Optuna study per family (30 trials each) on the same 5-fold CV ROC-AUC
that `make train` selects on, using the training split only. The first 10 trials of each study
are random; the TPE sampler uses the results from then on. Each trial is a nested MLflow run
under its family's parent run. Select the trials in the MLflow UI and choose *Compare* for the
parallel-coordinates chart. Search spaces are in `configs/tuning.yaml`.

| Candidate | CV ROC-AUC | Test ROC-AUC | Test F1 | Threshold |
|---|---|---|---|---|
| **`lgbm_tuned` (champion, `@champion`)** | **0.8642** | 0.8779 | 0.639 | 0.65 |
| `xgb_tuned` (runner-up, `@challenger`) | 0.8636 | 0.8768 | 0.637 | 0.61 |
| `xgb_shallow` (Milestone 1 champion) | 0.8610 | 0.8749 | 0.631 | 0.60 |
| `xgb_deep` | 0.8597 | 0.8713 | 0.628 | 0.60 |
| `lgbm_default` | 0.8580 | 0.8680 | 0.622 | 0.51 |
| `logreg_tuned` | 0.7675 | 0.7786 | 0.510 | 0.56 |
| `logreg_baseline` | 0.7663 | 0.7771 | 0.518 | 0.59 |

### 2. Offline A/B: real difference or noise?

`make compare` tests the champion (A) against every other candidate (B). The verdict comes from
5×5 repeated stratified CV with identical folds, using the corrected resampled t-test
(Nadeau–Bengio) with a Holm adjustment for the six comparisons. The test-split columns confirm
the verdict and never select a model. Differences are B − A.

| B | CV AUC (A / B) | t-test p (Holm) | Test AUC diff [95% CI] | McNemar p | Verdict |
|---|---|---|---|---|---|
| `xgb_tuned` | 0.8634 / 0.8636 | 0.86 | −0.0011 [−0.0038, +0.0016] | 0.033 | No significant difference |
| `xgb_shallow` | 0.8634 / 0.8620 | 0.68 | −0.0030 [−0.0074, +0.0015] | 0.004 | No significant difference |
| `xgb_deep` | 0.8634 / 0.8594 | 0.044 | −0.0067 [−0.0119, −0.0019] | 0.20 | A better |
| `lgbm_default` | 0.8634 / 0.8579 | 0.016 | −0.0099 [−0.0161, −0.0044] | <0.001 | A better |
| `logreg_tuned` | 0.8634 / 0.7672 | <0.001 | −0.0994 [−0.1202, −0.0790] | <0.001 | A better |
| `logreg_baseline` | 0.8634 / 0.7658 | <0.001 | −0.1008 [−0.1219, −0.0806] | <0.001 | A better |

How to read this:

- **The lead over `xgb_tuned` disappears on fresh folds:** 0.8642 vs 0.8636 becomes 0.8634 vs
  0.8636. The first gap partly reflects picking the best of 30 trials on those exact folds.
- **The wins may be slightly flattered,** because the champion was itself selected as the highest
  scorer. The `xgb_deep` result (adjusted p = 0.044) is close to the 0.05 line.
- **McNemar compares decisions, not ranking.** The models use different thresholds, so a small
  p-value can simply mean that they trade recall for precision differently.

### 3. Online A/B: splitting traffic

With `ab_test.enabled` (or `CHURNAI_AB_ENABLED=true`), the API serves the bundles behind the
`champion` (A) and `challenger` (B) aliases:

- **Fetching the bundles:** `make ab-fetch` downloads them, so MLflow stays out of the serving
  runtime.
- **Routing:** send `X-Customer-ID`; `sha256(id) % 100 < split_pct` picks B, so a customer always
  gets the same model. Requests without an ID, and `/predict/batch`, stay on A and outside the
  experiment.
- **Response and stats:** `/predict` returns `model_variant`, and `/metrics` reports latency and
  drift per variant.
- **Outcomes:** `POST /feedback` records what really happened. Exposures and outcomes go to
  `logs/ab_*.jsonl`.

`make ab-online` simulates this by replaying the 2,000 test customers through the real routes.
The decision rule is fixed in `configs/config.yaml` before replay: promote B only if the test has
enough power, recall is significantly higher (two-proportion z-test) and cost is no worse.

| | A: `lgbm_tuned` | B: `xgb_tuned` |
|---|---|---|
| Customers / churners | 972 / 208 | 1,028 / 200 |
| Recall | 0.644 | 0.680 |
| Precision | 0.650 | 0.584 |
| Cost per customer (FN 500, FP 50) | 41.77 | 35.85 |

**Verdict: inconclusive (underpowered).**

- **Power:** detecting a 5-point recall change needs 1,451 churners per arm, about 7,122
  customers per arm, or about 14,200 in total. That is more than the whole dataset. The 200
  churners in the smaller arm can only detect about 13 points.
- **Observed differences:** recall differs by +3.6 points (p = 0.45) and cost by −5.92
  (95% CI −17.64 to +5.01). Neither is significant, and the arms hold different customers.
- **Limits of this simulation:** it is a replay of the test split rather than real traffic, the
  costs are illustrative placeholders, and it reuses the test set, so that set is no longer
  completely untouched.

### 4. On the live service

The Docker image ships both bundles (`models/ab/A.joblib` and `B.joblib`, fetched by
`make ab-fetch` in CI) and starts with `CHURNAI_AB_ENABLED=true`, so the deployed API runs the
test: requests with `X-Customer-ID` are split 50/50, requests without it stay on the champion.

```bash
URL=https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net
curl -s -X POST $URL/predict -H "Content-Type: application/json" -H "X-Customer-ID: 15634602" \
  -d '{"credit_score": 619, "geography": "France", "gender": "Female", "age": 42,
       "tenure": 2, "balance": 0, "num_of_products": 1, "has_cr_card": 1,
       "is_active_member": 1, "estimated_salary": 101348.88,
       "satisfaction_score": 2, "card_type": "DIAMOND", "point_earned": 464}'   # model_variant: A or B
curl -s -X POST $URL/feedback -H "Content-Type: application/json" \
  -d '{"customer_id": "15634602", "exited": 1}'                                  # the real outcome
curl -s $URL/ab/results | python -m json.tool                                     # the verdict so far
```

`GET /ab/results` joins exposures with outcomes and applies the same pre-registered rule:
`insufficient_data` until both arms have churners and stayers, then `inconclusive_underpowered`,
`keep_A` or `promote_B`, with both arms' recall, precision, ROC-AUC and cost per customer, the
z-test and the bootstrap cost interval.

### 5. Promotion: only a winner replaces the champion

```bash
make ab-promote                                   # decide from the local A/B logs
make ab-promote AB_ARGS="--url $URL --dry-run"    # read the live verdict, change nothing
make ab-promote AB_ARGS="--url $URL"              # promote if the live verdict is promote_B
```

On `promote_B` the MLflow aliases swap (the challenger's version becomes `champion`, the old
champion becomes `challenger`, so a promotion is undone by promoting again), `models/model.joblib`
and `models/ab/` are refreshed from the aliases, and `configs/promoted_champion.yaml` names the
winner. Commit that file: CI retrains on every merge, and training keeps the promoted candidate as
champion instead of re-picking by CV score (the old champion becomes the challenger). Any other
verdict changes nothing. Every decision is logged to the MLflow experiment
`churnai-ab` (run `ab_decision`) and written to `reports/ab_decision.json`.

**Shadow mode** (not implemented) is a safer variant: B scores every request while A's answer is
returned. Customers never see B, and both models score the same people, so the comparison is
paired and needs far less data.

---

## Data drift study

**Project focus, part 2.** A course project cannot wait for real customers to change, so the
drift is simulated on the dataset itself, following our instructor's method:

1. Cut the 10,000 validated customers into **5 slices of 2,000** (rows 1–2,000, 2,001–4,000, …).
2. Train the model on **slice 1**.
3. Treat the **next slice as newly arrived data**: measure how different it is from slice 1
   (and from everything trained on so far), draw graphs, and score the model on it.
4. **Retrain on all slices so far**, then repeat with the next slice until every row is used.

```bash
make drift-study                                   # both scenarios, 5 slices, logged to MLflow
make drift-study DRIFT_ARGS="--slices 10"          # 10 slices of 1,000
make drift-study DRIFT_ARGS="--scenario natural --no-mlflow"
```

**How drift is measured, at every step:**

| Measure | What it tells us |
|---|---|
| **PSI** per feature, against slice 1 and against all training data so far | How far each feature's distribution moved. Below 0.1 stable, 0.1–0.2 moderate, above 0.2 drift |
| **Kolmogorov–Smirnov** test for numeric features | The largest gap between the two cumulative distributions, with a p-value |
| Mean, std and 5th–95th percentiles per slice | Whether values got higher, and whether they got more **varied** |
| **Prediction PSI** | Whether the model's predicted probabilities shifted (reference: its out-of-fold predictions on its own training data) |
| ROC-AUC, recall, precision on the new slice, for the **retrained** model and a model **never retrained** after slice 1 | Whether drift actually hurts, and whether retraining helps |

The focus features are **Age, Balance, CreditScore and EstimatedSalary**: they have the most
variety, so new customers are most likely to differ on them. PSI is still computed for all 13.

**Two scenarios** (`drift_study.scenarios` in `configs/config.yaml`):

* **`natural`**: the instructor's slicing in the original row order. The published dataset
  is already shuffled, so this is the **control**: it should show no drift.
* **`gradual_drift`**: the same rows, rearranged so each new slice holds older, wealthier
  customers with higher credit scores and salaries, **and more variety** (more extreme values
  in both directions). Every row is still used exactly once and every label is real, so
  churn changes only because those customers really churn more.

### Results (champion `lgbm_tuned`, 10,000 rows)

**Natural order (control): no drift.** The largest PSI at any step was
0.019, far below 0.1. Sequential slices of a shuffled dataset
come from the same population, so the detector raises no false alarm.

**Gradual drift: detected at step 3.**

| Step | Trained on → new data | PSI Age | PSI Balance | PSI CreditScore | PSI EstimatedSalary | Churn in new slice | AUC retrained | AUC never retrained |
|---|---|---|---|---|---|---|---|---|
| 1 | S1–S1 → S2 | 0.05 | 0.03 | 0.06 | 0.04 | 18% | 0.837 | 0.837 |
| 2 | S1–S2 → S3 | 0.10 | 0.08 | 0.11 | 0.14 | 18% | 0.859 | 0.841 |
| 3 | S1–S3 → S4 | **0.22** | 0.20 | **0.21** | **0.29** | 22% | 0.859 | 0.829 |
| 4 | S1–S4 → S5 | **0.60** | **0.38** | **0.58** | **0.56** | 28% | 0.872 | 0.830 |

* Drift builds gradually: stable at step 1, moderate at step 2, above 0.2 for three focus
  features at step 3 and for all four at step 4. Age's spread doubles (std 7 → 13).
* Churn in the new data rises from 15% to 28% because older customers churn more.
* **Retraining keeps up; not retraining does not.** The retrained model holds ROC-AUC at
  0.84–0.87, while the model trained only on slice 1 stays at 0.83–0.84. The gap grows with the
  drift: 0.02 at step 2, 0.03–0.04 once PSI is above 0.2. Drift alone did not break the model,
  but it is the signal to retrain.

![Scenarios compared](docs/figures/drift_scenario_comparison.png)

### Graphs

Every run writes these to `reports/drift_study/` and logs them to MLflow:

| Graph | Per |
|---|---|
| `step<k>_distributions.png`: focus features in slice 1, the training data and the new slice, with PSI and KS | step (iteration) |
| `step<k>_psi.png`: PSI of all 13 features against slice 1 and the training data | step |
| `psi_over_time.png`, `psi_heatmap.png`: drift per feature across the steps | scenario |
| `feature_trends.png`: mean and 5th–95th percentile band per slice (variety) | scenario |
| `performance.png`: ROC-AUC and recall, retrained vs never retrained | scenario |
| `prediction_drift.png`: actual vs predicted churn, prediction PSI | scenario |
| `scenario_comparison.png` | study |

`reports/drift_study/drift_study.md` is the full report with every table and graph.

### Tracked in MLflow: experiment `data-drift`

```
drift-study 2026-11-25 00:42          one run per study: settings, comparison graph, report, results.json
├── natural                           one run per scenario: every metric logged per step,
│   ├── natural step 1: S1-S1 -> S2   so MLflow draws each as a line over the iterations
│   ├── ...                           one run per step: its metrics, graphs and step_result.json
└── gradual_drift
    └── ...
```

Metric names: `psi_initial_<feature>`, `psi_training_<feature>`, `ks_initial_<feature>`,
`prediction_psi`, `retrained_roc_auc`, `stale_roc_auc` and more. In the MLflow UI, open the
`gradual_drift` run → **Model metrics** to see each one plotted over the steps.

### Drift study API (also live on Azure)

The Docker image includes MLflow, matplotlib and the dataset. CI runs the study before
building, so the deployed service serves its results and graphs, and can run a new study itself.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/drift/study` | All results of the latest study (JSON) |
| `GET` | `/drift/study/report` | The Markdown report |
| `GET` | `/drift/study/plots` | URL of every graph, per scenario and step |
| `GET` | `/drift/study/files/{path}` | One graph (PNG), e.g. `/drift/study/files/gradual_drift/step3_psi.png` |
| `GET` | `/drift/study/scenarios/{name}` | One scenario: slices and steps |
| `GET` | `/drift/study/scenarios/{name}/steps/{k}` | One iteration |
| `POST` | `/drift/study/run` | Run a new study in the background (202); body `{"n_slices": 10, "scenarios": ["natural"], "log_to_mlflow": true}`, all optional |
| `GET` | `/drift/study/status` | `idle`, `running`, `succeeded` or `failed` (with the error) |
| `GET` | `/drift/study/mlflow-runs` | Runs in the `data-drift` experiment of the service's MLflow store |
| `POST` | `/drift/compare` | PSI, KS and statistics between two sets of customers (`reference`, `current`); without `reference`, against the served model's training data |
| `GET` | `/drift/alerts` | Live drift alerts: current level (`ok`, `warning`, `drift`) per served variant and the latest alerts, newest first (`?limit=50`) |

```bash
URL=https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net
curl -s $URL/drift/study | python -m json.tool | head -40
curl -s -o step3.png $URL/drift/study/files/gradual_drift/step3_distributions.png
curl -s -X POST $URL/drift/study/run -H "Content-Type: application/json" -d '{"n_slices": 10}'
curl -s $URL/drift/study/status
```

---

## Drift → retrain → A/B loop

**Project focus, both parts together.** Drift says *when* to retrain; the A/B test decides
*whether* the retrained model is better. `make drift-loop` runs the whole cycle through the real
API routes, with the real alerting, A/B routing and decision rule:

1. **Monitor.** The data is ordered by the `gradual_drift` scenario and cut into 5 slices. The
   champion is trained on slice S1 ("last year"); the other 8,000 customers arrive as live
   traffic in batches of 250, served by the champion alone. After each batch the loop reads
   `GET /drift/alerts`.
2. **Retrain.** At the first `drift` alert, a challenger is trained on S1 plus every customer
   seen so far and registered with the `challenger` alias.
3. **A/B test.** The following customers are split 50/50 by a hash of their ID, and their real
   outcomes are sent to `POST /feedback`. `GET /ab/results` gives the verdict. The rule is fixed
   before the test: powered for a 10-point recall gain, recall significantly higher, cost no worse.
4. **Promote.** The MLflow aliases swap only on `promote_B`.

The loop uses its own registered model (`churnai-drift-loop`) and MLflow experiment
(`drift-loop`), so it never moves the aliases of the model the API serves. Output:
`reports/drift_loop/` (`drift_loop.md`, `results.json`, `timeline.png` and the bundle that
serves next). The **Drift loop** GitHub workflow runs it every Monday (or on demand), reports the
live service's drift level and A/B verdict, and publishes the report.

![Drift loop timeline](docs/figures/drift_loop_timeline.png)

**Result (full dataset, `lgbm_tuned` configuration):**

| Stage | What happened |
|---|---|
| Monitor | Warnings from batch 7 (Age, then CreditScore and EstimatedSalary above PSI 0.1); **drift alert at batch 16**, after 4,000 customers (EstimatedSalary PSI 0.21) |
| Retrain | Challenger trained on 6,000 customers: CV ROC-AUC 0.850 vs the champion's 0.828 |
| A/B test | 1,931 customers on A, 2,069 on B; recall 0.707 vs **0.750**, ROC-AUC 0.826 vs 0.870, cost per customer 44.48 vs **37.87** |
| Decision | Powered (383 churners per arm needed, about 500 reached), but recall +4.3 points has p = 0.12 and the cost interval (−14.31 to +1.58) includes 0: **keep_A**, the champion stays |

The retrained challenger looks better on every number, but not by enough to rule out noise under
the rule we fixed in advance, so the loop correctly refuses to swap. That is the point of putting
an A/B test after the retrain: a retrain is not automatically an improvement. The promotion path
itself (aliases swap, the winner is served next) is covered by the tests.

---

## Architecture

Two pipelines connected by a single hand-off artefact, the **model bundle**. Every
deployed model maps back to exactly one MLflow run.

```mermaid
flowchart LR
    subgraph training["Training (make data, make train)"]
        A["Raw CSV<br/>10,000 customers"] --> B["prepare_data<br/>validate, drop leakage, stratified split"]
        B --> C["train<br/>7 candidates, 5-fold CV, threshold tuning"]
        C --> D[("MLflow<br/>runs and model registry")]
        C --> E["models/model.joblib<br/>pipeline, threshold, drift reference, SHAP background"]
    end
    subgraph focus["Project Focus"]
        D --> AB["A/B testing<br/>make compare, make ab-online, make ab-promote"]
        A --> DS["Drift study<br/>make drift-study"]
        DS --> D
        A --> LOOP["Drift loop: alert, retrain, A/B, promote<br/>make drift-loop"]
        LOOP --> D
    end
    subgraph delivery["CI/CD (GitHub Actions)"]
        E --> IMG["Docker image<br/>model bundle, A/B bundles, drift study results"]
        DS --> IMG
        IMG --> GHCR["GHCR<br/>sha-xxxxxxx and latest"]
        GHCR --> AZ["Azure Web App"]
    end
    subgraph serving["Serving (FastAPI)"]
        AZ --> P["/predict, /predict/batch, /explain"]
        AZ --> H["/health, /stats<br/>latency per route, live PSI drift, A/B per variant"]
        AZ --> DR["/drift/study, /drift/compare, /drift/alerts"]
        AZ --> ABR["/feedback, /ab/results<br/>live A/B test"]
    end
```

**Inside the model pipeline:** feature engineering, then preprocessing (scaling and
one-hot encoding), then the estimator, all in one scikit-learn `Pipeline`. Preprocessing
is saved *inside* the model, so the API cannot drift from training.

---

## Quickstart

Requires **Python 3.11+** and Git. Run everything from the repository root.

**In short:**

```bash
git clone https://github.com/gehna88/MLOps_ChurnAI-.git && cd MLOps_ChurnAI-
make setup && make data && make train && make serve
```

Run these inside an activated virtualenv (step 1 below).

### 0. Clone

```bash
git clone https://github.com/gehna88/MLOps_ChurnAI-.git
cd MLOps_ChurnAI-
```

### 1. Create and activate a virtualenv

**Windows (PowerShell):**

```powershell
python -m venv $env:USERPROFILE\.venvs\churnai
& $env:USERPROFILE\.venvs\churnai\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

> On Windows, keep the venv outside OneDrive or other synced folders.

### 2. Install, prepare, train, serve

| Step | With `make` | Without `make` |
|---|---|---|
| Install | `make setup` | `pip install -r requirements/dev.txt` then `pip install -e . --no-deps` |
| Prepare data | `make data` | `python -m churnai.pipelines.prepare_data` |
| Train | `make train` | `python -m churnai.pipelines.train` |
| Serve | `make serve` | `uvicorn churnai.api.app:create_app --factory --port 8000` |

Then open **http://127.0.0.1:8000/docs** for interactive API docs.

> **Windows and `make`:** GNU Make is not installed by default. Install it with
> `winget install ezwinports.make` from a non-admin PowerShell (then reopen the terminal),
> or use the *Without `make`* column. Both are equivalent.

---

## Run with Docker

Requires [Docker](https://docs.docker.com/get-docker/).

**Fastest: one command, using the image CI published** (no Python, no training):

```bash
docker run --rm -p 8000:8000 ghcr.io/gehna88/churnai:latest
```

**From a clean clone: build the image yourself.** The image ships the trained model, the A/B
bundles and the drift study results, so create them first (Quickstart steps 0–2, then
`make ab-fetch` and `make drift-study`):

```bash
docker build -t churnai .
docker run --rm -p 8000:8000 churnai
```

(`make docker-build` and `make docker-run` do the same; `make docker-build` runs the drift study
first if it is missing.)

Then open **http://localhost:8000/docs**, or:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/stats
```

**Check the container's health check.** Docker calls `/health` every 30 seconds. After
about a minute, `docker ps` shows **(healthy)** in the STATUS column:

```bash
docker ps
# CONTAINER ID   IMAGE     ...   STATUS                    PORTS
# 1a2b3c4d5e6f   churnai   ...   Up 2 minutes (healthy)    0.0.0.0:8000->8000/tcp
```

**What's in the image** ([`Dockerfile`](Dockerfile)):
- Two stages on `python:3.11-slim`. The builder installs the serving dependencies
  (`requirements/serve.txt`), the drift study's (`requirements/drift.txt`: MLflow, matplotlib,
  scipy) and the `churnai` package into a virtualenv. The runtime stage copies that virtualenv,
  the config, `models/model.joblib`, the A/B bundles `models/ab/A.joblib` and `B.joblib`
  (`CHURNAI_AB_ENABLED=true`), the model catalogue, the dataset and the drift study results
  (`reports/drift_study/`), so the API can serve the study and run a new one. Optuna and pytest
  never enter the image.
- MLflow inside the container writes to `/app/mlflow` (see [RUNBOOK](RUNBOOK.md) section 6 to keep
  runs across restarts on Azure).
- It runs as a non-root user, listens on `$PORT` (default 8000, the exposed port), and logs one
  JSON line per request.
- `HEALTHCHECK` passes only when `/health` reports a loaded model.
- The build argument `BUILD` (CI passes the image tag, e.g. `sha-1a2b3c4`) is reported by
  `/health` as `"build"`, so you can always see exactly which image is serving.

---

## Deployment

The API runs on **Azure App Service (Web App for Containers)**:

**Live URL:** https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net

> The service may be **shut down after grading** to save cloud credit. If the URL doesn't
> respond, that's why. The first request after a long idle period can take up to a minute
> while Azure starts the container.

### How a change reaches production

```mermaid
flowchart LR
    A[Merge PR into main] --> B[CI: lint + test]
    B --> C["CI build: train, drift study, docker build, smoke-test"]
    C --> D["Push image to GHCR<br/>ghcr.io/gehna88/churnai:sha-xxxxxxx + latest"]
    D --> E["Deploy that exact tag to Azure<br/>(azure/webapps-deploy)"]
    E --> F["Wait until /health reports build = sha-xxxxxxx"]
```

Every image is tagged with its commit (`sha-xxxxxxx`), so any earlier version can be
redeployed. See [`RUNBOOK.md`](RUNBOOK.md) for redeploying and rolling back.

### Deployment steps

**One-time setup** (already done for the live service):

1. **Image registry:** CI pushes images to GitHub Container Registry. The `churnai` package
   is set to **Public** (GitHub → Packages → churnai → Package settings), so Azure can pull it
   without credentials.
2. **Azure Web App:** in the Azure portal, **Create a resource → Web App**:
   - Publish **Container**, OS **Linux**, plan **Basic B1** (resource group `churnai-rg`)
   - Container: registry `https://ghcr.io`, image `gehna88/churnai:latest`, port **8000**
3. **App settings:** `WEBSITES_PORT=8000`, and **Health check** path `/health`.
4. **Deploy credentials:** enable **SCM Basic Auth Publishing Credentials**
   (Configuration → General settings), then download the **publish profile**.
5. **GitHub repository settings** (Settings → Secrets and variables → Actions):

| Type | Name | Value |
|---|---|---|
| Secret | `AZURE_WEBAPP_PUBLISH_PROFILE` | contents of the publish profile file |
| Variable | `AZURE_WEBAPP_NAME` | `churnai-api` |
| Variable | `SERVICE_URL` | the live URL above (no trailing `/`) |

**Every deploy after that is automatic:** merge a pull request into `main`, and CI builds,
tests, pushes and deploys the new image. CI only passes once `/health` on the live service
reports the new build.

### Try the deployed service (cURL)

```bash
URL=https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net

# Health: model loaded, model version and the image build that is live
curl $URL/health

# Predict one customer
curl -X POST $URL/predict \
  -H "Content-Type: application/json" \
  -d '{"credit_score": 619, "geography": "France", "gender": "Female", "age": 42,
       "tenure": 2, "balance": 0, "num_of_products": 1, "has_cr_card": 1,
       "is_active_member": 1, "estimated_salary": 101348.88,
       "satisfaction_score": 2, "card_type": "DIAMOND", "point_earned": 464}'

# Explain the same prediction (top 5 SHAP drivers)
curl -X POST $URL/explain \
  -H "Content-Type: application/json" \
  -d '{"credit_score": 619, "geography": "France", "gender": "Female", "age": 42,
       "tenure": 2, "balance": 0, "num_of_products": 1, "has_cr_card": 1,
       "is_active_member": 1, "estimated_salary": 101348.88,
       "satisfaction_score": 2, "card_type": "DIAMOND", "point_earned": 464}'

# Monitoring: request counts, error counts and latency
curl $URL/stats
```

**Windows PowerShell** (no bash `curl` syntax needed):

```powershell
$URL = "https://churnai-api-g8a9fnb8ajhsbhhx.centralindia-01.azurewebsites.net"
$c = @{credit_score=619; geography="France"; gender="Female"; age=42; tenure=2; balance=0;
       num_of_products=1; has_cr_card=1; is_active_member=1; estimated_salary=101348.88;
       satisfaction_score=2; card_type="DIAMOND"; point_earned=464} | ConvertTo-Json
Invoke-RestMethod "$URL/health"
Invoke-RestMethod "$URL/predict" -Method Post -Body $c -ContentType "application/json"
Invoke-RestMethod "$URL/stats" | ConvertTo-Json -Depth 5
```

Example `/predict` response:

```json
{
  "churn_probability": 0.664,
  "churn_prediction": true,
  "threshold": 0.63,
  "model_version": "xgb_tuned-v1-afa3870f",
  "model_variant": "A"
}
```

> **Which model is live?** CI retrains from a clean clone on Linux for every image, and the
> top candidates (tuned LightGBM, tuned XGBoost and shallow XGBoost) are a statistical tie
> (see [Offline A/B](#2-offline-ab-real-difference-or-noise)). Tiny platform differences can
> decide which one is champion for a given image, so always read `model_version` from
> `/health` or `/predict` rather than assuming it.

### Monitoring

| What | Where |
|---|---|
| **Request count and average latency** | `GET /stats` (same as `/metrics`): `requests_total`, `requests_by_route`, `errors_total`, and `latency.avg_ms` / `p50_ms` / `p95_ms` / `p99_ms` over the last 1,000 requests |
| **Latency per route** | `latency_by_route` in `/stats`: count, avg, p50/p95/p99 and max for each route, so a fast `/health` can't hide a slow `/predict` |
| **Time inside the model** | `model_latency_by_route` in `/stats`: the prediction (and SHAP for `/explain`) alone, without HTTP and validation overhead |
| **Latency of one response** | `X-Response-Time-ms` header on every response |
| **Per-request logs** | One JSON line per request (`request_id`, `method`, `route`, `status`, `latency_ms`, `model_ms`, `variant`). Requests slower than 1,000 ms are logged at **WARNING** as `slow_request`. On Azure: **App Service → Monitoring → Log stream** |
| **Latency log file** | The same record appended to `logs/latency.jsonl` (`monitoring.latency_log`); `make latency-report` turns it into `reports/latency_report.md` with per-route percentiles and the 10 slowest requests |
| **Is it up, and which build?** | `GET /health`: `model_loaded`, `model_version`, `build` |
| **Data drift** | The `drift` block of `/stats`: PSI per feature and on predictions over the last 500 requests: `warning` above 0.1, `drift_detected` above 0.2 |
| **Drift alerts** | `GET /drift/alerts`, and one log line per alert with `event=drift_alert`: **WARNING** level for a warning, **ERROR** for drift (see below) |

#### API latency

Every response says how long it took (`X-Response-Time-ms`), `/stats` breaks latency down per
route and separates the time spent inside the model, and every request is appended to
`logs/latency.jsonl`. To see it locally:

```bash
source .venv/bin/activate
make serve                      # terminal 1: start the API
```

```bash
# terminal 2: send 50 predictions, then look at the latency
for i in $(seq 1 50); do curl -s -o /dev/null -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"credit_score": 619, "geography": "France", "gender": "Female", "age": 42,
       "tenure": 2, "balance": 0, "num_of_products": 1, "has_cr_card": 1,
       "is_active_member": 1, "estimated_salary": 101348.88,
       "satisfaction_score": 2, "card_type": "DIAMOND", "point_earned": 464}'; done

curl -s localhost:8000/stats | python -m json.tool | grep -A7 latency_by_route   # per route, live
make latency-report && cat reports/latency_report.md                             # from the log file
```

`make latency-report` writes `reports/latency_report.md` (and `.json`): requests, errors,
average, p50/p95/p99 and max latency per route, the model's share, and the 10 slowest requests.
On our laptop a warm `/predict` takes about 3 ms, 2.4 ms of it inside the model; the first
request after start-up is slower (30-50 ms) while the model warms up, which is why the report
shows percentiles and not only the average. Delete `logs/latency.jsonl` to start a fresh report.

On the live service the same numbers are in `/stats` and in Azure's Log stream (one line per
request with `latency_ms` and `model_ms`, and a WARNING `slow_request` line above 1 second).

#### Drift alerts

The service checks drift every 50 scored customers (once it has at least 100) and raises an
alert when the level rises:

| Level | When | Log line | Meaning |
|---|---|---|---|
| `ok` | every PSI ≤ 0.1 | none (`drift_resolved` when it comes back) | stable |
| `warning` | some PSI above 0.1, none above 0.2 | `WARNING`, `event=drift_alert`, `alert_level=warning` | a shift is starting: keep watching |
| `drift` | some feature PSI, or the prediction PSI, above 0.2 | `ERROR`, `event=drift_alert`, `alert_level=drift` | retrain and A/B test a challenger |

While the level stays raised, the alert repeats at most once every 5 minutes
(`monitoring.alert_cooldown_seconds`), so a drifting service doesn't flood the logs. Every
alert names the features that shifted, with their PSI:

```bash
curl -s $URL/drift/alerts | python -m json.tool
```

```json
{"level": "drift", "psi_warning_threshold": 0.1, "psi_alert_threshold": 0.2,
 "variants": {"A": {"level": "drift", "status": "drift_detected", "window_size": 500,
                    "drifted_features": ["Age"], "warning_features": ["Balance"]}},
 "alerts": [{"timestamp": "2026-11-29T17:05:12+00:00", "event": "drift_alert", "level": "drift",
             "variant": "A", "drifted_features": {"Age": 0.31}, "warning_features": {"Balance": 0.12},
             "message": "Data drift on variant A: Age shifted (retrain and A/B test a challenger)."}]}
```

**Email on an alert (Azure):** send the container logs to a Log Analytics workspace
(App Service → Monitoring → Diagnostic settings → `AppServiceConsoleLogs`), then create an
alert rule (Monitor → Alerts → Create → Custom log search) on
`AppServiceConsoleLogs | where ResultDescription has "drift_alert"`, with an action group that
emails the team. Steps are in [`RUNBOOK.md`](RUNBOOK.md#7-drift-alerts).

The drift study marks the same alerts: in `gradual_drift` a warning fires at step 2
(CreditScore and EstimatedSalary above 0.1) and a drift alert at step 3; `natural` raises none.

A quick live demo: call `/predict` a few times, then `/stats` again, and watch `requests_total`
rise and `latency.avg_ms` update. Azure's own startup probe (`/robots933456.txt`) is
answered but not counted, so `/stats` shows only real traffic.

---

## Commands

| `make` target | Equivalent command | Purpose |
|---|---|---|
| `setup` | `pip install -r requirements/dev.txt && pip install -e . --no-deps` | Install pinned dependencies and the package |
| `lint` | `ruff check src tests scripts` | Static checks |
| `test` | `pytest` | Full suite (201 tests) |
| `test-fast` | `pytest -m "not slow"` | Unit tests only (seconds) |
| `coverage` | `pytest --cov=churnai --cov-report=term-missing` | Suite with coverage report |
| `check` | lint + test | The gate CI runs |
| `profile` | `python -m churnai.pipelines.profile_data` | EDA report and leakage scan |
| `data` | `python -m churnai.pipelines.prepare_data` | Validate and split data |
| `train` | `python -m churnai.pipelines.train` | Train, track and register the champion |
| `tune` | `python -m churnai.pipelines.tune` | Optuna studies; best params become candidates in `configs/models.yaml` |
| `shap-backfill` | `python -m churnai.pipelines.backfill_shap` | Add SHAP plots to earlier MLflow candidate runs |
| `compare` | `python -m churnai.pipelines.compare_models` | Offline A/B: champion vs every candidate, with statistical tests |
| `ab-fetch` | `python -m churnai.pipelines.fetch_ab_bundles` | Download the champion and challenger bundles from their MLflow aliases |
| `ab-online` | `python -m churnai.pipelines.ab_online` | Simulated online A/B: power check, replay, verdict |
| `simulate-batches` | `python -m churnai.pipelines.simulate_batches` | Drifted future-year batches in `data/batches/` for the drift study |
| `drift-study` | `python -m churnai.pipelines.drift_study` | Sequential drift study: graphs per step, MLflow experiment `data-drift` (`DRIFT_ARGS="--slices 10"`) |
| `drift-loop` | `python -m churnai.pipelines.drift_loop` | Drift alert → retrain → A/B test → promote, on simulated drifting traffic (MLflow experiment `drift-loop`) |
| `ab-promote` | `python -m churnai.pipelines.ab_promote` | Promote the A/B challenger only if the verdict is `promote_B` (`AB_ARGS="--url $URL --dry-run"`) |
| `latency-report` | `python -m churnai.pipelines.latency_report` | Per-route API latency (avg, p50/p95/p99, max, model time) from `logs/latency.jsonl` |
| `pipeline` | data + train | End-to-end retrain |
| `serve` | `uvicorn churnai.api.app:create_app --factory --port 8000` | Run the API |
| `mlflow-ui` | `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000` | Browse experiments |
| `docker-build` | `docker build --build-arg BUILD=local -t churnai:local .` | Build the API image (needs a trained model; runs the drift study first if it is missing) |
| `docker-run` | `docker run --rm -p 8000:8000 churnai:local` | Run the image on http://localhost:8000 |
| `clean` | | Remove tool caches |
| `clean-artifacts` | | Remove generated data, models, reports and the MLflow store |

### What each pipeline produces

| Command | Outputs |
|---|---|
| `profile` | `reports/data_profile.md` |
| `data` | `data/processed/{train,test}.csv`, `summary.json`; rejected rows (with reasons) in `data/rejected/` |
| `train` | `models/model.joblib` (served), `models/<model>-v<version>-<run>.joblib` (versioned copy), `models/metadata.json`, `reports/leaderboard.csv`, one MLflow run per candidate (with SHAP plots), champion registered as `churnai-classifier@champion`, runner-up as `@challenger` |
| `tune` | `reports/tuning.csv`, tuned candidates in `configs/models.yaml`, MLflow experiment `churnai-tuning` |
| `compare` | `reports/ab_offline.{csv,md}`, MLflow experiment `churnai-ab` |
| `ab-online` | `reports/ab_online.md`, `logs/ab_*.jsonl`, MLflow experiment `churnai-ab` |
| `drift-study` | `reports/drift_study/` (`results.json`, `drift_study.md`, graphs per scenario and step), MLflow experiment `data-drift` |
| `drift-loop` | `reports/drift_loop/` (`drift_loop.md`, `results.json`, `timeline.png`, `champion.joblib`), MLflow experiment `drift-loop`, registered model `churnai-drift-loop` |
| `ab-promote` | `reports/ab_decision.json`, MLflow run `ab_decision`; on a win, swapped aliases and refreshed `models/` |
| `latency-report` | `reports/latency_report.md` and `reports/latency_report.json` |

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Churn probability, label and model version for one customer |
| `POST` | `/predict/batch` | Same for up to 1,000 customers |
| `POST` | `/explain` | Prediction plus the top 5 features driving it (SHAP, log-odds) |
| `POST` | `/feedback` | Report a customer's real outcome during an A/B test (404 when no test is running) |
| `GET` | `/ab/results` | Live A/B verdict: both arms' recall, precision, ROC-AUC, cost, the z-test and the decision (404 when no test is running) |
| `GET` | `/health` | Liveness and whether a model is loaded |
| `GET` | `/stats` | Request counts, error counts, latency (avg/p50/p95/p99), drift report; per-variant stats during an A/B test |
| `GET` | `/metrics` | Same as `/stats` |
| `GET` | `/model` | Full metadata and lineage of the served model |
| `GET` | `/` | Landing page pointing to `/docs`, `/health` and `/stats` |
| `GET` | `/docs` | Interactive Swagger UI |
| | `/drift/...` | Drift study endpoints: see [Drift study API](#drift-study-api-also-live-on-azure) |

Invalid input (out-of-range values, unknown categories, missing or extra fields) is
rejected with **422** before it reaches the model. Every response carries an
`X-Request-ID` header and an `X-Response-Time-ms` header, and every request is logged as one
JSON line with its latency.

### Example: predict

**bash / curl:**

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"credit_score": 619, "geography": "France", "gender": "Female", "age": 42,
       "tenure": 2, "balance": 0, "num_of_products": 1, "has_cr_card": 1,
       "is_active_member": 1, "estimated_salary": 101348.88,
       "satisfaction_score": 2, "card_type": "DIAMOND", "point_earned": 464}'
```

**PowerShell:**

```powershell
$c = @{credit_score=619; geography="France"; gender="Female"; age=42; tenure=2; balance=0;
       num_of_products=1; has_cr_card=1; is_active_member=1; estimated_salary=101348.88;
       satisfaction_score=2; card_type="DIAMOND"; point_earned=464} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -Body $c -ContentType "application/json"
```

**Response:**

```json
{
  "churn_probability": 0.6445,
  "churn_prediction": false,
  "threshold": 0.65,
  "model_version": "lgbm_tuned-v3-df37651d",
  "model_variant": "A"
}
```

`model_version` is `<model>-v<registry version>-<MLflow run id>`, so any prediction can be
traced back to the exact training run. `model_variant` is `A` unless an A/B test routes the
customer to the challenger (`B`).

### Example: explain

`POST /explain` with the same body returns:

```json
{
  "churn_probability": 0.6445,
  "base_value": -0.6654,
  "units": "log_odds",
  "top_features": [
    {"feature": "NumOfProducts",      "value": 1,        "shap_value":  0.728,  "direction": "increases_churn_risk"},
    {"feature": "Age",                "value": 42,       "shap_value":  0.3687, "direction": "increases_churn_risk"},
    {"feature": "IsActiveMember",     "value": 1,        "shap_value": -0.2984, "direction": "decreases_churn_risk"},
    {"feature": "Gender",             "value": "Female", "shap_value":  0.2916, "direction": "increases_churn_risk"},
    {"feature": "BalanceSalaryRatio", "value": 0.0,      "shap_value":  0.113,  "direction": "increases_churn_risk"}
  ]
}
```

One-hot columns are aggregated back to their original feature (for example, every
`Geography=*` column becomes `Geography`). Contributions are additive:
`base_value + Σ shap_value` equals the model's log-odds exactly. A test enforces this for
every model family.

### Input fields

| Field | Type | Allowed values |
|---|---|---|
| `credit_score` | int | 300 – 900 |
| `geography` | string | `France`, `Germany`, `Spain` |
| `gender` | string | `Female`, `Male` |
| `age` | int | 18 – 100 |
| `tenure` | int | 0 – 60 (years with the bank) |
| `balance` | float | 0 – 10,000,000 |
| `num_of_products` | int | 1 – 4 |
| `has_cr_card` | int | 0 or 1 |
| `is_active_member` | int | 0 or 1 |
| `estimated_salary` | float | 0 – 10,000,000 |
| `satisfaction_score` | int | 1 – 5 |
| `card_type` | string | `SILVER`, `GOLD`, `PLATINUM`, `DIAMOND` |
| `point_earned` | int | 0 – 10,000 |

These rules are generated from the same data contract (`src/churnai/data/schema.py`) used
for offline validation, so training-time and serving-time checks are identical.

---

## Project structure

```
ChurnAI/
├── .github/workflows/         # ci.yml (lint, test, build, deploy) and rollback.yml
├── configs/
│   ├── config.yaml            # paths, split, CV, MLflow, monitoring, A/B and drift study settings
│   ├── models.yaml            # candidate models and hyperparameters
│   └── tuning.yaml            # Optuna search spaces
├── data/raw/                  # source dataset (processed outputs are generated, not committed)
├── docs/                      # MLflow screenshots and README figures
├── requirements/              # pinned lock files: serve.txt, drift.txt ⊂ train.txt ⊂ dev.txt
├── scripts/                   # container health check, CI wait-for-deploy
├── src/churnai/
│   ├── config.py              # typed, validated settings (pydantic) with env overrides
│   ├── logging_utils.py       # one-line JSON logging
│   ├── exceptions.py          # project exception hierarchy
│   ├── data/                  # schema (data contract), validation, preparation, profiling, io
│   ├── features/              # feature engineering and the shared sklearn Pipeline
│   ├── models/                # model factory, training/selection, evaluation, bundle, MLflow tracking
│   ├── explain/               # SHAP explainer
│   ├── monitoring/            # PSI drift detection, drift alerts, request and latency metrics, drift study and its graphs
│   ├── api/                   # FastAPI app factory, routes, schemas, inference service, A/B and /ab/results, /drift endpoints
│   └── pipelines/             # CLI entry points: profile_data, prepare_data, tune, train, compare_models,
│                              #   fetch_ab_bundles, ab_online, ab_promote, simulate_batches, drift_study,
│                              #   drift_loop, latency_report, backfill_shap
├── tests/                     # 201 tests
├── Dockerfile, .dockerignore  # two-stage serving image
├── RUNBOOK.md                 # redeploy and roll back the live service
├── Makefile
└── pyproject.toml             # package metadata, ruff and pytest configuration
```

---

## Key design decisions

| Decision | Why |
|---|---|
| **One data contract** (`schema.py`) drives offline validation *and* the API request schema | Training and serving can't disagree about what valid input is |
| **Allow-list of features**, not a deny-list | A new upstream column, even a leaky one, can never silently reach training |
| **Preprocessing inside the model `Pipeline`** | The API reuses exactly the fitted transformations; no serving-side reimplementation |
| **Select on CV, report on test** | Model choice and threshold never see the test set, so the test score is unbiased |
| **Leakage guard** (test AUC > 0.95 aborts training) | Implausibly good results are treated as a bug, not a win |
| **Model bundle** (pipeline + threshold + lineage + drift reference + SHAP background) | One artefact to ship; serving predictions needs nothing else and never calls MLflow (MLflow in the image is used only by the drift study) |
| **`ExperimentTracker` interface** (MLflow or no-op) | Training logic is unit-testable without an MLflow server |
| **Model factory registry** | Adding a model family means registering one builder plus a YAML entry |
| **App factory, no global state** | Each test builds an isolated app with its own model |
| **Graceful degradation** | If the model is missing, the API still starts and `/health` reports `unavailable` instead of crash-looping |
| **Pinned, layered requirements** | `serve.txt` is the API; `drift.txt` (MLflow, matplotlib, scipy) adds the drift study to the image; Optuna and dev tools stay out of it |

### Drift monitoring

At training time a reference distribution of every feature, and of the predicted
probability, is stored in the bundle. The API keeps a rolling window of the last 500
requests and computes the **Population Stability Index** per feature. PSI > 0.2 flags
drift in `/metrics`, and PSI > 0.1 a warning; both raise [drift alerts](#drift-alerts). When drift is flagged: retrain (`make pipeline`), compare in MLflow,
then redeploy. The offline [data drift study](#data-drift-study) shows why: under gradual drift,
retraining held ROC-AUC while the never-retrained model fell behind once PSI crossed 0.2.

---

## Configuration

All settings live in `configs/config.yaml` and `configs/models.yaml`. Paths are relative
to the project root, so the project runs from any clean clone.

Environment variables override config without editing files:

| Variable | Purpose |
|---|---|
| `CHURNAI_HOME` | Project root (default: current directory) |
| `CHURNAI_CONFIG` | Path to an alternative config file |
| `CHURNAI_MODEL_DIR` | Where the model bundle is read and written |
| `CHURNAI_MLFLOW_TRACKING_URI` | For example, a remote MLflow server |
| `CHURNAI_MLFLOW_ARTIFACT_DIR` | MLflow artifact location |
| `CHURNAI_AB_ENABLED` | `true` serves the champion and challenger as an A/B test |
| `CHURNAI_DRIFT_STUDY_DIR` | Where the drift study writes and the API reads its results (default `reports/drift_study`) |
| `CHURNAI_LATENCY_LOG` | File the API appends one latency record per request to (default `logs/latency.jsonl`); on Azure, `/home/logs/latency.jsonl` survives restarts |
| `CHURNAI_LOG_LEVEL` | `DEBUG`, `INFO` (default), ... |
| `CHURNAI_LOG_FORMAT` | `json` (default for the API) or `text` |

**To add a model**, append a candidate to `configs/models.yaml`:

```yaml
- name: xgb_wide
  estimator: xgboost          # logistic_regression | xgboost | lightgbm
  params: {n_estimators: 600, max_depth: 4, learning_rate: 0.02, scale_pos_weight: auto}
```

---

## Testing

```bash
make test        # full suite (201 tests)       or: pytest
make test-fast   # unit tests only, seconds     or: pytest -m "not slow"
make coverage    # full suite with coverage     or: pytest --cov=churnai --cov-report=term-missing
```

The three areas the milestone asks for are covered by:
- **Data preparation:** `tests/test_prepare_data.py` and `tests/test_validation.py`
- **Model loading:** `tests/test_training.py`. It covers bundle load and save, the versioned
  copy, and a clear error when no model exists.
- **Prediction endpoint:** `tests/test_api.py`. It covers `/predict`, `/predict/batch`,
  `/explain` and 422 validation.

Tests run against an isolated temporary project (a stratified sample of the real data
plus fast model settings). They never touch your `models/` or `mlflow.db`, and they don't
require `make train` to have been run first.

| Area | What is verified |
|---|---|
| Data | Bad rows rejected with reasons; leakage and identifier columns can never reach training; deterministic stratified split |
| Models | Factory, `scale_pos_weight=auto`, threshold tuning, CV-only selection, leakage guard |
| Explainability | Top-k ordering; additivity for XGBoost, LightGBM and Logistic Regression |
| Monitoring | PSI maths; no false alarm on training-like traffic; detects shifted populations; the warning band; `/stats` |
| API latency | Per-route percentiles, model time only on model routes, the `X-Response-Time-ms` header, one latency-log line per request (not Azure's probe), `slow_request` warnings, and the latency report |
| A/B loop | `/ab/results` before and after feedback; the decision rule (win, tie, underpowered); the champion is served when A/B bundles are missing; the loop stops at the first drift alert, retrains, A/B tests and writes its report in its own registry; promotion swaps aliases only on `promote_B` (never on a dry run) and training then keeps the promoted champion |
| Drift alerts | Alerts when the level rises, repeats only after the cooldown, one `drift_resolved` on recovery, WARNING and ERROR log lines; study alerts per step; `/drift/alerts` before and after drifted traffic |
| A/B testing | Stable hash routing and split share; the variant is recorded with every prediction and joined to `/feedback`; per-variant stats; corrected t-test, Holm, McNemar, bootstrap and power maths; underpowered tests are refused a verdict |
| Drift study | Slicing uses every row once; the drift ordering is reproducible and really drifts; one step per new slice with its graphs; results, report and MLflow `data-drift` runs; a failed study keeps the previous results; every `/drift` endpoint, including path-traversal protection |
| API | All endpoints, 422 validation, batch limits, request-ID propagation, behaviour without a model |
| MLflow | Runs logged, champion registered, bundle lineage matches the registry |

### Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request to
`main`, every push to `main` and every `v*` tag, on fresh Ubuntu machines with **Python 3.11**.
It has three jobs, each with its own pass/fail status on the pull request:

| Job | What it does |
|---|---|
| **Lint (ruff)** | `make lint` |
| **Test (pytest)** | `make setup`, then the full pytest suite; results uploaded as `test-results` |
| **Build** (runs only if lint and test pass) | Trains the model and runs the drift study from a clean clone (`make profile`, `make data`, `make train`, `make drift-study`), builds the Docker image, runs it, checks `/health`, `/predict`, `/metrics`, `/drift/study`, a drift graph and `/drift/study/mlflow-runs`, and waits for Docker's `HEALTHCHECK` to report **healthy** |

On a **push to `main`** the build job also:
1. pushes the image to GHCR as `sha-xxxxxxx` and `latest` (release tags `v*` also get their own image tag)
2. deploys that exact tag to Azure and waits until `/health` reports it ([Deployment](#deployment))

A second workflow, [`rollback.yml`](.github/workflows/rollback.yml), redeploys any earlier
image tag on demand ([`RUNBOOK.md`](RUNBOOK.md)).

The training reports and model metadata are uploaded as a downloadable artifact on each
run (**Actions → a run → Artifacts**).

---

## Roadmap

| Milestone | Scope | Status |
|---|---|---|
| **1. Model, API and A/B testing** | Data pipeline, MLflow-tracked training and tuning, A/B testing, FastAPI `/predict` and `/explain`, tests, Makefile, README | ✅ |
| **2. Docker, CI/CD and deployment** | Multi-stage Docker image with healthcheck; CI with lint, test and build jobs; images pushed to GHCR; Azure Web App deployment; `/stats` monitoring; RUNBOOK and rollback workflow; reproducible drift batches | ✅ |
| **Project Focus: A/B testing and data drift** | Offline and simulated online A/B tests; live PSI monitor; sequential drift study with graphs per step, MLflow `data-drift` experiment and `/drift` API | ✅ all built: drift alerts, A/B on the live service with `/ab/results` and `make ab-promote`, and the drift → retrain → A/B loop (`make drift-loop`, weekly workflow) |
| **3. Final presentation** | Live demo of pipeline, MLflow, CI and API | ⏳ |

---

**Team:** Gehna Bhatia (29054) and M. Zayed Nauman (29047). See [CONTRIBUTION.md](CONTRIBUTION.md)
for who did what.
