# Predicting Late Delivery Risk in Supply Chain Operations

## Overview

This repository contains a CAP 3764 Fall 2026 team project examining
late-delivery risk in supply-chain operations. The current reproducible work
covers data loading, validation, deterministic cleaning, privacy and leakage
protection, numerical and categorical exploratory analysis, chronological
model validation, and a frozen final evaluation.

## Problem Statement

The goal is to estimate whether an order is at risk of late delivery
using information available at or near order/fulfillment decision time. The
dataset contains order-item rows, so every chronological partition keeps all
items from the same order together. The approved model uses only scheduled
shipping days and shipping mode; outcome-derived and post-order fields are
excluded.

## Dataset

Source: [DataCo Smart Supply Chain for Big Data Analysis](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis).
The canonical Latin-1 CSV has 180,519 order-item rows, 65,752 unique orders,
53 fields, and order timestamps from January 1, 2015 through January 31, 2018.
Fields cover shipping profiles, order/product details, sales/profit, customer
attributes, geography, dates, and delivery outcomes. Only shipping mode and
scheduled shipping days enter the frozen model.

The 95,729,629-byte (about 96 MB) source contains direct customer identifiers
and is kept local, ignored by Git, and unchanged during preprocessing.
The cleaned copy removes email, password, first/last names, and street address.
It still contains structural identifiers and geographic information and should
remain local. The small dictionary is tracked at
`data/raw/DescriptionDataCoSupplyChain.csv`. Dataset terms remain separate from
the project's MIT license.

### Verified archive import

Obtain the ZIP from the official Kaggle page above using **Download** while
signed in as required. Keep the archive outside the checkout. Import it with:

```bash
python -m src.acquire_data --archive /absolute/path/dataco-smart-supply-chain-for-big-data-analysis.zip
```

The importer streams only `DataCoSupplyChainDataset.csv`, checks its canonical
SHA-256, and publishes it to `data/raw/` only after verification. A CRLF source
is normalized in a temporary copy and checked against the same canonical hash.
The archive remains unchanged. Invalid, ambiguous, unsafe, corrupt, or changed
input fails without replacing existing raw data. It never extracts other members.

For an authorized command-line download, install the official Kaggle CLI in a
separate acquisition environment (`python -m pip install kaggle==2.2.5 six==1.17.0`), follow its
[authentication instructions](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication),
and run:

```bash
kaggle datasets download -d shashwatwork/dataco-smart-supply-chain-for-big-data-analysis -p /absolute/path/downloads
```

Then use the same verified import command. Keep Kaggle credentials and tokens
outside the checkout. If CLI access is unavailable, use Kaggle's manual ZIP
download. No network or Kaggle credentials are needed by the importer or CI.
See [Data Preprocessing](docs/DATA_PREPROCESSING.md) for the complete checksum
and cleaning policy and [verification evidence](docs/SUBMISSION3_VERIFICATION.md)
for the tested path and pending provider checks.

## Environment

Create the shared Python 3.11 Conda environment from the repository root:

```bash
conda env create -f environment-cap3764-team4.yml
conda activate cap3764-team4
```

The environment file preserves the exact reproducibility pins and includes the
Streamlit pin for the UI and the FastAPI, Uvicorn, and httpx pins for the
prediction service.
Check the local runtime and source-data integrity before running the pipeline:

```bash
python -m src.project_preflight
```

This diagnostic is read-only. It reports a missing or wrong raw file separately
from the common case where the correct CSV was converted from LF to CRLF line
endings.

## Preprocessing

Generate the local cleaned dataset with:

```bash
python -m src.preprocessing
```

This reads the immutable raw file using Latin-1 encoding and writes
`data/processed/dataco_clean.csv`. Generated processed files are ignored by Git.
The workflow performs no EDA, learned imputation, encoding, scaling, data
splitting, or modeling.

The companion notebook, `notebooks/01_data_preprocessing.ipynb`, demonstrates
the same preprocessing decisions without charts or predictive analysis.

Feature eligibility and leakage rules are documented in
[Feature Policy](docs/FEATURE_POLICY.md).

## Exploratory Analysis

The Phase 1 exploratory analysis uses the cleaned order-item dataset and is
split across two notebooks:

- `notebooks/02_numerical_eda.ipynb` examines numerical distributions,
  shipping-duration patterns, outcome comparisons, correlations, and outliers.
- `notebooks/03_categorical_eda.ipynb` examines categorical volumes and
  late-delivery rates, including geographic, product, shipping-mode, and
  leakage-focused views.

Generated charts are stored under `reports/figures/numerical/` and
`reports/figures/categorical/`. The findings are descriptive associations, not
causal claims or evidence that a field is eligible for predictive modeling.

## Modeling and Evaluation

Submission 2 uses chronological, order-grouped train, validation, and final-test
partitions. Validation work compared the always-late reference, a fixed shallow
decision tree, alert policies, and a small training-only AutoML-style search.
The recorded final choice is the depth-3 decision tree at a fixed 0.50 alert
threshold, fitted on training data only.

The frozen final-test item-level result is:

| Unit | Rows/orders | Average precision | Precision | Recall |
|---|---:|---:|---:|---:|
| Order item | 22,778 | 0.749683 | 84.65% | 54.02% |
| Unique order (supplemental) | 13,151 | 0.749332 | 84.76% | 53.72% |

The unique-order row is a post-hoc reporting supplement that weights every
`order_id` once. It reproduces the frozen item-level contract before aggregating
predictions. See [Final Evaluation](docs/FINAL_EVALUATION.md) and
[Supplemental Unique-Order Evaluation](docs/ORDER_LEVEL_EVALUATION.md).

The final test has already been examined. Its results must not be used to tune
the model, features, preprocessing, or threshold. A future candidate requires a
new protocol with an untouched test set.

To reproduce the tracked evaluation artifacts after preflight succeeds:

```bash
python -m src.baseline_evaluation
python -m src.tree_evaluation
python -m src.alert_policy_evaluation
python -m src.automl_evaluation
python -m src.final_evaluation
python -m src.order_level_evaluation
```

## Final Report

The executive summary is
[`reports/executive_summary_report.docx`](reports/executive_summary_report.docx),
a filled copy of the instructor template (585 words of report text, excluding
table cells and captions). Its source text, number provenance, and integrated
teammate findings are in [Executive Summary Source](docs/EXECUTIVE_SUMMARY_SOURCE.md).

The three report figures are drawn only from tracked JSON/CSV reports; no
customer data is read and no model is fitted:

```bash
python -m src.final_visuals
```

| Figure | Shows |
|---|---|
| `reports/figures/final/fig1_model_comparison.png` | Validation AP tie among tuned models and the frozen final-test result |
| `reports/figures/final/fig2_alert_policy_tradeoff.png` | Validation precision/recall for each alert policy and the frozen 0.50 rule |
| `reports/figures/final/fig3_profile_risk_and_errors.png` | Validation profile calibration and where false alerts and misses fall |

## Verification and Contributions

Run the automated tests with:

```bash
pytest -q
```

GitHub Actions runs the same suite and validates tracked notebook/report JSON on
every pull request and push to `main`. Repository administrators should enable
the settings in [Repository Guardrails](docs/REPOSITORY_GUARDRAILS.md) after the
workflow succeeds so changes to `main` require a reviewed, green pull request.

## Repository Structure

```text
CAP_3764_2026_Fall_Team_4/
├── data/
│   ├── raw/          # Local immutable source data and tracked data dictionary
│   └── processed/    # Locally generated, ignored cleaned data
├── docs/             # Workflow, policy, and evaluation documentation
├── notebooks/        # Preprocessing and teammate analysis notebooks
├── reports/          # Tracked evaluation artifacts and generated figures
├── src/              # Loading, validation, cleaning, modeling, and checks
├── tests/            # Synthetic-data unit tests
├── environment-cap3764-team4.yml
├── LICENSE
└── README.md
```

## Submission 3 deployment

The frozen depth-3 tree and threshold 0.50 remain the demonstration contract.
The model exporter (`src/export_deployment_model.py`) and the Streamlit client
are on `main`; the FastAPI service is `src/prediction_api.py`. Run from the
repository root:

```bash
python -m src.project_preflight
python -m src.preprocessing
python -m src.export_deployment_model
uvicorn src.prediction_api:app --host 127.0.0.1 --port 8000
```

In a second terminal with the same environment active:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` and `http://127.0.0.1:8000/docs`.
Use the synthetic examples and individual/batch parity checks in the
[demo runbook](docs/SUBMISSION3_DEMO.md). API requests, errors, and
troubleshooting are in the [API guide](docs/SUBMISSION3_API.md). Do not load
joblib files from untrusted sources. Swagger UI at `/docs` loads its assets from
a CDN; `curl` against the loopback API works without a network.

Joined smoke test, December 10, 2026, on `feature/submission3-fastapi-inference`
at `b9488ea` (merged with `main` at `f3afb10`), Python 3.11.16, scikit-learn
1.5.2, fastapi 0.166.0, uvicorn 0.56.0, streamlit 1.68.0, macOS arm64:

- The exporter reproduced the archived validation results and fitted-model
  fingerprint, and its four profile predictions equalled
  `reports/submission3_reference_predictions.json`. Final test was not scored.
- `/health` returned `ready`, `frozen-tree-v1`, and threshold 0.5.
- `POST /predict` for First Class / 1 returned 0.9563 with an alert.
- The five-row sample batch returned five predictions in input order with three
  alerts; the repeated First Class row matched the first.
- A batch containing First Class / 4 returned HTTP 422 naming row 1, with no
  partial predictions.
- In the Streamlit browser UI, the individual First Class prediction showed
  95.6%, a 50.0% threshold, the alert, and `frozen-tree-v1`. Uploading the sample
  CSV scored five orders and flagged three. The downloaded predictions CSV began
  with `shipping_mode` and `days_for_shipment_scheduled`, followed by the four
  prediction columns, and kept input order and the duplicate row.

Not verified: Windows or Linux, and a fresh-clone environment build (the CI
`verify` check builds the Conda environment).

The [Submission 3 verification record](docs/SUBMISSION3_VERIFICATION.md) tracks
the clean environment, acquisition, report/deck handoffs, and submission checks.
Review the [Word summary](reports/submission3_executive_summary.docx) and
[PowerPoint integration draft](reports/submission3_presentation.pptx) alongside
the [presentation handoff notes](docs/SUBMISSION3_PRESENTATION_NOTES.md).

## Team

- Chaitanya Raj Shah
- Naw Lin Lun Nway
- Param Patel
- Abhiram

## Course

CAP 3764 — Fall 2026

## License

Original project code and materials created by the team are licensed under the MIT License. The DataCo dataset is not covered by this license and remains subject to the terms of its original source.
