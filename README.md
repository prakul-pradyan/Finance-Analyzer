# Personal Finance Analyzer and Expense Predictor

> A full-stack ML system that categorises bank transactions with a hybrid classifier (macro-F1 0.983 on a 30% holdout, against 0.036 for a majority-class baseline), forecasts next-month spending with 90% intervals, and flags unusual charges, using a synthetic 1,200-row dataset.

![Analysis overview](docs/screenshots/analysis-overview.png)

---

## Live Demo

- **Application:** not hosted. Run locally with the steps under [Installation](#installation).
- **Video demo:** not recorded.
- **Model/API:** not deployed. The FastAPI backend is documented at `/docs` when run locally.
- **Dataset:** [data/sample_transactions.csv](data/sample_transactions.csv) (synthetic, included).

Screenshots: [dashboard](docs/screenshots/dashboard.png), [analysis overview](docs/screenshots/analysis-overview.png), [assistant](docs/screenshots/analysis-assistant.png), [mobile sign-in](docs/screenshots/login-mobile.png).

> The sample is synthetic, so these results show the pipeline behaves as designed. They are not evidence of accuracy on real bank data.

---

## Project Overview

### Problem

Individuals with several accounts or cards often cannot see where their money goes. Subscriptions renew unnoticed,
one-off charges look like routine spending, and it is hard to tell whether this month is on track.

This project turns a bank CSV into categorised spending, a next-month range, and a short list of transactions worth
checking.

### Objective

The objective is to develop an AI/ML system that:

- Assigns each transaction to a spending category, using a trained classifier with a rules and LLM fallback for uncertain rows.
- Forecasts next-month outflow with intervals whose coverage is measured on held-out data.
- Flags unusual transactions with a per-transaction explanation.
- Runs as a secured web application where each user sees only their own uploads.

### Intended Users

Individuals reviewing their own bank or card transactions, and developers who want a worked example of an ML pipeline
behind an authenticated web API.

### Success Criteria

These targets were set by the author for this project. They are not requirements from a real stakeholder.

| Area | Target (proposed) | Result on synthetic sample |
|---|---|---|
| Categorization | Macro-F1 clearly above a majority baseline | 0.983 (hybrid, default threshold 0.6) vs 0.036 baseline |
| Forecast | Beats a naive last-value forecast; intervals close to nominal coverage | MASE 0.581 vs 0.737; coverage 88.3% vs 90% nominal |
| Anomaly detection | Better than chance on labelled examples | Precision 0.10 vs 0.0084 random; recall 0.60 |
| Inference time | Under 500 ms per call | **Not measured** |
| Usability | Works end to end in a browser | Browser test passes locally (`E2E_BASE_URL` set) |

---

## Key Results

Categorization is multi-class, so precision, recall and ROC-AUC are not reported per class here. The evaluation report
has the full breakdown.

| Metric | Baseline (majority class) | Final model (hybrid, threshold 0.6) |
|---|---:|---:|
| Accuracy | 0.218 | 0.981 |
| Macro-F1 | 0.036 | 0.983 |
| Precision (macro) | Not reported | Not reported |
| Recall (macro) | Not reported | Not reported |
| ROC-AUC | Not applicable (multi-class) | Not reported |

Source: [docs/evaluation_report.md](docs/evaluation_report.md) and [evals/results.json](evals/results.json).

Anomaly detection (binary, 10 labelled positives among 1,188 expenses):

| Metric | Random baseline | Final model (Isolation Forest, 5% contamination) |
|---|---:|---:|
| Precision | 0.0084 | 0.10 |
| Recall | Not applicable | 0.60 |
| PR-AUC | Not applicable | 0.237 |

### Main Outcome

- **Best model:** Random Forest for the text classifier, used inside a hybrid pipeline with rules and an LLM fallback.
- **Primary test metric:** macro-F1 of 0.983 on a 30% holdout (376 rows), at the default LLM threshold of 0.6.
- **Improvement over baseline:** macro-F1 rises from 0.036 (majority class) to 0.983. Keyword rules alone reach 0.792.
- **Most important finding:** the hybrid pipeline sends only 12 of 376 holdout rows to the rules or LLM fallback. The
  classifier handles the rest.

> **Open discrepancy:** `evals/results.json` reports macro-F1 0.987 for Random Forest in the model comparison, but the
> evaluation report's "classifier only" row shows 0.952. The two runs differ somewhere in the evaluation script and
> have not been reconciled. Treat the 0.952 and 0.987 figures as unresolved until they are.

> Results come from a 30% holdout split. Forecast and anomaly results use walk-forward backtests and labelled
> examples respectively. None of the reported numbers come from training data.

---

## System Workflow

```mermaid
flowchart TD
    A["Raw CSV upload"] --> B["Column mapping and validation"]
    B --> C["Feature engineering (TF-IDF text, amounts, dates)"]
    C --> D["Categorizer: Random Forest, calibrated"]
    D --> E{"Confidence >= 0.6?"}
    E -- yes --> F["Category from classifier"]
    E -- no --> G["Rules or LLM fallback"]
    F --> H["Forecast, anomaly and segment models"]
    G --> H
    H --> I["FastAPI results API"]
    I --> J["React dashboard and assistant"]
```

---

## Dataset

| Item | Description |
|---|---|
| Source | Generated synthetic data, included in the repository |
| Dataset link | [data/sample_transactions.csv](data/sample_transactions.csv) |
| Size | 1,200 rows and 4 columns (1,188 expenses, 10 labelled anomalies) |
| Time period | 2025-04-07 to 2026-04-02 |
| Target variable | `category` (10 classes) for categorization |
| Problem type | Multi-class classification (categories), forecasting (time series), anomaly detection, clustering (segments) |
| Licence | Generated for this project. No separate licence. The repository has no LICENSE file yet |

### Important Features

| Feature | Description |
|---|---|
| `date` | Transaction date. Used for monthly totals, forecasting and recurring-payment cadence |
| `amount` | Signed amount. Parsed from `$1,200.50` and `(45.00)` formats |
| `description` | Merchant or narrative text. Main input to the TF-IDF categorizer |
| `category` | Spending category label (training and evaluation target) |
| `is_anomaly` | Derived flag for each row from the anomaly model; labelled `UNUSUAL:` rows are used for evaluation only |

### Data Privacy

The sample data is synthetic, so it contains no real person's data and no account numbers. Uploads are stored per
user, and runtime data (databases, uploads, model files, MLflow runs) is excluded from git.

Do not upload:

- Personally identifiable information from real accounts into a shared or public deployment.
- Credentials, API keys or the `.env` file.
- Data you do not have permission to process.

---

## Data Preparation

The following preparation steps were performed:

- Parsed currency strings (`$1,200.50`) and bracketed negatives (`(45.00)` as -45.00).
- Mapped common column-name aliases to the required fields, and let users map other columns in the upload form.
- Rejected files with missing required columns, too many rows, or unreadable content.
- Redacted emails, phone numbers, card and account numbers, and IBANs from descriptions before any LLM call.
- Encoded text with TF-IDF for the categorizer.
- Built a holdout split of 20% for the classifier (`TEST_SIZE = 0.2`), stratified by category.
- Built a drift reference of 1,188 expense amounts for the PSI check.
- Prevented leakage by fitting the TF-IDF and classifier on the training split only, and by using walk-forward
  backtests for forecasting so that no model sees a future month.

> The evaluation report describes the holdout as 30%. The code uses `TEST_SIZE = 0.2`. Confirm which split produced
> the published numbers before quoting either figure.

### Data Validation

- Verified schema and data types on upload.
- Checked required columns and that the file has rows.
- Checked category labels against the known set.
- Used the target distribution to judge the majority-class baseline.
- Checked that the anomaly labels are used only for evaluation, not for training.

---

## Exploratory Data Analysis

### Important Observations

1. **Groceries is the largest spending category.**
   The assistant's spend tool reports 145,047.88 across 1,188 expenses in total, and Groceries leads the category totals.
   This matters because a cap there would have the largest effect on spending.

2. **Spending is spread across the year, with one partial month.**
   The data runs to 2026-04-02, so April 2026 holds only 596.02. Any monthly comparison must exclude that partial month.

3. **Unusual charges are rare but over-flagged.**
   Only 10 expenses are labelled unusual, while the detector flags 60. Precision is low by design, because the
   contamination setting flags 5% of rows whatever the data looks like.

> No EDA figures are plotted in this repository. The dashboard screenshots show the same views in the app.

---

## Modelling Approach

### Baseline

The baseline model was a **majority-class predictor**, which achieved **macro-F1 0.036** and accuracy 0.218 on the
categorization holdout.

Other simple baselines were also compared:

- Keyword rules: macro-F1 0.792, covering 78% of rows.
- For forecasting, a naive last-value forecast: MASE 0.737.

### Models Compared

| Model | Important configuration | Validation score | Reason considered |
|---|---|---:|---|
| Majority class | Predicts the most common label | Macro-F1 0.036 | Floor for comparison |
| Keyword rules | Hand-written merchant keywords | Macro-F1 0.792 | Cheap and explainable |
| Logistic Regression | `max_iter=1000`, TF-IDF input | Accuracy 0.952, macro-F1 0.840 | Strong linear baseline |
| XGBoost | 100 estimators, `mlogloss` | Accuracy 0.945, macro-F1 0.947 | Tree boosting on text features |
| Random Forest | 100 estimators, TF-IDF input | Accuracy 0.988, macro-F1 0.987 | Selected by macro-F1 |
| Hybrid (final) | Random Forest, falls back to rules or LLM when confidence < 0.6 | Macro-F1 0.983 | Best trade-off on the eval report |

Scores for the first three rows are from `evals/results.json`. The hybrid row is from the evaluation report.

### Final Model

The final categorizer is **a Random Forest classifier with a hybrid fallback**. It was selected because:

- It has the highest macro-F1 in the model comparison.
- Its probabilities are calibrated with sigmoid calibration, and the calibration error is recorded in the metrics.
- The fallback is cheap: only uncertain rows reach the rules engine or an LLM, so most of the work runs locally.

### Hyperparameter Tuning

- **Method:** a small, fixed set of configurations. No automated search (no Grid Search, Random Search or Optuna).
- **Validation strategy:** a single stratified holdout for categorization. Walk-forward backtesting over 4 folds for forecasting.
- **Primary optimisation metric:** macro-F1 for categorization. MASE for forecasting.
- **Important parameters:** `RANDOM_STATE = 42`, `TEST_SIZE = 0.2`, `n_estimators = 100`, `LLM_CONFIDENCE_THRESHOLD = 0.6`,
  `CONTAMINATION = 0.05`, `ALPHA = 0.10` (90% intervals).

---

## Model Evaluation

### Test Results

| Metric | Score |
|---|---:|
| Macro-F1 (categorization, hybrid) | 0.983 |
| Accuracy (categorization, hybrid) | 0.981 |
| Forecast MASE (Linear Regression) | 0.581 |
| Forecast interval coverage (90% nominal) | 88.3% |
| Anomaly precision / recall | 0.10 / 0.60 |
| Chat tool selection (6 questions) | 100% |

### Confusion Matrix

A confusion-matrix image is not included in this repository yet. Per-class numbers live in
[evals/results.json](evals/results.json).

### Error Analysis

The model commonly fails when:

- The description is short or generic, so the classifier is uncertain. The hybrid pipeline sends these rows to the fallback.
- A merchant has few training examples in its category.
- A transaction looks ordinary but has an unusual amount, so the anomaly model flags it.

Possible reasons include:

- Only 1,200 synthetic rows, so classes have few examples.
- Ambiguous merchants that could belong to two categories.
- Synthetic descriptions may not match the wording of real bank exports.
- Feature limitations: TF-IDF text plus amount and date features do not capture the full context of a merchant.

### Interpretation

The most influential signals were identified per transaction with SHAP for the anomaly model:

1. **Amount** — large or unusual amounts drive most flags.
2. **Description text** — merchant wording drives category predictions.
3. **Date context** — monthly totals and recurring cadence shape forecasts and recurring-payment detection.

> Feature importance shows association with predictions. It does not establish causation.

---

## Generative AI / RAG Configuration

The project uses LLMs for categorization fallback, insight writing and chat. It does **not** use retrieval-augmented
generation: there are no embeddings and no vector database.

| Component | Selection |
|---|---|
| LLM | Local rules by default. Optional: Claude Haiku 5.5 (categorization) and Sonnet 5.5 (chat and insights), needs `ANTHROPIC_API_KEY`. Optional: Ollama with `qwen2.5:3b`. |
| Embedding model | None |
| Vector database | None |
| Chunk size and overlap | Not applicable |
| Retrieval method | Not applicable. The chat assistant calls 7 typed tools over the user's own results. |
| Number of retrieved chunks | Not applicable |
| Framework | Custom provider interface (`backend/app/llm/`) |

### Prompt Strategy

Insight prompts receive computed facts only (totals, categories, forecast range, flagged counts), not raw rows. Chat
uses function calling over fixed tools. The assistant cannot write SQL.

### RAG Evaluation

Not applicable: there is no retrieval step.

Chat was evaluated on 6 questions with the local router. Tool selection was correct on 6 of 6 cases, and answers
matched an independent ground truth on 6 of 6. The Claude and Ollama paths were not evaluated live.

### Hallucination Controls

- Insight text is checked for numbers that do not appear in the computed facts.
- The chat tools return computed results, and answers are built from them.
- Descriptions are redacted before any provider call.
- The Claude and Ollama providers fall back to the rules engine if a call fails, and the fallback is recorded.
- Live evaluation of the LLM providers is still outstanding.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11, TypeScript |
| Data processing | Pandas, NumPy |
| Machine learning | scikit-learn, XGBoost, SHAP, statsmodels (ARIMA) |
| Generative AI | Anthropic API (optional), Ollama (optional), local rules |
| Database | SQLite by default, PostgreSQL via Docker Compose |
| API | FastAPI, SQLAlchemy, Pydantic |
| Interface | React 18, TypeScript, Vite, Recharts |
| Deployment | Docker Compose (API, web, PostgreSQL). Not deployed |
| Experiment tracking | MLflow (runs and model registry with a `champion` alias) |
| Testing | pytest, Playwright (browser test) |

---

## Repository Structure

```text
Finance-Analyzer/
├── README.md
├── docs/
│   ├── screenshots/              dashboard, analysis overview, assistant, mobile sign-in
│   ├── evaluation_report.md
│   ├── security.md
│   ├── decisions.md
│   └── model_cards/
├── data/
│   └── sample_transactions.csv   synthetic; runtime data is gitignored
├── evals/
│   └── results.json              machine-readable evaluation output
├── scripts/
│   ├── run_evals.py
│   ├── seed_demo.py
│   ├── check_ollama.py
│   └── build_drift_reference.py
├── backend/
│   ├── app/
│   │   ├── api/                  auth, uploads, budgets, exports, admin
│   │   ├── core/                 config, database, security, PII redaction, rate limits
│   │   ├── ml/                   preprocessing, categorizer, forecasting, anomaly,
│   │   │                         segmentation, recurring, drift, calibration, pipeline, tracking
│   │   └── llm/                  providers (local, Ollama, Claude), hybrid categorization, tools, insights
│   ├── tests/                    pytest suite and a browser test
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/                      React app: pages, components (one per tab), API client
│   └── Dockerfile
├── docker-compose.yml
└── .env.example
```

> Runtime data (databases, uploads, trained model files, MLflow runs) is not committed.

---

## Installation

### Prerequisites

- Python 3.11
- Node 22
- Git
- Optional: Docker, for the Compose setup
- Optional: [Ollama](https://ollama.com) for a free local language model

### 1. Clone the Repository

```bash
git clone https://github.com/prakul-pradyan/Finance-Analyzer.git
cd Finance-Analyzer
```

### 2. Create a Virtual Environment

```bash
cd backend
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file based on `.env.example`. At minimum set `JWT_SECRET`:

```bash
export JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
```

Never commit the real `.env` file. The app runs with no API key. Set `LLM_PROVIDER=ollama` for a local model, or
`ANTHROPIC_API_KEY` for Claude.

> `.env.example` does not list `OLLAMA_HOST` or `OLLAMA_MODEL` yet. The defaults are `http://127.0.0.1:11434` and
> `qwen2.5:3b`.

---

## Usage

### Run the API

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### Run the Frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev        # open http://localhost:5173
```

### Analyse a File

Sign up in the browser, then upload `data/sample_transactions.csv`. Analysis runs in the background, and the dashboard
updates when it completes.

### Run the Evaluation

From the project root:

```bash
python scripts/run_evals.py    # rewrites evals/results.json and docs/evaluation_report.md
```

### Run the Local Model Check

With Ollama running and `qwen2.5:3b` pulled:

```bash
python scripts/check_ollama.py
```

### Run with Docker

```bash
export JWT_SECRET="..."        # required
docker compose up --build      # Postgres + API + web, at http://localhost:8080
```

---

## Example Prediction

### Input

A CSV upload to `POST /api/uploads` with columns `date, amount, description, category`:

```csv
date,amount,description,category
2026-03-17,-27.12,Netflix monthly subscription,Subscriptions
```

### Output

The transactions endpoint returns one item per row. The shape is shown below. The values are illustrative, not a
recorded run:

```json
{
  "date": "2026-03-17",
  "amount": -27.12,
  "description": "Netflix monthly subscription",
  "category": "Subscriptions",
  "category_source": "classifier",
  "category_confidence": 0.94,
  "is_anomaly": false,
  "anomaly_score": -0.03
}
```

A real chat answer from the evaluation run:

> "Found 7 matching transactions. Latest: 2026-03-17 Netflix monthly subscription 27.12; 2026-02-09 Netflix monthly subscription 35.42; 2026-01-15 Netflix monthly subscription 33.60."

---

## Deployment

The application has a Docker Compose setup. It is **not deployed** to any public host.

### Deployment Architecture

```mermaid
flowchart TD
    A["User"] --> B["Web Application (React, nginx)"]
    B --> C["Prediction API (FastAPI)"]
    C --> D["Preprocessing Pipeline"]
    D --> E["Trained Models (per upload)"]
    E --> C
    C --> B
```

### Operational Considerations

- **Model version:** categorizer selected per upload and logged to MLflow. The registry keeps a `champion` alias.
- **Average latency:** **not measured**.
- **Expected usage:** not defined. The rate limiter is set for a single-user demo.
- **Monitoring:** drift check (PSI) on each upload. No live monitoring of errors or cost.
- **Fallback behaviour:** when a provider call fails, the app uses the local rules engine and records the fallback.

---

## Testing

Run the test suite:

```bash
cd backend
pytest -q
```

The suite has **105 passing tests and 1 skipped**. The skipped test is the browser test, which runs only when
`E2E_BASE_URL` is set.

Tests cover:

- Auth, owner isolation and admin roles (`test_auth_and_isolation.py`, `test_auth_extras.py`)
- Upload API, column mapping and validation (`test_uploads_api.py`, `test_import_and_exports.py`)
- ML pipeline, calibration, recurring detection, drift and the MLflow registry (`test_ml.py`, `test_ml_upgrades.py`)
- Budgets (`test_budgets.py`)
- LLM layer, hybrid routing and the Ollama provider with a scripted fake (`test_llm.py`, `test_ollama.py`)
- The real UI through a browser test (`test_e2e_browser.py`), when `E2E_BASE_URL` is set

The suite does not test a live Ollama or Claude model.

---

## Limitations and Responsible AI

### Limitations

- The data is synthetic, so the models have only been checked on data generated to look like bank statements.
- The categorization rules were written after reading the sample's merchant names, so their score is optimistic.
- Only 10 labelled anomalies exist, so precision and recall are noisy.
- The categorization holdout split is described as 30% in the report and 20% in the code. Confirm before quoting.
- The Claude and Ollama providers have not been run against live models.
- Inference latency has not been measured.

### Risks

- **Bias:** categories and merchant names may reflect the author's assumptions about spending. Users with different merchants or currencies may see worse results.
- **Privacy:** uploads are stored per user. Descriptions are redacted before any LLM call. Password reset links are written to the server log, which is only safe on a local machine.
- **Incorrect predictions:** a wrong category or a false anomaly flag can mislead a budget decision.
- **Misuse:** the app should not be used for credit, lending or tax decisions.

### Safeguards

- Every flag and category is a suggestion the user can review and change.
- Low-confidence categories go to the fallback, not a forced label.
- Input validation on file size, row count, columns and chat length.
- Drift check warns when uploaded amounts differ from the reference data.
- Descriptions are redacted before any provider call.

> This system is intended to support personal decisions, not replace professional financial advice.

---

## Business Value

The app could help an individual by:

- Showing where spending goes without manual sorting.
- Flagging subscriptions and recurring charges that might be forgotten.
- Giving a realistic next-month range to plan against.

These are expected benefits. No deployment has measured them, and this README does not present them as proven impact.

---

## Challenges and Learnings

### Challenges

- **Honest evaluation:** early numbers changed once the baselines and holdouts were set up properly. The README now reports only what the evaluation and tests show.
- **Calibration and drift:** the categorizer's confidence needed calibration before the fallback threshold meant anything. A drift check was added so that uploads from a different distribution are flagged.
- **Two evaluation numbers disagree:** the classifier's macro-F1 appears as 0.987 in one output and 0.952 in another, and the cause is not yet resolved.

### Key Learnings

- A simple baseline (majority class at 0.036) makes a strong model's result meaningful.
- Walk-forward backtests and calibrated intervals matter more than a single test score for forecasting.
- Secure defaults (owner-scoped queries, hashed refresh tokens, redacted LLM input) are easier to build early than to retrofit.
- Keep claims to what the evaluation shows: a README that overstates results costs more in an interview than a modest one.

---

## Future Improvements

- Collect more representative data, including real merchant labels with consent.
- Improve performance on the least-represented categories.
- Add automated model and data-drift monitoring beyond the upload-time check.
- Measure inference latency and test the live Ollama and Claude providers.
- Add per-transaction explanations for the categorizer, not only the anomaly model.
- Test the system with real users.
- Add recovery codes for two-factor sign-in and email delivery for password reset.

---

## Author

**[Your name]**

- [LinkedIn](YOUR_LINKEDIN_URL)
- [Portfolio](YOUR_PORTFOLIO_URL)
- [GitHub](https://github.com/prakul-pradyan)

---

## Licence

No licence file exists yet. Add a `LICENSE` file before publishing. MIT is a common choice for a portfolio project.

---

## Final Checklist

- [x] The project solves a clearly defined problem.
- [x] The README explains why ML is appropriate: categories and spending patterns are learnable from labelled examples.
- [x] Dataset source, size and licence status are stated.
- [x] Data-cleaning and leakage-prevention steps are explained.
- [x] A simple baseline is compared with the final model.
- [x] Metrics are appropriate for the problem: macro-F1 for multi-class, MASE and interval coverage for forecasts.
- [x] Results come from held-out or backtested data.
- [x] Error analysis and model limitations are included.
- [x] Screenshots are available.
- [ ] Installation and usage instructions have been tested end to end from a clean clone.
- [x] Dependencies and random seeds are documented (`RANDOM_STATE = 42`).
- [x] No datasets, API keys or model files are committed improperly.
- [ ] Claims about the live LLM providers are checked against a live run.
- [ ] Licence file added.
- [ ] Author details filled in.
- [ ] The categorization split (20% vs 30%) and the 0.952 vs 0.987 discrepancy are resolved.
