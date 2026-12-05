# Personal Finance Analyzer and Expense Predictor

> **One-line summary:** Analysed **1,200 synthetic bank transactions** (April 2025 to April 2026) using **Python (scikit-learn, XGBoost, SHAP, MLflow), FastAPI and React** to categorise spending, forecast next-month outflow with measured 90% intervals, and flag unusual charges, then tested the pipeline end to end.

![Dashboard preview](docs/screenshots/dashboard.png)

## Live Project

- **Live demo:** not hosted. Run it locally with the steps below.
- **Screenshots:** [dashboard](docs/screenshots/dashboard.png), [analysis overview](docs/screenshots/analysis-overview.png), [assistant](docs/screenshots/analysis-assistant.png), [mobile sign-in](docs/screenshots/login-mobile.png)
- **Evaluation report:** [docs/evaluation_report.md](docs/evaluation_report.md)
- **Model cards:** [docs/model_cards/](docs/model_cards/)
- **Dataset:** [data/sample_transactions.csv](data/sample_transactions.csv) (synthetic, included)

> The sample data is synthetic, so the numbers below show the pipeline works as designed. They are not evidence of accuracy on real bank data.

## Business Problem

**Individuals with several bank accounts or cards** often cannot see where their money goes each month. Subscriptions
renew unnoticed, one-off charges look like routine spending, and it is hard to tell whether this month is on track.

This project answers the following questions:

1. **Where does my money go?** Which categories and merchants account for most spending?
2. **What is recurring?** Which charges repeat on a predictable cadence, and what do they cost per month?
3. **What looks unusual?** Which transactions deviate from my normal pattern and deserve a second look?
4. **Where am I heading?** What will next month's outflow probably be, and how far could it vary?

**Primary stakeholder:** an individual reviewing their own transactions.

**Decision supported:** which subscriptions to cancel, which charges to query with the bank, and whether to slow
spending in a category before the month ends.

## Executive Summary

On the synthetic sample, the categorizer reaches a macro-F1 of **0.983** on a 30% holdout, compared with **0.036** for
a majority-class guess. Groceries is the largest category, and the 90% forecast intervals cover **88.3%** of
held-out outcomes, close to the target. The anomaly detector is the weak point: it flags 60 transactions, and only 1 in
10 of those matches a labelled anomaly (precision 0.10, recall 0.60). The app shows its confidence, so a flagged item
is a prompt to check, not a verdict. The next step is to tune the detector on real labelled data.

> Results come from synthetic data with rules written after reading the sample's merchant names. Treat them as a
> check that the pipeline works, not as a measure of real-world performance.

## My Contribution

I designed and built the whole system:

- Defined the analysis questions and the evaluation plan, including baselines, holdouts and walk-forward backtests.
- Built the ML pipeline: a hybrid categorizer (text classifier plus rules and an LLM fallback), a calibrated forecast,
  an explained anomaly detector, segmentation, recurring-payment detection, and a drift check against a reference sample.
- Wrote a FastAPI backend with cookie-based sessions, refresh-token rotation, optional two-factor sign-in, password
  reset, per-user data isolation, budgets, CSV and PDF exports, and an audit log.
- Built a React and TypeScript frontend with overview, forecast, anomaly, segment, transaction and assistant views.
- Wrote 105 automated backend tests and a browser test that drives the real UI, and documented security, model and
  evaluation choices.

> Part of this work was built with AI coding assistance. The design, the choices and the checks described in
> `docs/` are the author's, and every result in this README comes from code in this repository.

## Dataset

| Item | Description |
|---|---|
| Source | Generated synthetic data, included in the repository ([`data/sample_transactions.csv`](data/sample_transactions.csv)) |
| Period | 2025-04-07 to 2026-04-02 |
| Size | 1,200 rows and 4 columns (1,188 expenses, 10 labelled anomalies) |
| Granularity | One row per transaction |
| Key fields | `date`, `amount`, `category`, `description` (other column names are mapped in the upload form) |
| Data status | Synthetic. Contains no real person's data and no account numbers |

**Data ethics and confidentiality:** the sample is synthetic. Uploads are stored only for the signed-in owner, and
runtime data (databases, uploads, model files, MLflow runs) is excluded from git.

## Tools and Skills

| Area | Tools used |
|---|---|
| Data preparation | Python (pandas), column aliasing, amount parsing (`$1,200.50`, `(45.00)`) |
| Analysis and ML | scikit-learn (Logistic Regression, Random Forest, Isolation Forest, K-Means), XGBoost, SHAP, statsmodels (ARIMA) |
| Evaluation | Walk-forward backtesting, macro-F1, MASE, PR-AUC, expected calibration error, PSI drift |
| LLM layer | Provider interface with a local rules engine, Ollama (free local model), and Claude (optional, needs your own key) |
| Backend | FastAPI, SQLAlchemy, Pydantic, PyJWT, pyotp (TOTP), reportlab (PDF) |
| Frontend | React 18, TypeScript, Vite, Recharts |
| Tracking and testing | MLflow (runs and model registry), pytest, Playwright (browser test) |
| Deployment | Docker Compose (API, web, PostgreSQL) |

## Methodology

1. **Business understanding:** turned the questions above into measurable outputs and baselines.
2. **Data inspection:** checked column types, date range, amount signs and category labels.
3. **Data cleaning:** parsed currency formats and bracketed negatives, mapped column aliases, and rejected files with
   missing required columns, too many rows, or unreadable content.
4. **Validation:** used a 30% holdout for categorization, walk-forward backtests (4 folds) for forecasting, and
   labelled anomalies for detection. Every model is compared with a naive baseline.
5. **Analysis:** trained and compared the candidate models, chose each by its validation metric, and calibrated the
   categorizer's probabilities.
6. **Visualisation:** organised the dashboard around the decisions above rather than showing every metric.
7. **Recommendations:** stated where each model is weak and what to measure next (see Recommendations below).

## Data Cleaning and Validation

| Issue identified | Rule or action | Validation performed |
|---|---|---|
| Currency and bracket formats | `$1,200.50` parsed as 1200.50; `(45.00)` as -45.00 | Unit tests on the parser |
| Column names differ between banks | Alias table for date, amount, description and category; manual mapping in the upload form for the rest | Upload tests for mapped and unmapped columns |
| Missing required columns | Rejected with a message listing the missing columns | Upload API tests |
| Oversized or invalid files | Size and row limits, CSV-only | Upload API tests |
| Spending amounts shift from the reference | PSI on log amounts against a 1,188-row reference, with a warning when it is significant | Drift tests |

**Quality checks:**

- Upload, results and exports are scoped to the signed-in owner, and the API tests cover cross-user access.
- Budget category matching is case-insensitive and does not treat `%` or `_` as wildcards.

## KPI Definitions

| KPI | Definition | Why it matters |
|---|---|---|
| Macro-F1 (categorization) | Mean of per-category F1 scores on the holdout | Rare categories count as much as common ones |
| MASE (forecast) | Forecast MAE divided by the MAE of a naive last-value forecast | Below 1 means it beats the naive baseline |
| Interval coverage | Share of held-out outcomes inside the 90% interval | Shows whether the stated uncertainty is honest |
| Precision / recall (anomalies) | Against the 10 labelled unusual transactions | Precision shows how many flags are real |
| PSI (drift) | Population stability index of log amounts versus reference | Flags when current spending looks different from the reference |

## Key Insights

### 1. Groceries is the largest category, and Dining is a large second

On the sample, the chat assistant's spend tools report 145,047.88 across 1,188 expenses. Dining alone accounts for
14,130.31 over 294 transactions.

- **Finding:** Groceries is the largest category, and Dining is the one with the most transactions in the answers above.
- **Evidence:** `get_summary` and `get_spend_by_category` answers in [evals/results.json](evals/results.json).
- **Business meaning:** these two categories are where a budget cap would save the most money.

### 2. The anomaly detector over-flags

It flags 60 transactions. Of the 10 labelled unusual ones, 6 are caught, so recall is 0.60 but precision is 0.10.
A random flag would be right about 0.8% of the time, so the model is better than chance, but it is far from precise.

- **Finding:** the detector is useful as a short list to review, not as a verdict.
- **Evidence:** PR-AUC 0.237, against a random-baseline precision of 0.0084.
- **Business meaning:** the app shows each flag with its feature-level explanation so the user can judge it.

### 3. Forecasts beat the naive baseline, and the interval is close to its stated level

The selected Linear Regression model has a MASE of 0.581, against 0.737 for the last-value baseline. Its 90%
intervals cover 88.3% of held-out outcomes.

- **Finding:** the forecast is better than the naive guess, and its stated uncertainty is roughly honest.
- **Evidence:** walk-forward backtest over 4 folds; see [docs/evaluation_report.md](docs/evaluation_report.md).
- **Business meaning:** a next-month range is more useful than a single number, and the range is trustworthy here.

## Recommendations

| Priority | Recommendation | Evidence | Expected outcome | Success metric |
|---|---|---|---|---|
| High | Measure the anomaly detector on real labelled transactions before relying on its flags | Precision 0.10 on 10 labels | Fewer false alarms | Precision and recall on a larger labelled set |
| High | Replace the rules-based categorizer fallback with a model trained on real merchant labels | Rules macro-F1 0.79 on a sample written with the rules in mind | Better results on unseen merchants | Macro-F1 on a holdout of real merchants |
| Medium | Re-run the drift check on each new upload and act on significant shifts | PSI reference built from the sample | Early warning when spending patterns change | Share of uploads with a significant drift flag |

**Recommended next experiment:** run the Ollama provider on a machine with the model installed, and compare its
categorizations with the rules engine on the same holdout. Success means higher macro-F1 without more unknown categories.

## Dashboard Design

The analysis page is designed for an individual to:

- See spending totals, monthly budget status, recurring payments and a data-quality check on the **Overview** tab.
- Read the next-month range on the **Forecast** tab.
- Review flagged transactions and their explanations on the **Anomalies** tab.
- Compare spending patterns on the **Segments** tab and browse every row on **Transactions**.
- Ask questions of the data on the **Assistant** tab, which answers only with figures from its typed tools.

![Analysis overview](docs/screenshots/analysis-overview.png)

## Repository Structure

```text
Finance-Analyzer/
├── README.md
├── backend/
│   ├── app/
│   │   ├── api/            auth, uploads, budgets, exports, admin
│   │   ├── core/           config, database, security, PII redaction, rate limits
│   │   ├── ml/             preprocessing, categorizer, forecasting, anomaly, segmentation,
│   │   │                   recurring, drift, calibration, pipeline, tracking (MLflow)
│   │   └── llm/            providers (local, Ollama, Claude), hybrid categorization, tools, insights
│   ├── tests/              pytest suite, plus a browser test
│   └── requirements.txt
├── frontend/
│   └── src/                React app: pages, components (one per tab), API client
├── scripts/                run_evals.py, seed_demo.py, check_ollama.py, build_drift_reference.py
├── evals/results.json      machine-readable evaluation output
├── docs/                   evaluation_report.md, security.md, decisions.md, model_cards/, screenshots/
└── data/sample_transactions.csv
```

## How to Reproduce the Analysis

### Prerequisites

- Python 3.11 and Node 22
- Optional: Docker, for the Compose setup
- Optional: [Ollama](https://ollama.com) for a free local language model

### Setup

```bash
git clone https://github.com/prakul-pradyan/Finance-Analyzer.git
cd Finance-Analyzer
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
uvicorn app.main:app --reload --port 8000
```

In a second terminal, start the frontend:

```bash
cd frontend
npm install
npm run dev        # open http://localhost:5173
```

Sign up, then upload `data/sample_transactions.csv`.

Run the tests and the evaluation:

```bash
cd backend && pytest -q                       # 105 pass; 1 is skipped unless E2E_BASE_URL is set
python scripts/run_evals.py                   # from the project root: rewrites evals/results.json and the evaluation report
```

**Configuration:** copy `.env.example` to `.env` for local settings. Never commit `.env`, keys or passwords. The app
runs with no API key. Set `LLM_PROVIDER=ollama` to use a local model, or `ANTHROPIC_API_KEY` to use Claude.

## Assumptions and Limitations

- The sample is synthetic, so the models have only been checked on data generated to look like bank statements.
- The categorization rules were written after reading the sample's merchant names, so their score is optimistic.
- There are only 10 labelled anomalies, so precision and recall are noisy.
- The Ollama provider and the Claude provider have **not been run against a live model** in this project. Both are
  covered by unit tests with a fake server or client only.
- Password-reset links are written to the server log, because there is no email service. Two-factor has no recovery
  codes yet.
- The rate limiter is in memory and per process. Background analysis runs in-process rather than on a job queue.
- The browser test passes locally, but it runs only when `E2E_BASE_URL` is set.

## Future Improvements

- Add retrieval over the user's own transactions so the assistant can answer from more than fixed tools.
- Replace the in-memory rate limiter and background tasks with Redis and a job queue.
- Run the evaluation against a real, labelled and consented transaction dataset.
- Add recovery codes for two-factor, and email delivery for password reset.

## What I Learned

This project strengthened my ability to build an end-to-end ML system, with baselines, backtests, calibration and
experiment tracking, and to wrap it in a secured web app. It also taught me how easily a result can look better than
it is. The main challenge was keeping the claims honest: several numbers changed once I measured them properly, and the
README now reports only what the repository's own evaluation and tests show.

## Contact

Add your name, LinkedIn and portfolio links here before sharing.

---

### Final Checklist Before Publishing

- [x] The title and first paragraph explain the project's value clearly.
- [x] Every number is traceable to `evals/results.json`, `docs/evaluation_report.md` or the test suite.
- [ ] The Ollama and Claude providers have been run against live models.
- [x] The repository contains no real data, keys or personal information.
- [x] KPI definitions match the code.
- [ ] Contact details have been added.
