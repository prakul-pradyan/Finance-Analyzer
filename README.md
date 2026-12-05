# Finance Analyzer v2

A full-stack personal-finance analyzer. Upload a bank CSV and get categorised spending, a forecast with
calibrated prediction intervals, explained anomaly flags, spending segments, an assistant that answers
questions from your data, and written insights. Accounts are private, and every LLM call is PII-redacted and logged.

Everything runs on free tools. The LLM features use a local provider by default, and a Claude provider is
included but only activates if you supply your own `ANTHROPIC_API_KEY`.

## What it does

| Area | Implementation |
|---|---|
| Categorization | TF-IDF text model (Logistic Regression / Random Forest / XGBoost, chosen by macro-F1), with low-confidence rows routed to an LLM provider. Cached and batched. |
| Forecasting | Walk-forward backtest of 5 models. Split-conformal 90% intervals with measured coverage. |
| Anomalies | Isolation Forest, with per-transaction SHAP explanations. |
| Segments | K-Means on monthly profiles, with K chosen by silhouette score. |
| Assistant | Chat with 7 typed tools. Local regex router, or Claude tool use. |
| Insights | Bullets generated from computed facts, checked for ungrounded numbers. |
| Experiment tracking | Every analysis is logged as an MLflow run with params, metrics, and the full result. |
| Evaluation | `scripts/run_evals.py` writes `docs/evaluation_report.md`. |

## Security

- **Authentication:** email and password. Passwords are hashed with scrypt, with a per-user salt.
- **Sessions:** short-lived JWT access cookies (httpOnly, SameSite=Lax) plus refresh cookies. Refresh tokens
  rotate on every use and are stored only as SHA-256 hashes. Reusing an old refresh token revokes all of that
  user's sessions.
- **Authorization:** every query is scoped to the signed-in user. Another user's upload returns 404, the same
  as a missing one, so IDs cannot be probed. Admin routes require the `admin` role, which is granted only to
  emails listed in `ADMIN_EMAILS`.
- **Input limits:** file-size, row-count, column, and amount validation. Chat input is capped at 500 characters.
- **Rate limiting:** on login and registration, uploads, and chat.
- **Headers:** CORS is an explicit allow-list (no wildcard with credentials). API responses send `no-store`, a
  restrictive CSP, `nosniff`, `X-Frame-Options: DENY`, and `no-referrer`.
- **LLM data handling:** descriptions are redacted for emails, phones, card and account numbers, and IBANs before
  any provider call. Insight facts exclude raw rows. The chat assistant cannot write SQL.
- **Audit log:** registration, login (and failures), refresh-token reuse, uploads, and deletes are recorded
  with IP and user.

See [docs/security.md](docs/security.md) for the threat model and what this does not cover.

## Quick start (local, no Docker, no API key)

Requirements: Python 3.11 and Node 22.

```bash
# 1. Backend
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export ADMIN_EMAILS="you@example.com"                  # optional: gives this account the admin role
uvicorn app.main:app --reload --port 8000

# 2. Frontend (new terminal)
cd frontend
npm install
npm run dev                                             # http://localhost:5173
```

Sign up at http://localhost:5173, then upload `data/sample_transactions.csv`.

**Optional, demo account:** `DEMO_PASSWORD=<10+ chars> python scripts/seed_demo.py` (run from the project root)
creates `demo@example.com` with the sample already analysed.

**MLflow UI:** `mlflow ui --backend-store-uri sqlite:///data/mlflow.db` from the project root.

## Running the tests and evaluations

```bash
cd backend && pytest -q                 # 53 tests: auth, isolation, uploads, ML, LLM layer
python scripts/run_evals.py              # from the project root: writes evals/results.json and docs/evaluation_report.md
```

## Docker

```bash
export JWT_SECRET="..."                 # required
docker compose up --build                # Postgres + API + web, at http://localhost:8080
```

For real deployment, set `COOKIE_SECURE=true` and serve over HTTPS.

## Enabling the Claude provider

Set `ANTHROPIC_API_KEY` and, optionally, `LLM_PROVIDER=claude` (or leave it `auto`). Haiku 5.5 handles
categorization and Sonnet 5.5 handles chat and insights. The app falls back to the local provider if a
call fails. The Claude path is covered by unit tests against a fake client, but it has **not been run
against the live API** in this project.

## Results on the synthetic sample

Full numbers and caveats are in [docs/evaluation_report.md](docs/evaluation_report.md). Summary:

| Task | Metric | Result |
|---|---|---|
| Categorization (30% holdout) | macro-F1: majority baseline / classifier / hybrid | 0.036 / 0.953 / 0.987 |
| Forecast | MASE of selected model (Linear Regression) vs last-value naive (0.737) | 0.581 |
| Forecast intervals | 90% nominal, measured leave-one-fold-out | 88.3% |
| Anomalies (10 labeled) | precision / recall / PR-AUC | 0.10 / 0.60 / 0.237 |
| Chat (6 questions) | answers correct vs independent ground truth | 100% (local router) |

The sample is synthetic, so these numbers show the pipeline works as designed. They are not evidence of
real-world accuracy.

## Architecture

```
frontend (React + TS, Vite, Recharts)
        │  httpOnly cookies, same-origin /api
        ▼
backend (FastAPI)
  ├─ api/        auth · uploads · admin · deps (ownership, audit)
  ├─ core/       config · db (SQLAlchemy) · security · pii · ratelimit
  ├─ ml/         preprocessing · categorizer · forecasting · anomaly · segmentation · pipeline · tracking (MLflow)
  └─ llm/        providers (local | claude) · categorize (hybrid routing) · tools · insights
        │
        ▼
  SQLite (default) or PostgreSQL · MLflow tracking store
```

Analysis runs as a FastAPI background task with its own database session. The frontend polls status until
it completes.

## Project layout

```
backend/app/        application code (see architecture above)
backend/tests/      pytest suite (auth/isolation, upload API, ML, LLM layer)
frontend/src/       React app: pages/, components/ (one per analysis tab), api.ts, auth.tsx
scripts/            run_evals.py, seed_demo.py
evals/results.json  machine-readable evaluation output
docs/               evaluation_report.md, security.md, decisions.md, model_cards/
data/               sample_transactions.csv (synthetic). Runtime data is gitignored.
```

## Changes from v1

The ML algorithms are the same families as v1 (Logistic Regression, Random Forest, XGBoost, Linear Regression,
ARIMA, Isolation Forest, K-Means). The following changed on purpose:

- **Model selection** uses macro-F1 instead of accuracy.
- **Forecasting** uses walk-forward backtesting, lag features, and a naive baseline. v1 used one 80/20 split.
- **Intervals** are conformal and measured. v1 used a fixed ±10%.
- **Placeholders are gone.** v1 hardcoded "General Expenses" and "Housing, Utilities, Food" as results.
- **Amounts are parsed** (`$1,200.50`, `(45.00)` as negative). v1 could fail on these.
- **Models are per upload.** v1 overwrote one global `.pkl` file on every run.
- **Auth, isolation, and data protection** were not present in v1.

See [docs/decisions.md](docs/decisions.md) for the reasoning behind these and other choices.

## Known limitations

- Analysis runs in-process as a background task. A production system would use a proper job queue (Celery or RQ).
- The rate limiter is in-memory and per process. Multiple API instances would need a shared store such as Redis.
- Refresh-token reuse detection and login throttling are implemented, but the app has no email verification or password reset.
- The Streamlit dashboard from v1 is not included.
- The Claude provider has not been exercised against the live API.
- The frontend has been type-checked and built, but I have not clicked through it in a browser.
- The categorization evaluation uses rules written after reading the sample merchants, so that score is optimistic.
