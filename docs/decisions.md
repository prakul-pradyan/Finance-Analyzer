# Design decisions

Short records of the choices that shaped this project, and the alternatives I rejected.

## 1. Build auth ourselves instead of using a hosted provider
**Chose:** scrypt, JWT cookies, and refresh rotation in FastAPI.
**Why:** The point of the project is to show how the mechanisms work. A hosted service (Supabase, Clerk)
would be faster and safer for a real product, and is the right call for one. This is a portfolio project.
**Trade-off:** Mistakes are my responsibility. The security notes list the known gaps.

## 2. SQLite by default, PostgreSQL in Docker
**Chose:** SQLAlchemy models that run on both. SQLite for zero-setup local work, Postgres in Compose.
**Why:** The same code path is exercised by the tests (SQLite) and by the deployment (Postgres). The
Postgres driver is listed but was not run in this environment.

## 3. Analysis in a background task, not a job queue
**Chose:** FastAPI `BackgroundTasks` with a status field and client polling.
**Rejected:** Celery or RQ with Redis.
**Why:** One process is enough for the expected load, and it avoids running extra services. The status
model is the same one a queue would use, so the swap is mechanical. Listed under known limitations.

## 4. Conformal intervals instead of a fixed ±10% band
**Chose:** Split-conformal quantiles of backtest residuals, with leave-one-fold-out coverage.
**Why:** A fixed band is a guess and is not calibrated. Conformal intervals have a finite-sample coverage
guarantee under exchangeability. That assumption is weak for time series, so the coverage is also measured
on held-out folds, and the result (88.3% vs 90% nominal) is reported as-is.

## 5. Walk-forward backtest instead of one 80/20 split
**Chose:** Up to four forecast origins, each refit on earlier data, and scored on the next 30 days.
**Why:** One split gives one noisy estimate. Several origins give a distribution of errors and let the
interval calibration use real residuals.

## 6. Model selection on macro-F1
**Chose:** macro-F1 on a stratified hold-out.
**Why:** Categories are imbalanced. Accuracy rewards predicting the common ones. Macro-F1 weights every
category equally.

## 7. Hybrid categorization with a confidence threshold
**Chose:** Classifier first. Below 0.6 probability, route to the LLM provider. Cache by normalized,
redacted description. Batch 20 per call.
**Rejected:** LLM for every row (cost and latency), and classifier alone (weak on unseen merchant strings).
**Why:** The eval shows the classifier alone reaches macro-F1 0.953 and hybrid reaches 0.987 on the
synthetic sample. Cost scales with the uncertain fraction, not with the whole upload.

## 8. Tools, not SQL, for the assistant
**Chose:** Seven typed functions over one upload, each returning computed facts.
**Rejected:** Letting the model write SQL.
**Why:** SQL generation is a larger attack surface, and it needs its own sandbox to be safe. Typed tools
also make answers checkable. The eval compares answers against independently computed ground truth.

## 9. Facts first, prose second
**Chose:** The ML pipeline computes every number. The LLM receives facts and writes prose. A checker flags
any number in the prose that does not appear in the facts.
**Why:** Language models are unreliable at arithmetic. Making the model's job phrasing only makes errors
visible.

## 10. A free local provider as the default
**Chose:** Keyword rules, regex routing, and templates run by default. Claude is optional and used only when a key is set.
**Why:** The project has to run for anyone who clones it, with no paid services. The provider interface means
the Claude path can be switched on without changing any other code.
**Trade-off:** The local provider is much less capable on free-form questions, and the eval says so.

## 11. Anomaly flags are a ranking, not a verdict
**Chose:** Isolation Forest with a fixed contamination rate, with SHAP explanations.
**Why:** No labels exist for real fraud, and the contamination rate is a fixed quantile. The UI says
"unusual," not "fraud," for that reason.

## 12. Models trained per upload, tracked in MLflow
**Chose:** Each upload trains its own classifier and saves it under a per-upload name. Each run is logged to MLflow.
**Rejected:** One global `.pkl` file overwritten on every run (v1).
**Why:** Overwriting caused a race between concurrent uploads and made past results unreproducible.

## 13. Fail closed on ownership
**Chose:** Foreign IDs return 404, the same as missing IDs.
**Why:** A 403 tells the caller the ID exists. Returning 404 for both prevents enumeration.
