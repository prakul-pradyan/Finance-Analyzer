# Evaluation report

_Generated 2026-12-06 04:07 by `scripts/run_evals.py`. Dataset: `data/sample_transactions.csv` (synthetic, 1,200 rows). Results on synthetic data show that the pipeline behaves as designed; they are not a claim about real-world accuracy._

## 1. Categorization (held-out 30% of labels)

Holdout rows: 376. Majority-class baseline macro-F1: **0.0358**. Keyword rules alone: macro-F1 **0.7917**, coverage 78%.

| Configuration | Accuracy | Macro-F1 | Rows sent to LLM/rules | Sources |
|---|---|---|---|---|
| classifier only | 0.9707 | 0.9521 | 0 | classifier: 376 |
| hybrid (threshold 0.4) | 0.9734 | 0.9557 | 3 | classifier: 372, local: 3, classifier_low_confidence: 1 |
| hybrid (threshold 0.6) | 0.9814 | 0.9833 | 12 | classifier: 357, local: 12, classifier_low_confidence: 7 |
| hybrid (threshold 0.8) | 0.9867 | 0.9884 | 27 | classifier: 341, local: 27, classifier_low_confidence: 8 |
| LLM/rules only | 0.9814 | 0.9727 | 292 | local: 292, classifier_low_confidence: 84 |

Selected classifier: **Random Forest** (by holdout macro-F1).

> Caveat: the keyword rules were written after reading the sample's merchant names, so their score is optimistic. Treat the 'LLM/rules only' row as an upper bound for rules on unseen merchants.

## 2. Anomaly detection (against `UNUSUAL:` labels)

> Caveat: only 10 labeled anomalies, so precision and recall are noisy. Precision is capped by design: the contamination setting flags 5% of rows whatever the data looks like.

| Metric | Value |
|---|---|
| Expense rows | 1188 |
| Labeled anomalies | 10 |
| Flagged | 60 |
| Precision | 0.1 |
| Recall | 0.6 |
| PR-AUC | 0.2372 |
| Random-baseline precision | 0.0084 |

## 3. Forecasting (walk-forward backtest)

| Model | MAE | RMSE | MASE (<1 beats naive) |
|---|---|---|---|
| Linear Regression | 230.67 | 346.79 | 0.581 |
| ARIMA(2,1,2) | 239.46 | 356.55 | 0.603 |
| Random Forest | 246.27 | 352.12 | 0.62 |
| Seasonal Naive (7d) | 263.87 | 391.3 | 0.664 |
| Naive (last value) | 292.67 | 393.83 | 0.737 |

Folds: 4. Selected: **Linear Regression**. Interval nominal coverage 90%, measured leave-one-fold-out coverage **88.3%**, half-width about 413.78 per day.

## 4. Chat assistant (local provider)

Tool selection accuracy: **100%**. Answer correctness vs independently computed ground truth: **100%**.

| Question | Expected tool | Selected | Correct answer |
|---|---|---|---|
| What is my total spending? | get_summary | get_summary | yes |
| How much did I spend on Dining? | get_spend_by_category | get_spend_by_category | yes |
| Show my spending by month | get_monthly_totals | get_monthly_totals | yes |
| Which transactions look unusual? | list_anomalies | list_anomalies | yes |
| Forecast my spending for the next month | get_forecast | get_forecast | yes |
| Find transactions for Netflix | search_transactions | search_transactions | yes |

> Caveat: six hand-written questions, matched by the local router's patterns. This checks the router and the tool outputs, not open-ended language understanding. The Claude provider is what handles free-form phrasing.

## 5. Not evaluated here

- The Claude provider (Haiku for categorization, Sonnet for chat and insights). It needs a paid API key, so its accuracy and cost are not reported. The code path is covered by unit tests against a fake client.
- Performance on real bank exports, which have messier merchant strings than this synthetic sample.
