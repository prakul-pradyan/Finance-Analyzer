# Model card: Transaction categorizer (classifier + hybrid LLM routing)

## Summary
Assigns a spending category to each transaction. A TF-IDF text model plus date and amount features is
trained on the user's own labeled rows. Rows the classifier is unsure about go to an LLM provider (Claude
Haiku 5.5 when configured, otherwise free keyword rules).

## Intended use
Personal expense analysis on the user's own bank export. Not for credit decisions, fraud decisions, or
any decision about a person other than the account holder.

## Model and selection
- Candidates: Logistic Regression, Random Forest (up to 5,000 labeled rows), XGBoost.
- Selection: highest **macro-F1** on a stratified 20% hold-out. Accuracy was not used, because a model can
  score well on accuracy while ignoring rare categories.
- Features: TF-IDF (1–2 grams, up to 1,000 terms, English stop words) on the description, plus absolute
  amount, weekday, month, weekend flag, and day of month.
- Routing: a prediction is kept when its probability is at least `LLM_CONFIDENCE_THRESHOLD` (default 0.6).
  Otherwise the row goes to the LLM provider. Results are cached by a hash of the redacted, normalized description.

## Evaluation
Held-out 30% of labels on the synthetic sample (`scripts/run_evals.py`, see `docs/evaluation_report.md`):

| Configuration | Accuracy | Macro-F1 |
|---|---|---|
| Majority-class baseline | – | 0.036 |
| Classifier only | 0.968 | 0.953 |
| Hybrid, threshold 0.6 | 0.984 | 0.987 |

## Limitations
- The sample data is synthetic and its merchants are repetitive, so these numbers are optimistic for real
  bank exports, which have messier strings.
- Keyword rules were written after reading the sample merchants, so their score is optimistic too.
- Predictions on the training rows are in-sample. Only the hold-out numbers above are meaningful.
- Categories outside the fixed list are never produced by the LLM; a user's own CSV labels are kept as-is.

## Privacy
Descriptions are PII-redacted (emails, phone numbers, card and account numbers, IBANs) before any LLM call.
