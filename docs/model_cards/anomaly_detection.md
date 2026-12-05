# Model card: Unusual transaction detection

## Summary
Ranks expenses by how isolated they are, using Isolation Forest on amount, date, and category features.
Each flagged transaction includes its top three SHAP feature contributions.

## Intended use
Surfacing expenses worth a second look. A flag is a ranking, not evidence of fraud or error.

## Model
- Isolation Forest, 100 trees, `contamination=0.05`, fixed random seed.
- Features: absolute amount, weekday, month, day of month, weekend flag, and encoded category.
- Explanations: SHAP `TreeExplainer` on the fitted forest, for up to 300 flagged rows.

## Evaluation
The sample's descriptions marked `UNUSUAL:` (10 rows) are the only ground truth available. Results:

| Metric | Value |
|---|---|
| Precision | 0.10 |
| Recall | 0.60 |
| PR-AUC | 0.237 |
| Random-baseline precision | 0.008 |

## Limitations
- Only 10 labels, so these estimates are noisy.
- **Precision is capped by design.** The contamination setting flags 5% of expenses regardless of the data.
  Lowering it raises precision and lowers recall.
- The labels are synthetic and do not represent real fraud, so the metrics say nothing about fraud detection.
- Large legitimate purchases can be flagged. In the sample run, a monthly rent payment was explained mainly by its amount, which is expected: the model has no notion of which expenses are recurring.
