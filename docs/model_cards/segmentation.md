# Model card: Spending segmentation

## Summary
Groups months with similar spending patterns using K-Means on six monthly features: total spend, average
transaction, spending variance, transaction count, top-category share, and number of categories.

## Intended use
Describing how a user's months differ (for example, "high-spend months" versus "typical months").

## Model
- Features standardized with `StandardScaler`.
- K chosen from 2 to min(8, months − 1) by the highest silhouette score. `n_init=10`, fixed seed.
- Segment labels (High / Moderate / Low Spender) come from the segment's mean monthly spend against the
  25th and 75th percentiles of all months.
- Top categories for each segment are computed from the transactions in its months.
- 2-D view: PCA on the standardized features.

## Evaluation
No ground truth exists for segments, so the only quality measure is the silhouette score, shown for each upload
in the Segments tab. Silhouette scores near 0 mean clusters overlap. Treat them as a sanity check, not as
evidence that the segments are meaningful.

## Limitations
- Requires at least three months of expense data.
- With few months, one or two outlier months can define a segment.
- The segment labels describe the data relative to the user's own history, not relative to other people.
