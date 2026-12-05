# Model card: Daily spending forecast with prediction intervals

## Summary
Forecasts the next 30 days of total expense per day and gives a 90% interval for each day.

## Intended use
Rough budgeting guidance on a user's own history. Not a financial plan, and not reliable for
irregular large expenses.

## Models
- Naive (last value) and Seasonal Naive (7-day season): baselines.
- Linear Regression and Random Forest on calendar features plus lag features (lag-1, lag-7, 7-day mean). Forecast recursively.
- ARIMA(2,1,2) from statsmodels.

## Selection and evaluation
- **Walk-forward backtest**: up to 4 forecast origins, 30-day horizon. Each model is refit using only data before the origin.
- Metrics: MAE, RMSE, and MASE (MAE divided by the in-sample one-step naive MAE). Below 1 beats naive.
- The model with the lowest mean MASE is selected and refit on the full history.

Results on the synthetic sample:

| Model | MAE | MASE |
|---|---|---|
| Linear Regression | 230.67 | 0.581 |
| ARIMA(2,1,2) | 239.46 | 0.603 |
| Random Forest | 246.27 | 0.620 |
| Seasonal Naive (7d) | 263.87 | 0.664 |
| Naive (last value) | 292.67 | 0.737 |

## Uncertainty
Split-conformal intervals. The half-width is the finite-sample-corrected 90% quantile of absolute backtest
residuals. Coverage is measured leave-one-fold-out: on the sample it is **88.3%** against a 90% target.

## Limitations
- Only about a year of data in the sample. Seasonality beyond weekly is not modelled.
- The interval is a constant width. It does not widen with the horizon, so it is too narrow for day 30 in
  a regime change.
- Forecasts are of total spending, not per category.
- Tree models cannot extrapolate beyond the range of the training features, which is why lag features are used.
