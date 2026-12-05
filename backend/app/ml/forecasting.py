"""
Spending forecasts with honest evaluation.

Models: Linear Regression, Random Forest (both on calendar + lag features,
forecast recursively), ARIMA(2,1,2), and two naive baselines (last value and
seasonal-naive with a 7-day season).

Evaluation: walk-forward backtesting. Several forecast origins are rolled
forward through the history; each model is refit on data before the origin and
scored on the next HORIZON days. Errors are reported as MAE, RMSE and MASE
(MAE relative to an in-sample one-step naive forecast; < 1 beats naive).

Uncertainty: split-conformal prediction intervals built from the backtest
residuals. The reported coverage is measured leave-one-fold-out, so it is an
honest estimate of how often the interval contains the true value.
"""
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

LAGS = 7
HORIZON = 30
MIN_TRAIN = 60
MAX_FOLDS = 4
ALPHA = 0.10  # 90% nominal coverage
MODEL_NAMES = ["Naive (last value)", "Seasonal Naive (7d)", "Linear Regression", "Random Forest", "ARIMA(2,1,2)"]


def _features(day_index: int, date: pd.Timestamp, hist: np.ndarray) -> list[float]:
    return [
        float(day_index),
        float(date.weekday()),
        float(date.month),
        float(date.day),
        float(hist[-1]),
        float(hist[-LAGS]),
        float(hist[-LAGS:].mean()),
    ]


def _train_tree_models(values: np.ndarray, dates: pd.DatetimeIndex, end: int) -> dict:
    X, y = [], []
    for t in range(LAGS, end):
        X.append(_features(t, dates[t], values[:t]))
        y.append(values[t])
    X, y = np.array(X), np.array(y)
    lr = LinearRegression().fit(X, y)
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1).fit(X, y)
    return {"Linear Regression": lr, "Random Forest": rf}


def _recursive_forecast(model, values: np.ndarray, dates: pd.DatetimeIndex, origin: int, horizon: int) -> np.ndarray:
    hist = values[:origin].astype(float).copy()
    out = []
    for h in range(horizon):
        t = origin + h
        x = np.array([_features(t, dates[t], hist)])
        p = max(float(model.predict(x)[0]), 0.0)
        out.append(p)
        hist = np.append(hist, p)
    return np.array(out)


def _arima_forecast(values: np.ndarray, horizon: int) -> np.ndarray | None:
    try:
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ARIMA(values.astype(float), order=(2, 1, 2)).fit()
            fc = np.asarray(fitted.forecast(steps=horizon), dtype=float)
        return np.maximum(fc, 0.0)
    except Exception:
        return None


def _baseline_forecasts(values: np.ndarray, origin: int, horizon: int) -> dict[str, np.ndarray]:
    last = values[origin - 1]
    seasonal = np.array([values[origin - LAGS + (h % LAGS)] for h in range(horizon)])
    return {
        "Naive (last value)": np.full(horizon, last),
        "Seasonal Naive (7d)": seasonal,
    }


def _conformal_q(residuals: np.ndarray, alpha: float = ALPHA) -> float:
    """Finite-sample split-conformal quantile of absolute residuals."""
    n = len(residuals)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    s = np.sort(residuals)
    return float(s[min(k, n) - 1]) if k <= n else float(s[-1])


def forecast_spending(daily: pd.Series) -> dict:
    values = daily.to_numpy(dtype=float)
    dates = daily.index
    n = len(values)

    n_folds = min(MAX_FOLDS, (n - MIN_TRAIN) // HORIZON)
    if n_folds < 1:
        return {
            "available": False,
            "reason": f"Need at least {MIN_TRAIN + HORIZON} days of expense history for a backtest "
                      f"(found {n}).",
        }

    origins = [n - HORIZON * (n_folds - i) for i in range(n_folds)]
    full_dates = dates.append(pd.date_range(dates[-1] + timedelta(days=1), periods=HORIZON, freq="D"))

    # ---- Walk-forward backtest -------------------------------------------
    fold_preds: list[dict[str, np.ndarray]] = []
    fold_actuals: list[np.ndarray] = []
    for origin in origins:
        actual = values[origin:origin + HORIZON]
        preds = _baseline_forecasts(values, origin, HORIZON)
        trees = _train_tree_models(values, dates, origin)
        for name, model in trees.items():
            preds[name] = _recursive_forecast(model, values, full_dates, origin, HORIZON)
        arima = _arima_forecast(values[:origin], HORIZON)
        if arima is not None:
            preds["ARIMA(2,1,2)"] = arima
        fold_preds.append(preds)
        fold_actuals.append(actual)

    scale = float(np.mean(np.abs(np.diff(values[:origins[0]]))))
    scale = scale if scale > 0 else 1.0

    summary: dict[str, dict] = {}
    for name in MODEL_NAMES:
        if not all(name in fp for fp in fold_preds):
            continue
        maes, rmses = [], []
        for fp, act in zip(fold_preds, fold_actuals):
            err = act - fp[name]
            maes.append(float(np.mean(np.abs(err))))
            rmses.append(float(np.sqrt(np.mean(err ** 2))))
        mae = float(np.mean(maes))
        summary[name] = {
            "mae": round(mae, 2),
            "rmse": round(float(np.mean(rmses)), 2),
            "mase": round(mae / scale, 3),
        }

    best = min(summary, key=lambda k: summary[k]["mase"])

    # Residuals of the chosen model across all backtest folds.
    residuals = np.concatenate([np.abs(act - fp[best]) for fp, act in zip(fold_preds, fold_actuals)])
    q = _conformal_q(residuals)

    # Leave-one-fold-out coverage: calibrate on other folds, test on this one.
    coverages = []
    if n_folds > 1:
        for j in range(n_folds):
            others = np.concatenate([
                np.abs(fold_actuals[i] - fold_preds[i][best]) for i in range(n_folds) if i != j
            ])
            qj = _conformal_q(others)
            inside = np.abs(fold_actuals[j] - fold_preds[j][best]) <= qj
            coverages.append(float(inside.mean()))
    empirical_coverage = float(np.mean(coverages)) if coverages else None

    backtest_series = []
    for fi, (origin, fp, act) in enumerate(zip(origins, fold_preds, fold_actuals)):
        for h in range(HORIZON):
            backtest_series.append({
                "date": dates[origin + h].strftime("%Y-%m-%d"),
                "actual": round(float(act[h]), 2),
                "predicted": round(float(fp[best][h]), 2),
                "fold": fi + 1,
            })

    # ---- Final forecast from the whole history ----------------------------
    if best == "Naive (last value)":
        point = _baseline_forecasts(values, n, HORIZON)[best]
    elif best == "Seasonal Naive (7d)":
        point = _baseline_forecasts(values, n, HORIZON)[best]
    elif best == "ARIMA(2,1,2)":
        point = _arima_forecast(values, HORIZON)
        if point is None:  # should not happen, since it ran in the backtest
            point = _baseline_forecasts(values, n, HORIZON)["Seasonal Naive (7d)"]
    else:
        model = _train_tree_models(values, dates, n)[best]
        point = _recursive_forecast(model, values, full_dates, n, HORIZON)

    future_dates = full_dates[n:]
    forecast = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "predicted": round(float(p), 2),
            "lower": round(max(float(p) - q, 0.0), 2) if np.isfinite(q) else round(float(p), 2),
            "upper": round(float(p) + q, 2) if np.isfinite(q) else round(float(p), 2),
        }
        for d, p in zip(future_dates, point)
    ]

    return {
        "available": True,
        "horizon_days": HORIZON,
        "history_days": n,
        "backtest": {
            "folds": n_folds,
            "origins": [dates[o].strftime("%Y-%m-%d") for o in origins],
            "models": summary,
            "scale_mae_naive": round(scale, 2),
        },
        "best_model": best,
        "conformal": {
            "alpha": ALPHA,
            "nominal_coverage": 1 - ALPHA,
            "empirical_coverage": round(empirical_coverage, 3) if empirical_coverage is not None else None,
            "interval_halfwidth": round(q, 2) if np.isfinite(q) else None,
            "calibration_residuals": int(len(residuals)),
        },
        "forecast": forecast,
        "backtest_series": backtest_series,
        "total_predicted_30d": round(float(point.sum()), 2),
        "avg_predicted_daily": round(float(point.mean()), 2),
    }
