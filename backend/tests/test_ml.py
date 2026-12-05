"""ML module tests: cleaning, forecasting, anomaly detection, classifier and the full pipeline."""
import numpy as np
import pandas as pd
import pytest

from app.ml.anomaly import detect_anomalies
from app.ml.categorizer import train_categorizer
from app.ml.forecasting import forecast_spending
from app.ml.pipeline import run_pipeline
from app.ml.preprocessing import daily_expense_series, parse_amount, preprocess
from app.ml.segmentation import segment_spending
from app.llm.providers import LocalProvider


@pytest.mark.parametrize("raw,expected", [
    ("1,200.50", 1200.5),
    ("$12", 12.0),
    ("(45.00)", -45.0),
    ("-3", -3.0),
    (7, 7.0),
    ("", None),
    ("abc", None),
    (None, None),
])
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


def test_preprocess_reports_what_it_dropped():
    raw = pd.DataFrame({
        "Date": ["2025-01-01", "2025-01-02", "not a date", "2025-01-04", "2025-01-04"],
        "Amount": ["$10", "abc", "5", "0", "0"],
        "Description": ["a", "b", "c", "d", "d"],
    })
    df, report = preprocess(raw)
    assert report.dropped_bad_amount == 1
    assert report.dropped_duplicates == 1  # the two '0' rows are identical, so one is removed as a duplicate
    assert report.dropped_zero == 1
    assert report.dropped_bad_date == 1
    assert len(df) == 1 and df["amount"].iloc[0] == 10.0


def test_forecast_backtest_and_intervals_on_seasonal_series():
    rng = np.random.RandomState(0)
    days = pd.date_range("2025-01-01", periods=400, freq="D")
    values = 100 + 20 * np.sin(2 * np.pi * np.arange(400) / 7) + rng.normal(0, 5, 400)
    daily = pd.Series(np.maximum(values, 1), index=days)

    fc = forecast_spending(daily)
    assert fc["available"] is True
    assert len(fc["forecast"]) == 30
    assert all(p["lower"] <= p["predicted"] <= p["upper"] for p in fc["forecast"])
    assert fc["best_model"] in fc["backtest"]["models"]
    # A weekly pattern should be beaten by a model that uses lags, not by a flat naive forecast.
    models = fc["backtest"]["models"]
    assert models[fc["best_model"]]["mase"] <= models["Naive (last value)"]["mase"]
    # Coverage is measured on held-out folds; it should be in the right neighbourhood of 90%.
    assert 0.5 <= fc["conformal"]["empirical_coverage"] <= 1.0


def test_forecast_refuses_short_history():
    daily = pd.Series(np.arange(30, dtype=float), index=pd.date_range("2025-01-01", periods=30))
    fc = forecast_spending(daily)
    assert fc["available"] is False and "backtest" in fc["reason"]


def test_anomaly_detection_flags_injected_outliers_and_explains_them():
    rng = np.random.RandomState(1)
    n = 400
    amounts = list(rng.uniform(10, 100, n))
    for i in (50, 150, 250, 350, 399):
        amounts[i] = 5000.0 + i  # obvious outliers
    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "amount": amounts,
        "description": ["x"] * n,
        "category": ["Shopping"] * n,
    })
    from app.ml.preprocessing import engineer_features
    df = engineer_features(df)
    res = detect_anomalies(df)
    assert res["available"]
    flagged_amounts = {f["amount"] for f in res["flagged"]}
    for i in (50, 150, 250, 350, 399):
        assert amounts[i] in flagged_amounts
    top = res["flagged"][0]
    assert top["explanation"] is not None and len(top["explanation"]["top_features"]) == 3


def test_categorizer_beats_majority_baseline_on_sample(sample_df):
    df, _ = preprocess(sample_df)
    bundle, metrics = train_categorizer(df)
    assert bundle is not None
    assert metrics["holdout_macro_f1"] > metrics["majority_baseline"]["macro_f1"] + 0.3
    assert metrics["best_model"] in metrics["model_comparison"]


def test_categorizer_skips_without_labels():
    df, _ = preprocess(pd.DataFrame({"date": ["2025-01-01"] * 3, "amount": [1, 2, 3], "description": ["a", "b", "c"]}))
    bundle, metrics = train_categorizer(df)
    assert bundle is None and "skipped" in metrics


def test_segmentation_needs_enough_months():
    df, _ = preprocess(pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=30, freq="D"),
        "amount": np.linspace(10, 50, 30),
        "description": ["x"] * 30,
    }))
    res = segment_spending(df)
    assert res["available"] is False


def test_daily_series_fills_zero_days():
    df, _ = preprocess(pd.DataFrame({
        "date": ["2025-01-01", "2025-01-04"], "amount": [10, 20], "description": ["a", "b"],
    }))
    s = daily_expense_series(df)
    assert len(s) == 4 and s.iloc[1] == 0.0 and s.sum() == 30.0


def test_pipeline_routes_unlabeled_rows_through_llm_and_classifier(sample_df):
    # Blank out the labels on 40% of rows: the hybrid router must label them without them being in the training data.
    rng = np.random.RandomState(3)
    df = sample_df.copy()
    blank = rng.rand(len(df)) < 0.4
    df.loc[blank, "category"] = np.nan
    out = run_pipeline(df, upload_id=0, user_id=0, provider=LocalProvider(), db=None)
    sources = out["results"]["categorization"]["source_counts"]
    assert sources.get("csv", 0) > 0
    assert sources.get("classifier", 0) + sources.get("local", 0) + sources.get("unresolved", 0) \
        + sources.get("classifier_low_confidence", 0) == int(blank.sum())
    assert out["results"]["prediction"]["available"] is True
    assert out["results"]["anomaly"]["available"] is True
