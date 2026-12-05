"""Tests for calibration, recurring payment detection and drift monitoring."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.ml.calibration import expected_calibration_error
from app.ml.categorizer import train_categorizer
from app.ml.drift import build_reference, check_drift, load_reference, psi
from app.ml.preprocessing import preprocess
from app.ml.recurring import detect_recurring, merchant_key

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "sample_transactions.csv"


@pytest.fixture(scope="module")
def sample_clean():
    df, _ = preprocess(pd.read_csv(SAMPLE))
    return df


# ---- calibration -------------------------------------------------------------------

def test_ece_is_zero_for_a_perfectly_calibrated_set():
    conf = np.full(1000, 0.8)
    correct = np.zeros(1000)
    correct[:800] = 1  # exactly 80% correct at 0.8 confidence
    assert expected_calibration_error(conf, correct) == pytest.approx(0.0, abs=1e-9)


def test_ece_is_large_for_overconfident_wrong_predictions():
    conf = np.full(100, 0.99)
    correct = np.zeros(100)
    assert expected_calibration_error(conf, correct) > 0.9


def test_ece_handles_empty_input():
    assert expected_calibration_error([], []) == 0.0


def test_categorizer_reports_calibration_and_keeps_it_only_if_it_helps(sample_clean):
    bundle, metrics = train_categorizer(sample_clean)
    assert bundle is not None
    cal = metrics["calibration"]
    assert cal["method"] in {"none", "sigmoid"}
    assert cal["ece_before"] is not None and cal["ece_after"] is not None
    if cal["method"] == "sigmoid":
        assert cal["ece_after"] < cal["ece_before"]
    # Probabilities stay valid whichever version was kept.
    _, conf = bundle.predict(sample_clean.head(20))
    assert np.all((conf >= 0) & (conf <= 1))


# ---- recurring payments ----------------------------------------------------------

def _charges(description, dates, amounts):
    return pd.DataFrame({
        "date": pd.to_datetime(dates), "amount": amounts,
        "description": [description] * len(dates),
    })


def test_merchant_key_strips_reference_numbers():
    assert merchant_key("NETFLIX.COM 4821") == "netflix com"
    assert merchant_key("POS PURCHASE Corner Market #22") == "corner market"


def test_detects_monthly_fixed_and_weekly_variable_charges_only():
    monthly = _charges("NETFLIX.COM 4821", pd.date_range("2026-01-01", periods=6, freq="MS"), [15.99] * 6)
    weekly_dates = pd.date_range("2026-01-02", periods=8, freq="7D")
    weekly = _charges("Corner Market 22", weekly_dates, [38.0, 45.5, 41.0, 52.0, 36.5, 47.0, 44.0, 39.5])
    irregular = _charges("Hardware Store", ["2026-01-03", "2026-02-20", "2026-05-11"], [20.0, 25.0, 30.0])
    yearly_pair = _charges("Insurance Co", ["2025-03-01", "2026-03-01"], [500.0, 500.0])
    df = pd.concat([monthly, weekly, irregular, yearly_pair], ignore_index=True)
    df["amount"] = df["amount"].astype(float)

    result = detect_recurring(df)
    by_name = {i["merchant"]: i for i in result["items"]}

    assert set(by_name) == {"NETFLIX.COM 4821", "Corner Market 22"}
    netflix = by_name["NETFLIX.COM 4821"]
    assert netflix["cadence"] == "monthly"
    assert netflix["amount_type"] == "fixed"
    assert netflix["monthly_cost"] == pytest.approx(15.99, abs=0.01)
    assert by_name["Corner Market 22"]["cadence"] == "weekly"
    assert result["monthly_total"] == pytest.approx(
        netflix["monthly_cost"] + by_name["Corner Market 22"]["monthly_cost"], abs=0.02)
    # Sorted by monthly cost, largest first.
    assert result["items"][0]["monthly_cost"] >= result["items"][-1]["monthly_cost"]


def test_recurring_on_income_only_is_empty(sample_clean):
    income = sample_clean[sample_clean["amount"] < 0]
    result = detect_recurring(income)
    assert result["available"] is False


def test_recurring_runs_on_the_sample(sample_clean):
    result = detect_recurring(sample_clean)
    assert result["available"] is True
    assert all(i["occurrences"] >= 3 for i in result["items"])


# ---- drift -----------------------------------------------------------------------

def test_psi_is_zero_for_identical_distributions():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(p, p) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_difference():
    e = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(e, np.array([0.4, 0.3, 0.2, 0.1])) < psi(e, np.array([0.7, 0.2, 0.05, 0.05]))


def test_reference_file_is_bundled_and_matches_the_sample(sample_clean):
    reference = load_reference()
    assert reference is not None
    assert reference["sample_size"] == int((sample_clean["amount"] > 0).sum())
    rebuilt = build_reference(sample_clean.loc[sample_clean["amount"] > 0, "amount"])
    assert rebuilt["proportions"] == pytest.approx(reference["proportions"])


def test_sample_data_is_stable_against_its_own_reference(sample_clean):
    result = check_drift(sample_clean)
    assert result["available"] is True
    assert result["status"] == "stable"
    assert result["message"] is None


def test_scaled_amounts_trigger_significant_drift(sample_clean):
    shifted = sample_clean.copy()
    shifted["amount"] = np.where(shifted["amount"] > 0, shifted["amount"] * 12, shifted["amount"])
    result = check_drift(shifted)
    assert result["status"] == "significant"
    assert "PSI" in result["message"]


def test_drift_needs_enough_expense_rows(sample_clean):
    few = sample_clean.head(5)
    result = check_drift(few)
    assert result["available"] is False


# ---- model registry ----------------------------------------------------------------

def test_registry_moves_the_champion_only_for_a_better_model(tmp_path, monkeypatch):
    from app.core.config import get_settings
    from app.ml.tracking import CHAMPION_ALIAS, REGISTERED_MODEL, log_run, register_categorizer
    from mlflow import MlflowClient

    settings = get_settings()
    monkeypatch.setattr(settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(settings, "mlflow_experiment", "registry-test")
    monkeypatch.chdir(tmp_path)  # MLflow writes artifacts under the working directory by default

    model_file = tmp_path / "upload_1_categorizer.joblib"
    model_file.write_bytes(b"stub")

    def register(score):
        run_id = log_run(1, 1, {}, {}, {}, model_path=str(model_file))
        assert run_id, "MLflow run should be created"
        return register_categorizer(run_id, str(model_file), score)

    first = register(0.70)
    assert first and first["champion"] is True and first["version"] == 1
    weaker = register(0.60)
    assert weaker and weaker["champion"] is False and weaker["champion_macro_f1_before"] == 0.70
    better = register(0.85)
    assert better and better["champion"] is True and better["version"] == 3

    client = MlflowClient()
    champion = client.get_model_version_by_alias(REGISTERED_MODEL, CHAMPION_ALIAS)
    assert int(champion.version) == 3
    assert champion.tags["macro_f1"] == "0.8500"
