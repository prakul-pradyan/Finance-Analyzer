"""
Pipeline orchestration: one upload in, every analysis out.

Steps: preprocess -> train categorizer -> hybrid categorization -> anomaly
detection (+ SHAP) -> forecasting (+ conformal intervals) -> segmentation ->
summary -> MLflow run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import MODEL_DIR, get_settings
from app.llm.categorize import route_categories
from app.ml.anomaly import detect_anomalies
from app.ml.categorizer import save_bundle, train_categorizer
from app.ml.drift import check_drift
from app.ml.forecasting import forecast_spending
from app.ml.preprocessing import daily_expense_series, preprocess
from app.ml.recurring import detect_recurring
from app.ml.segmentation import segment_spending
from app.ml.tracking import log_run, register_categorizer


class PipelineError(Exception):
    pass


def to_jsonable(obj: Any) -> Any:
    """Convert numpy/pandas scalars and containers into plain JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def _summary(df: pd.DataFrame) -> dict[str, Any]:
    exp = df[df["amount"] > 0]
    inc = df[df["amount"] < 0]
    monthly = (
        exp.groupby(exp["date"].dt.to_period("M"))["amount"].sum()
        if not exp.empty else pd.Series(dtype=float)
    )
    by_cat = (
        exp.groupby(exp["predicted_category"].fillna("Uncategorized"))["amount"]
        .agg(["sum", "count"]).sort_values("sum", ascending=False)
        if not exp.empty else pd.DataFrame(columns=["sum", "count"])
    )
    recent = df.sort_values("date", ascending=False).head(10)
    return {
        "total_transactions": int(len(df)),
        "expense_count": int(len(exp)),
        "total_spending": round(float(exp["amount"].sum()), 2),
        "total_income": round(float(abs(inc["amount"].sum())), 2),
        "avg_expense": round(float(exp["amount"].mean()), 2) if len(exp) else 0.0,
        "num_anomalies": int(df["is_anomaly"].sum()) if "is_anomaly" in df else 0,
        "top_category": str(by_cat.index[0]) if len(by_cat) else None,
        "category_spending": [
            {"category": str(i), "amount": round(float(r["sum"]), 2), "count": int(r["count"])}
            for i, r in by_cat.iterrows()
        ],
        "monthly_spending": [{"month": str(p), "amount": round(float(v), 2)} for p, v in monthly.items()],
        "recent_transactions": [
            {
                "date": r["date"].strftime("%Y-%m-%d"),
                "description": str(r["description"]),
                "amount": round(float(r["amount"]), 2),
                "category": str(r["predicted_category"]),
            }
            for _, r in recent.iterrows()
        ],
    }


def run_pipeline(raw: pd.DataFrame, upload_id: int, user_id: int, provider, db=None) -> dict[str, Any]:
    """
    Returns {"df": transactions DataFrame, "results": {kind: payload}, "run_id", "warnings"}.
    Raises PipelineError with a user-readable message when the data cannot be analysed.
    """
    try:
        df, report = preprocess(raw)
    except ValueError as exc:
        raise PipelineError(str(exc)) from exc
    if df.empty:
        raise PipelineError("No usable rows after cleaning. Check the date and amount columns.")

    warnings = list(report.warnings)

    # 1. Classifier (trained on this upload's labeled rows only, so uploads never share a model)
    bundle, cat_metrics = train_categorizer(df)
    bundle_path: str | None = None
    if bundle is not None:
        path = Path(MODEL_DIR) / f"upload_{upload_id}_categorizer.joblib"
        save_bundle(bundle, path)
        bundle_path = str(path)
    else:
        warnings.append("Not enough labeled categories to train a classifier; using the LLM/rules only.")

    # 2. Hybrid categorization
    provider_name = provider.name
    df, sources = route_categories(df, bundle, provider, db=db, user_id=user_id)
    source_counts = dict(Counter(sources))

    # 3. Anomalies (positional labels map back onto the expense rows)
    anomaly = detect_anomalies(df)
    df["is_anomaly"] = False
    df["anomaly_score"] = np.nan
    df["anomaly_explanation"] = None
    if anomaly.get("available"):
        exp_idx = df.index[df["amount"] > 0]
        df.loc[exp_idx, "is_anomaly"] = np.array(anomaly["row_labels"]) == -1
        df.loc[exp_idx, "anomaly_score"] = anomaly["row_scores"]
        for f in anomaly["flagged"]:
            if f["explanation"]:
                df.loc[exp_idx[f["row_index"]], "anomaly_explanation"] = json.dumps(f["explanation"])
                f["index"] = int(exp_idx[f["row_index"]])
        anomaly.pop("row_labels", None)
        anomaly.pop("row_scores", None)
    else:
        warnings.append(anomaly.get("reason", "Anomaly detection was skipped."))

    # 4. Forecast
    daily = daily_expense_series(df)
    forecast = forecast_spending(daily) if len(daily) else {"available": False, "reason": "No expense rows."}
    if not forecast.get("available"):
        warnings.append(forecast.get("reason", "Forecast skipped."))

    # 5. Segmentation
    segmentation = segment_spending(df)
    if not segmentation.get("available"):
        warnings.append(segmentation.get("reason", "Segmentation skipped."))

    # 6. Recurring payments and drift against the bundled reference data
    recurring = detect_recurring(df)
    drift = check_drift(df)
    if drift.get("status") == "significant":
        warnings.append(drift["message"])

    summary = _summary(df)

    results: dict[str, Any] = {
        "summary": summary,
        "categorization": {**cat_metrics, "source_counts": source_counts, "provider": provider_name},
        "prediction": forecast,
        "anomaly": anomaly,
        "segmentation": segmentation,
        "recurring": recurring,
        "drift": drift,
        "data_quality": {
            "rows_in": report.rows_in, "rows_out": report.rows_out,
            "dropped_bad_amount": report.dropped_bad_amount,
            "dropped_bad_date": report.dropped_bad_date,
            "dropped_duplicates": report.dropped_duplicates,
            "dropped_zero": report.dropped_zero,
        },
        "warnings": warnings,
    }

    # 6. Experiment tracking
    params = {
        "rows": len(df), "llm_provider": provider_name,
        "categorizer": cat_metrics.get("best_model", "skipped"),
        "forecast_best": forecast.get("best_model", "skipped"),
        "segmentation_k": segmentation.get("best_k", "skipped"),
        "llm_threshold": get_settings().llm_confidence_threshold,
    }
    metrics = {
        "categorization": {k: cat_metrics[k] for k in ("holdout_accuracy", "holdout_macro_f1") if k in cat_metrics},
        "forecast": {
            "backtest": (forecast.get("backtest") or {}).get("models", {}),
            "coverage": (forecast.get("conformal") or {}).get("empirical_coverage"),
        },
        "anomaly": {"rate": anomaly.get("anomaly_rate", 0), "count": anomaly.get("total_anomalies", 0)},
        "segmentation": {"silhouette": segmentation.get("silhouette_score", 0)},
        "drift": {"psi": drift.get("psi")},
        "recurring": {"count": recurring.get("count", 0), "monthly_total": recurring.get("monthly_total", 0)},
        "summary": {"total_spending": summary["total_spending"]},
    }
    results = to_jsonable(results)
    run_id = log_run(upload_id, user_id, to_jsonable(params), to_jsonable(metrics), results, model_path=bundle_path)
    if run_id and bundle_path:
        results["categorization"]["registry"] = register_categorizer(
            run_id, bundle_path, float(cat_metrics.get("holdout_macro_f1") or 0.0),
        )

    return {
        "df": df,
        "results": results,
        "run_id": run_id,
        "warnings": warnings,
        "bundle_path": bundle_path,
    }
