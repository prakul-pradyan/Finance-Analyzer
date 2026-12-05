"""
Background analysis and data-loading helpers shared by the API routes.
"""
from __future__ import annotations

import json
import logging
import math

import pandas as pd
from sqlalchemy.orm import Session

from app.core.db import SessionLocal, Result, Transaction, Upload
from app.llm.providers import ResilientProvider, get_provider
from app.ml.pipeline import PipelineError, run_pipeline

log = logging.getLogger(__name__)

STORED_KINDS = ["summary", "categorization", "prediction", "anomaly", "segmentation", "data_quality", "recurring", "drift"]


def resilient_provider(client=None) -> ResilientProvider:
    try:
        return ResilientProvider(get_provider(client))
    except RuntimeError as exc:  # misconfigured key: fall back to the free provider
        log.warning("Falling back to local provider: %s", exc)
        from app.llm.providers import LocalProvider
        return ResilientProvider(LocalProvider())


def _nan_to_none(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def run_analysis(upload_id: int, user_id: int, raw: pd.DataFrame) -> None:
    """Runs in a background task with its own DB session."""
    db = SessionLocal()
    try:
        upload = db.get(Upload, upload_id)
        provider = resilient_provider()
        out = run_pipeline(raw, upload_id, user_id, provider, db=db)
        df = out["df"]

        db.bulk_save_objects([
            Transaction(
                upload_id=upload_id,
                date=r.date.to_pydatetime() if pd.notna(r.date) else None,
                amount=float(r.amount),
                description=_nan_to_none(r.description),
                category=_nan_to_none(r.category),
                predicted_category=_nan_to_none(r.predicted_category),
                category_source=_nan_to_none(r.category_source),
                category_confidence=_nan_to_none(float(r.category_confidence)),
                is_anomaly=bool(r.is_anomaly) if pd.notna(r.is_anomaly) else False,
                anomaly_score=_nan_to_none(float(r.anomaly_score)) if pd.notna(r.anomaly_score) else None,
                anomaly_explanation=_nan_to_none(r.anomaly_explanation),
            )
            for r in df.itertuples(index=False)
        ])

        results = out["results"]
        for kind in STORED_KINDS:
            if kind in results:
                db.add(Result(upload_id=upload_id, kind=kind, payload=json.dumps(results[kind])))
        db.add(Result(upload_id=upload_id, kind="meta", payload=json.dumps({
            "warnings": results.get("warnings", []),
            "llm_fallbacks": provider.fallback_count,
            "llm_last_error": provider.last_error,
        })))
        upload.status = "completed"
        upload.mlflow_run_id = out.get("run_id")
        db.commit()
    except PipelineError as exc:
        db.rollback()
        _mark_failed(db, upload_id, str(exc))
    except Exception:
        log.exception("Analysis failed for upload %s", upload_id)
        db.rollback()
        _mark_failed(db, upload_id, "Analysis failed unexpectedly. Check the file and try again.")
    finally:
        db.close()


def _mark_failed(db: Session, upload_id: int, message: str) -> None:
    upload = db.get(Upload, upload_id)
    if upload is not None:
        upload.status = "failed"
        upload.error = message
        db.commit()


def load_transactions_df(db: Session, upload_id: int) -> pd.DataFrame:
    rows = db.query(Transaction).filter(Transaction.upload_id == upload_id).all()
    return pd.DataFrame([
        {
            "date": pd.Timestamp(r.date) if r.date else pd.NaT,
            "amount": r.amount,
            "description": r.description or "",
            "category": r.predicted_category,
            "is_anomaly": r.is_anomaly,
        }
        for r in rows
    ], columns=["date", "amount", "description", "category", "is_anomaly"])


def load_results(db: Session, upload_id: int) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in db.query(Result).filter(Result.upload_id == upload_id).order_by(Result.id.desc()).all():
        out.setdefault(r.kind, json.loads(r.payload))
    return out
