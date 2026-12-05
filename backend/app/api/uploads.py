import io
import json
import logging

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.deps import audit, current_user
from app.api.services import load_results, load_transactions_df, resilient_provider, run_analysis
from app.core.config import get_settings
from app.core.db import LLMCall, Transaction, Upload, User, get_db
from app.core.ratelimit import check_rate_limit
from app.llm.insights import build_facts, generate_insights
from app.llm.tools import ToolKit
from app.ml.preprocessing import apply_mapping, map_columns, validate_columns

router = APIRouter(prefix="/api", tags=["uploads"])
log = logging.getLogger(__name__)

RESULT_KINDS = {
    "summary", "categorization", "prediction", "anomaly", "segmentation", "data_quality",
    "recurring", "drift", "meta",
}


def owned_upload(db: Session, user: User, upload_id: int) -> Upload:
    """404 for both missing and not-yours, so ids cannot be probed."""
    upload = db.query(Upload).filter(Upload.id == upload_id, Upload.user_id == user.id).first()
    if upload is None:
        raise HTTPException(status_code=404, detail="Upload not found")
    return upload


def _completed(upload: Upload) -> None:
    if upload.status == "processing":
        raise HTTPException(status_code=409, detail="Analysis is still running. Try again in a moment.")
    if upload.status != "completed":
        raise HTTPException(status_code=409, detail="This upload failed analysis, so there is nothing to query.")


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class UploadOut(BaseModel):
    id: int
    filename: str
    num_rows: int
    status: str
    error: str | None
    created_at: str
    mlflow_run_id: str | None


def _out(u: Upload) -> UploadOut:
    return UploadOut(
        id=u.id, filename=u.filename, num_rows=u.num_rows, status=u.status, error=u.error,
        created_at=u.created_at.isoformat() if u.created_at else "", mlflow_run_id=u.mlflow_run_id,
    )


@router.post("/uploads", status_code=202)
async def create_upload(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    column_map: str | None = Form(None),
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    s = get_settings()
    check_rate_limit(request, "upload", s.rate_limit_upload, s.rate_limit_window_s)

    name = file.filename or "upload.csv"
    if not name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    max_bytes = s.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File is larger than {s.max_upload_mb} MB.")

    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this file as CSV.")
    if df.empty:
        raise HTTPException(status_code=400, detail="The CSV has no rows.")
    if len(df) > s.max_rows:
        raise HTTPException(status_code=413, detail=f"CSV has more than {s.max_rows} rows.")

    overrides = None
    if column_map:
        try:
            overrides = json.loads(column_map)
            if not isinstance(overrides, dict):
                raise ValueError
        except ValueError:
            raise HTTPException(status_code=400, detail="column_map must be a JSON object such as {\"date\": \"Posted\"}.")
    try:
        mapping = map_columns(list(df.columns), overrides)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    df = apply_mapping(df, mapping)
    try:
        validate_columns(list(df.columns))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    upload = Upload(user_id=user.id, filename=name[:255], num_rows=len(df), status="processing")
    db.add(upload)
    db.commit()
    db.refresh(upload)
    audit(db, request, "upload", user.id, f"upload:{upload.id}")

    background.add_task(run_analysis, upload.id, user.id, df)
    return {"upload_id": upload.id, "status": upload.status, "num_rows": upload.num_rows}


@router.get("/uploads", response_model=list[UploadOut])
def list_uploads(user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(Upload).filter(Upload.user_id == user.id).order_by(Upload.id.desc()).all()
    return [_out(u) for u in rows]


@router.get("/uploads/{upload_id}", response_model=UploadOut)
def get_upload(upload_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return _out(owned_upload(db, user, upload_id))


@router.delete("/uploads/{upload_id}", status_code=204)
def delete_upload(upload_id: int, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)):
    upload = owned_upload(db, user, upload_id)
    if upload.status == "processing":
        raise HTTPException(status_code=409, detail="Cannot delete while analysis is running.")
    db.delete(upload)  # cascades to transactions and results
    db.commit()
    audit(db, request, "delete_upload", user.id, f"upload:{upload_id}")


@router.get("/uploads/{upload_id}/results/{kind}")
def get_result(upload_id: int, kind: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    upload = owned_upload(db, user, upload_id)
    if kind not in RESULT_KINDS:
        raise HTTPException(status_code=404, detail="Unknown result type")
    if kind != "meta":
        _completed(upload)
    results = load_results(db, upload_id)
    if kind not in results:
        raise HTTPException(status_code=404, detail=f"No {kind} result for this upload")
    return {"kind": kind, "data": results[kind]}


@router.get("/uploads/{upload_id}/transactions")
def list_transactions(
    upload_id: int, page: int = 1, size: int = 50,
    user: User = Depends(current_user), db: Session = Depends(get_db),
):
    upload = owned_upload(db, user, upload_id)
    _completed(upload)
    size = max(1, min(size, 200))
    page = max(1, page)
    q = db.query(Transaction).filter(Transaction.upload_id == upload_id)
    total = q.count()
    rows = q.order_by(Transaction.date.desc(), Transaction.id.desc()).offset((page - 1) * size).limit(size).all()
    return {
        "total": total, "page": page, "size": size,
        "items": [
            {
                "id": t.id,
                "date": t.date.strftime("%Y-%m-%d") if t.date else None,
                "amount": t.amount,
                "description": t.description,
                "category": t.predicted_category,
                "category_source": t.category_source,
                "category_confidence": t.category_confidence,
                "is_anomaly": bool(t.is_anomaly),
                "anomaly_score": t.anomaly_score,
                "anomaly_explanation": json.loads(t.anomaly_explanation) if t.anomaly_explanation else None,
            }
            for t in rows
        ],
    }


@router.post("/uploads/{upload_id}/chat")
def chat(
    upload_id: int, body: ChatIn, request: Request,
    user: User = Depends(current_user), db: Session = Depends(get_db),
):
    s = get_settings()
    check_rate_limit(request, "chat", 30, s.rate_limit_window_s)
    upload = owned_upload(db, user, upload_id)
    _completed(upload)

    tools = ToolKit(load_transactions_df(db, upload_id), load_results(db, upload_id))
    provider = resilient_provider()
    result = provider.chat(body.message, tools)
    u = result.usage
    db.add(LLMCall(user_id=user.id, purpose="chat", provider=provider.name, model=u.model or "rules-v1",
                   prompt_version="2026-12-v1", input_tokens=u.input_tokens,
                   output_tokens=u.output_tokens, latency_ms=u.latency_ms, cost_usd=0.0))
    db.commit()
    return {
        "answer": result.answer,
        "tool_calls": result.tool_calls,
        "provider": provider.name,
    }


@router.post("/uploads/{upload_id}/insights")
def insights(upload_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    upload = owned_upload(db, user, upload_id)
    _completed(upload)
    results = load_results(db, upload_id)
    if "summary" not in results:
        raise HTTPException(status_code=404, detail="No summary available")
    facts = build_facts(
        results["summary"], results.get("prediction", {}),
        results.get("anomaly", {}), results.get("segmentation", {}),
    )
    provider = resilient_provider()
    out = generate_insights(provider, facts, db=db, user_id=user.id)
    db.commit()
    return out


@router.get("/me/usage")
def my_usage(user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(LLMCall.provider, LLMCall.purpose, func.count(LLMCall.id),
                 func.sum(LLMCall.input_tokens), func.sum(LLMCall.output_tokens), func.sum(LLMCall.cost_usd))
        .filter(LLMCall.user_id == user.id)
        .group_by(LLMCall.provider, LLMCall.purpose)
        .all()
    )
    return {
        "by_provider_and_purpose": [
            {"provider": p, "purpose": pu, "calls": int(c), "input_tokens": int(i or 0),
             "output_tokens": int(o or 0), "cost_usd": float(co or 0.0)}
            for p, pu, c, i, o, co in rows
        ]
    }
