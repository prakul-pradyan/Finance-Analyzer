"""
Monthly budgets per category, and how the latest month of an upload compares with them.

Status bands: ok below 80% of the limit, near from 80% up to 100%, over above 100%.
"""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.api.services import load_transactions_df
from app.core.db import Budget, Upload, User, get_db

router = APIRouter(prefix="/api", tags=["budgets"])
NEAR_THRESHOLD = 0.8


class BudgetIn(BaseModel):
    category: str = Field(min_length=1, max_length=64)
    monthly_limit: float = Field(gt=0, le=10_000_000)


class BudgetOut(BaseModel):
    id: int
    category: str
    monthly_limit: float


def budget_status(df: pd.DataFrame, budgets: list[Budget]) -> dict:
    """Spend per budgeted category in the upload's most recent calendar month."""
    expenses = df[(df["amount"] > 0) & df["date"].notna()].copy()
    if expenses.empty:
        return {"month": None, "items": []}
    month = expenses["date"].max().to_period("M")
    in_month = expenses[expenses["date"].dt.to_period("M") == month]
    spent = in_month.groupby(in_month["category"].fillna("Uncategorized").str.lower())["amount"].sum()
    items = []
    for b in sorted(budgets, key=lambda x: x.category.lower()):
        amount = round(float(spent.get(b.category.lower(), 0.0)), 2)
        ratio = amount / b.monthly_limit if b.monthly_limit else 0.0
        status = "over" if ratio > 1 else "near" if ratio >= NEAR_THRESHOLD else "ok"
        items.append({
            "id": b.id, "category": b.category, "monthly_limit": round(b.monthly_limit, 2),
            "spent": amount, "ratio": round(ratio, 4), "status": status,
            "remaining": round(b.monthly_limit - amount, 2),
        })
    return {"month": str(month), "items": items}


@router.get("/budgets", response_model=list[BudgetOut])
def list_budgets(user: User = Depends(current_user), db: Session = Depends(get_db)):
    rows = db.query(Budget).filter(Budget.user_id == user.id).order_by(Budget.category).all()
    return [BudgetOut(id=b.id, category=b.category, monthly_limit=b.monthly_limit) for b in rows]


@router.put("/budgets", response_model=BudgetOut)
def upsert_budget(body: BudgetIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    category = body.category.strip()
    if not category:
        raise HTTPException(status_code=422, detail="Category cannot be blank.")
    row = db.query(Budget).filter(
        Budget.user_id == user.id, func.lower(Budget.category) == category.lower(),
    ).first()
    if row is None:
        row = Budget(user_id=user.id, category=category, monthly_limit=body.monthly_limit)
        db.add(row)
    else:
        row.monthly_limit = body.monthly_limit
    db.commit()
    db.refresh(row)
    return BudgetOut(id=row.id, category=row.category, monthly_limit=row.monthly_limit)


@router.delete("/budgets/{budget_id}", status_code=204)
def delete_budget(budget_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    row = db.get(Budget, budget_id)
    if row is None or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="Budget not found")
    db.delete(row)
    db.commit()


@router.get("/uploads/{upload_id}/budget-status")
def get_budget_status(upload_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    upload = db.get(Upload, upload_id)
    if upload is None or upload.user_id != user.id:
        raise HTTPException(status_code=404, detail="Upload not found")
    if upload.status != "completed":
        raise HTTPException(status_code=409, detail="Budget status is available once the analysis has completed.")
    budgets = db.query(Budget).filter(Budget.user_id == user.id).all()
    return budget_status(load_transactions_df(db, upload_id), budgets)
