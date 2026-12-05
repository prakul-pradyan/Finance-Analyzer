"""Budgets: status bands for the latest month, and the budget API with ownership checks."""
import io

import pandas as pd

from app.api.budgets import budget_status
from app.core.db import Budget
from tests.conftest import new_session, register


def _b(i, category, limit):
    return Budget(id=i, user_id=1, category=category, monthly_limit=limit)


def _tx(date, amount, category):
    return {"date": pd.Timestamp(date), "amount": amount, "description": "x", "category": category, "is_anomaly": False}


def test_status_bands_use_only_the_latest_month():
    df = pd.DataFrame([
        _tx("2026-01-10", 500.0, "Groceries"),   # earlier month: must be ignored
        _tx("2026-02-03", 85.0, "Groceries"),    # 85% of 100 -> near
        _tx("2026-02-09", 150.0, "Dining"),      # 150% of 100 -> over
        _tx("2026-02-11", -2000.0, "Salary"),    # income is never counted
    ])
    status = budget_status(df, [_b(1, "Groceries", 100), _b(2, "Dining", 100), _b(3, "Rent", 800)])
    assert status["month"] == "2026-02"
    by = {i["category"]: i for i in status["items"]}
    assert by["Groceries"]["spent"] == 85.0 and by["Groceries"]["status"] == "near"
    assert by["Dining"]["status"] == "over" and by["Dining"]["remaining"] == -50.0
    assert by["Rent"]["spent"] == 0.0 and by["Rent"]["status"] == "ok"


def test_category_matching_ignores_case():
    df = pd.DataFrame([_tx("2026-03-01", 40.0, "dining")])
    status = budget_status(df, [_b(1, "Dining", 100)])
    assert status["items"][0]["spent"] == 40.0


def test_no_expenses_gives_no_month():
    assert budget_status(pd.DataFrame(columns=["date", "amount", "category"]), [_b(1, "X", 1)]) == {"month": None, "items": []}


def test_budget_crud_and_upsert(client):
    c = register(client, "budget@example.com")
    r = c.put("/api/budgets", json={"category": "Dining", "monthly_limit": 200})
    assert r.status_code == 200
    first_id = r.json()["id"]
    again = c.put("/api/budgets", json={"category": "dining", "monthly_limit": 250})
    assert again.json()["id"] == first_id and again.json()["monthly_limit"] == 250
    assert [b["category"] for b in c.get("/api/budgets").json()] == ["Dining"]
    assert c.delete(f"/api/budgets/{first_id}").status_code == 204
    assert c.get("/api/budgets").json() == []


def test_budget_validation(client):
    c = register(client, "badbudget@example.com")
    assert c.put("/api/budgets", json={"category": "  ", "monthly_limit": 10}).status_code == 422
    assert c.put("/api/budgets", json={"category": "Food", "monthly_limit": 0}).status_code == 422
    assert c.put("/api/budgets", json={"category": "Food", "monthly_limit": -5}).status_code == 422


def test_budgets_are_private_and_status_is_scoped(client, sample_csv_bytes):
    owner = register(client, "owner-b@example.com")
    budget_id = owner.put("/api/budgets", json={"category": "Dining", "monthly_limit": 100}).json()["id"]
    upload_id = owner.post("/api/uploads", files={"file": ("s.csv", io.BytesIO(sample_csv_bytes), "text/csv")}).json()["upload_id"]

    status = owner.get(f"/api/uploads/{upload_id}/budget-status").json()
    assert status["items"] and status["items"][0]["category"] == "Dining"

    intruder = new_session("intruder-b@example.com")
    assert intruder.delete(f"/api/budgets/{budget_id}").status_code == 404
    assert intruder.get(f"/api/uploads/{upload_id}/budget-status").status_code == 404
    assert intruder.get("/api/budgets").json() == []
