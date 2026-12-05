"""Column mapping for bank exports, and the CSV and PDF exports, through the HTTP API."""
import io
import json

import pandas as pd
import pytest

from app.ml.preprocessing import apply_mapping, map_columns
from tests.conftest import new_session, register


def _upload(client, content: str, column_map: dict | None = None):
    data = {"column_map": json.dumps(column_map)} if column_map else None
    return client.post(
        "/api/uploads",
        files={"file": ("bank.csv", io.BytesIO(content.encode()), "text/csv")},
        data=data,
    )


BANK_CSV = (
    "Posted Date,Transaction Amount,Payee,Category\n"
    "2026-01-02,-2500.00,ACME PAYROLL,Income\n"
    "2026-01-03,45.10,Corner Market,Groceries\n"
    "2026-01-05,12.00,Metro Card,Transportation\n"
    "2026-01-08,80.25,Pharmacy Plus,Healthcare\n"
    "2026-02-01,45.10,Corner Market,Groceries\n"
)


# ---- mapping ---------------------------------------------------------------------

def test_common_bank_headers_are_recognised_without_configuration():
    mapping = map_columns(["Posted Date", "Transaction Amount", "Payee", "Category"])
    assert mapping == {"date": "Posted Date", "amount": "Transaction Amount",
                       "description": "Payee", "category": "Category"}


def test_explicit_override_wins_over_aliases():
    mapping = map_columns(["date", "amount", "memo", "details"], {"description": "details"})
    assert mapping["description"] == "details"


def test_override_naming_a_missing_column_is_an_error():
    with pytest.raises(ValueError, match="no such column"):
        map_columns(["date", "amount"], {"description": "notes"})


def test_missing_amount_column_is_reported_clearly():
    with pytest.raises(ValueError, match="missing required columns"):
        map_columns(["date", "total"])


def test_apply_mapping_renames_without_creating_duplicates():
    df = pd.DataFrame({"Date": ["2026-01-01"], "Amount": [1.0], "Transaction Amount": [9.0], "Memo": ["x"]})
    mapped = apply_mapping(df, {"date": "Date", "amount": "Transaction Amount", "description": "Memo"})
    assert list(mapped.columns).count("amount") == 1
    assert float(mapped["amount"].iloc[0]) == 9.0


# ---- upload with bank headers ----------------------------------------------------

def test_bank_export_uploads_and_completes(client):
    c = register(client, "bank@example.com")
    r = _upload(c, BANK_CSV)
    assert r.status_code == 202, r.text
    upload_id = r.json()["upload_id"]
    status = c.get(f"/api/uploads/{upload_id}").json()["status"]
    assert status == "completed"


def test_explicit_column_map_is_accepted(client):
    c = register(client, "map@example.com")
    csv = "when,value,note\n2026-01-02,10.00,Coffee\n2026-01-03,20.00,Lunch\n2026-01-04,5.00,Tea\n"
    r = _upload(c, csv, {"date": "when", "amount": "value", "description": "note"})
    assert r.status_code == 202, r.text


def test_bad_column_map_is_rejected(client):
    c = register(client, "badmap@example.com")
    assert _upload(c, BANK_CSV, {"amount": "nope"}).status_code == 400
    r = c.post("/api/uploads", files={"file": ("b.csv", io.BytesIO(BANK_CSV.encode()), "text/csv")},
               data={"column_map": "[1, 2]"})
    assert r.status_code == 400


# ---- exports ---------------------------------------------------------------------

def test_csv_export_lists_every_transaction(client):
    c = register(client, "exp@example.com")
    upload_id = _upload(c, BANK_CSV).json()["upload_id"]
    r = c.get(f"/api/uploads/{upload_id}/export.csv")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    lines = r.text.strip().splitlines()
    assert lines[0] == "date,description,amount,category,unusual"
    assert len(lines) == 1 + 5


def test_pdf_report_is_a_pdf(client):
    c = register(client, "pdf@example.com")
    upload_id = _upload(c, BANK_CSV).json()["upload_id"]
    r = c.get(f"/api/uploads/{upload_id}/report.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content.startswith(b"%PDF")


def test_exports_are_private_to_the_owner(client):
    owner = register(client, "owner@example.com")
    upload_id = _upload(owner, BANK_CSV).json()["upload_id"]
    intruder = new_session("intruder@example.com")
    assert intruder.get(f"/api/uploads/{upload_id}/export.csv").status_code == 404
    assert intruder.get(f"/api/uploads/{upload_id}/report.pdf").status_code == 404
