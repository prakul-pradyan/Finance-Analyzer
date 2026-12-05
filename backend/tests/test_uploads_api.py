"""Upload validation, the analysis lifecycle, results, chat and insights through the HTTP API."""
import io

from tests.conftest import register


def _csv(content: str):
    return {"file": ("t.csv", io.BytesIO(content.encode()), "text/csv")}


def test_rejects_non_csv_and_bad_columns(client):
    c = register(client, "u1@example.com")
    assert c.post("/api/uploads", files={"file": ("x.txt", io.BytesIO(b"a,b"), "text/plain")}).status_code == 400
    r = c.post("/api/uploads", files=_csv("when,total\n2025-01-01,5\n"))
    assert r.status_code == 400 and "missing required columns" in r.json()["detail"]


def test_rejects_empty_and_unreadable_files(client):
    c = register(client, "u2@example.com")
    assert c.post("/api/uploads", files=_csv("date,amount\n")).status_code == 400
    assert c.post("/api/uploads", files={"file": ("e.csv", io.BytesIO(b""), "text/csv")}).status_code == 400


def test_rejects_oversized_upload(client, monkeypatch):
    from app.core import config
    monkeypatch.setattr(config.get_settings(), "max_upload_mb", 0, raising=False)
    c = register(client, "u3@example.com")
    r = c.post("/api/uploads", files=_csv("date,amount\n2025-01-01,5\n"))
    assert r.status_code == 413


def test_full_lifecycle_with_sample_data(client, sample_csv_bytes):
    c = register(client, "u4@example.com")
    r = c.post("/api/uploads", files={"file": ("sample.csv", io.BytesIO(sample_csv_bytes), "text/csv")})
    assert r.status_code == 202
    upload_id = r.json()["upload_id"]

    info = c.get(f"/api/uploads/{upload_id}").json()
    assert info["status"] == "completed", info

    summary = c.get(f"/api/uploads/{upload_id}/results/summary").json()["data"]
    assert summary["expense_count"] > 0
    assert summary["total_spending"] > 0

    for kind in ["categorization", "prediction", "anomaly", "segmentation", "data_quality", "meta"]:
        assert c.get(f"/api/uploads/{upload_id}/results/{kind}").status_code == 200, kind
    assert c.get(f"/api/uploads/{upload_id}/results/nope").status_code == 404

    tx = c.get(f"/api/uploads/{upload_id}/transactions?page=1&size=5").json()
    assert tx["total"] == 1200 and len(tx["items"]) == 5
    assert all(i["category_source"] for i in tx["items"])

    listed = c.get("/api/uploads").json()
    assert [u["id"] for u in listed] == [upload_id]


def test_failed_analysis_is_reported_not_hidden(client):
    c = register(client, "u5@example.com")
    # Every amount is unreadable, so preprocessing removes all rows.
    r = c.post("/api/uploads", files=_csv("date,amount\n2025-01-01,abc\n2025-01-02,xyz\n"))
    upload_id = r.json()["upload_id"]
    info = c.get(f"/api/uploads/{upload_id}").json()
    assert info["status"] == "failed"
    assert "No usable rows" in info["error"]
    assert c.get(f"/api/uploads/{upload_id}/results/summary").status_code == 409


def test_chat_and_insights_endpoints(client, sample_csv_bytes):
    c = register(client, "u6@example.com")
    upload_id = c.post("/api/uploads", files={"file": ("s.csv", io.BytesIO(sample_csv_bytes), "text/csv")}).json()["upload_id"]

    chat = c.post(f"/api/uploads/{upload_id}/chat", json={"message": "How much did I spend on dining?"}).json()
    assert chat["provider"] == "local"
    assert "Dining" in chat["answer"] or "dining" in chat["answer"].lower()
    assert chat["tool_calls"][0]["name"] == "get_spend_by_category"

    ins = c.post(f"/api/uploads/{upload_id}/insights").json()
    assert ins["provider"] == "local"
    assert len(ins["bullets"]) >= 2
    assert ins["ungrounded_numbers"] == []

    usage = c.get("/api/me/usage").json()["by_provider_and_purpose"]
    assert any(u["purpose"] == "chat" for u in usage)


def test_chat_input_is_validated(client, sample_csv_bytes):
    c = register(client, "u7@example.com")
    upload_id = c.post("/api/uploads", files={"file": ("s.csv", io.BytesIO(sample_csv_bytes), "text/csv")}).json()["upload_id"]
    assert c.post(f"/api/uploads/{upload_id}/chat", json={"message": ""}).status_code == 422
    assert c.post(f"/api/uploads/{upload_id}/chat", json={"message": "x" * 501}).status_code == 422


def test_delete_removes_upload_and_its_data(client, sample_csv_bytes):
    c = register(client, "u8@example.com")
    upload_id = c.post("/api/uploads", files={"file": ("s.csv", io.BytesIO(sample_csv_bytes), "text/csv")}).json()["upload_id"]
    assert c.delete(f"/api/uploads/{upload_id}").status_code == 204
    assert c.get(f"/api/uploads/{upload_id}").status_code == 404
    assert c.get("/api/uploads").json() == []
