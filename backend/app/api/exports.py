"""
Exports: a CSV of every categorised transaction, and a one-page PDF summary.

Both are scoped to the signed-in owner of the upload, like every other upload route.
"""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.api.services import load_results, load_transactions_df
from app.core.db import Upload, User, get_db

router = APIRouter(prefix="/api", tags=["exports"])


def _owned_completed(db: Session, user: User, upload_id: int) -> Upload:
    upload = db.get(Upload, upload_id)
    if upload is None or upload.user_id != user.id:
        raise HTTPException(status_code=404, detail="Upload not found")
    if upload.status != "completed":
        raise HTTPException(status_code=409, detail="Export is available once the analysis has completed.")
    return upload


def _safe_stem(filename: str) -> str:
    stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in filename.rsplit(".", 1)[0])
    return stem[:80] or "analysis"


@router.get("/uploads/{upload_id}/export.csv")
def export_csv(upload_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    upload = _owned_completed(db, user, upload_id)
    df = load_transactions_df(db, upload_id).sort_values("date")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["date", "description", "amount", "category", "unusual"])
    for r in df.itertuples(index=False):
        writer.writerow([
            r.date.strftime("%Y-%m-%d") if r.date is not None and r.date == r.date else "",
            r.description,
            f"{float(r.amount):.2f}",
            r.category or "",
            "yes" if bool(r.is_anomaly) else "no",
        ])
    filename = f"{_safe_stem(upload.filename)}-transactions.csv"
    return Response(
        content=buf.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/uploads/{upload_id}/report.pdf")
def export_pdf(upload_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    upload = _owned_completed(db, user, upload_id)
    results = load_results(db, upload_id)
    pdf = build_pdf(upload.filename, results, datetime.now(timezone.utc))
    filename = f"{_safe_stem(upload.filename)}-report.pdf"
    return Response(
        content=pdf, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def build_pdf(filename: str, results: dict, generated_at: datetime) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    summary = results.get("summary", {})
    recurring = results.get("recurring", {}) or {}
    drift = results.get("drift", {}) or {}
    meta_warnings = results.get("warnings", []) or []

    def money(x) -> str:
        return f"{float(x or 0):,.2f}"

    def table(rows, widths):
        t = Table(rows, colWidths=widths)
        t.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#ede9fe")),
            ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#d4d4d8")),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    story = [
        Paragraph("Spending analysis report", styles["Title"]),
        Paragraph(f"{filename} &middot; generated {generated_at.strftime('%d %B %Y %H:%M')} UTC", styles["Normal"]),
        Spacer(1, 8 * mm),
        Paragraph("Summary", styles["Heading2"]),
        table([
            ["Measure", "Value"],
            ["Transactions", f"{summary.get('total_transactions', 0):,}"],
            ["Total spending", money(summary.get("total_spending"))],
            ["Total income", money(summary.get("total_income"))],
            ["Average expense", money(summary.get("avg_expense"))],
            ["Flagged as unusual", f"{summary.get('num_anomalies', 0):,}"],
        ], [90 * mm, 60 * mm]),
        Spacer(1, 6 * mm),
        Paragraph("Top categories", styles["Heading2"]),
    ]
    cats = (summary.get("category_spending") or [])[:8]
    story.append(table([["Category", "Amount"]] + [[c["category"], money(c["amount"])] for c in cats], [90 * mm, 60 * mm]))

    if recurring.get("available") and recurring.get("items"):
        story += [Spacer(1, 6 * mm), Paragraph(f"Recurring payments: {money(recurring.get('monthly_total'))} per month", styles["Heading2"])]
        rows = [["Merchant", "Cadence", "Monthly"]] + [
            [i["merchant"][:40], i["cadence"], money(i["monthly_cost"])] for i in recurring["items"][:8]
        ]
        story.append(table(rows, [90 * mm, 40 * mm, 30 * mm]))

    if drift.get("available"):
        story += [Spacer(1, 6 * mm), Paragraph("Data check", styles["Heading2"]),
                  Paragraph(f"Spending amounts are <b>{drift.get('status')}</b> compared with the reference data "
                            f"(PSI {float(drift.get('psi') or 0):.3f}).", styles["Normal"])]

    if meta_warnings:
        story += [Spacer(1, 6 * mm), Paragraph("Notes", styles["Heading2"])]
        story += [Paragraph(f"&bull; {w}", styles["Normal"]) for w in meta_warnings[:10]]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm, title="Spending analysis report")
    doc.build(story)
    return buf.getvalue()
