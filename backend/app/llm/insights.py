"""
Grounded insight reports.

The numbers are computed by the ML pipeline first. The LLM only receives those
facts (plus redacted anomaly descriptions) and turns them into prose. The
prompt forbids new figures, and the bullets are checked for numbers that do not
appear in the facts (see check_grounding).
"""
from __future__ import annotations

import re

from app.core.db import LLMCall
from app.core.pii import redact
from app.llm.providers import PROMPT_VERSION


def build_facts(summary: dict, forecast: dict, anomaly: dict, segmentation: dict) -> dict:
    flagged = [
        {"date": f["date"], "amount": f["amount"], "description": redact(f["description"])}
        for f in anomaly.get("flagged", [])[:5]
    ] if anomaly.get("available") else []
    return {
        "summary": {
            "total_spending": summary["total_spending"],
            "total_income": summary["total_income"],
            "expense_count": summary["expense_count"],
            "avg_expense": summary["avg_expense"],
        },
        "top_categories": summary.get("category_spending", [])[:5],
        "monthly": summary.get("monthly_spending", []),
        "forecast": {
            "available": forecast.get("available", False),
            "best_model": forecast.get("best_model"),
            "total_predicted_30d": forecast.get("total_predicted_30d"),
            "horizon_days": forecast.get("horizon_days"),
            "interval_halfwidth": (forecast.get("conformal") or {}).get("interval_halfwidth"),
        },
        "anomalies": {
            "available": anomaly.get("available", False),
            "total_anomalies": anomaly.get("total_anomalies", 0),
            "anomaly_rate": anomaly.get("anomaly_rate", 0),
            "examples": flagged,
        },
        "segments": [
            {"label": c["label"], "num_months": c["num_months"], "avg_total_spending": c["avg_total_spending"]}
            for c in segmentation.get("cluster_profiles", [])
        ] if segmentation.get("available") else [],
    }


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def check_grounding(bullets: list[str], facts: dict) -> list[str]:
    """Return numbers in the bullets that do not appear in the facts (rounded comparison)."""
    allowed: set[float] = set()

    def collect(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            allowed.add(round(float(x), 0))
            allowed.add(round(float(x), 2))
        elif isinstance(x, dict):
            for v in x.values():
                collect(v)
        elif isinstance(x, list):
            for v in x:
                collect(v)

    collect(facts)
    unknown = []
    for b in bullets:
        # Percentages are derived shares (e.g. 'Dining is 22% of spending'); check the amounts, not these.
        text = re.sub(r"\d+(?:\.\d+)?%", "", b)
        for tok in _NUM.findall(text):
            try:
                val = float(tok.replace(",", ""))
            except ValueError:
                continue
            if val in (0, 1, 2, 3, 4, 5, 30, 90, 100):  # generic counts and percentages
                continue
            if round(val, 0) not in allowed and round(val, 2) not in allowed:
                unknown.append(tok)
    return unknown


def generate_insights(provider, facts: dict, db=None, user_id: int | None = None) -> dict:
    bullets, usage = provider.narrate(facts)
    if db is not None:
        db.add(LLMCall(
            user_id=user_id, purpose="insight", provider=provider.name, model=usage.model,
            prompt_version=PROMPT_VERSION, input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens, latency_ms=usage.latency_ms, cost_usd=0.0,
        ))
    ungrounded = check_grounding(bullets, facts)
    return {"bullets": bullets, "provider": provider.name, "ungrounded_numbers": ungrounded}
