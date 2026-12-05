"""
Recurring payment detection (subscriptions, rent, memberships, bills).

A merchant counts as recurring when it appears at least MIN_OCCURRENCES times and the
gaps between charges fit one cadence (weekly, monthly or yearly) for most of them.
The amount may be fixed (a subscription) or variable (a utility bill); both are reported.

This is a transparent rule-based detector on purpose: each finding can be explained
from its gaps and amounts, and it needs no training data.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

MIN_OCCURRENCES = 3
REGULAR_SHARE = 0.7        # share of gaps that must fit the cadence
AMOUNT_CV_VARIABLE = 0.5   # above this coefficient of variation, the amount is "variable"

# (name, typical gap in days, tolerance in days, charges per month)
CADENCES = [
    ("weekly", 7, 2, 30 / 7),
    ("monthly", 30.5, 4, 1.0),
    ("yearly", 365, 20, 1 / 12),
]

_STOP = {"payment", "pmt", "purchase", "pos", "card", "online", "debit", "transfer", "ach", "the", "inc", "llc"}


def merchant_key(description: str) -> str:
    """Reduce a bank description to its merchant words: 'NETFLIX.COM 4821' -> 'netflix com'."""
    text = re.sub(r"[^a-z ]+", " ", (description or "").lower())
    words = [w for w in text.split() if len(w) > 1 and w not in _STOP]
    return " ".join(words[:3])


def _cadence_for(median_gap: float, gaps: np.ndarray) -> tuple[str, float] | None:
    for name, target, tol, _ in CADENCES:
        if abs(median_gap - target) <= tol:
            fit = float(np.mean(np.abs(gaps - median_gap) <= tol))
            if fit >= REGULAR_SHARE:
                return name, fit
    return None


def detect_recurring(df: pd.DataFrame) -> dict:
    expenses = df[df["amount"] > 0].copy()
    if expenses.empty:
        return {"available": False, "reason": "No expense rows.", "items": [], "monthly_total": 0.0}

    expenses["key"] = expenses["description"].map(merchant_key)
    expenses = expenses[expenses["key"] != ""]
    items = []
    for key, group in expenses.groupby("key"):
        if len(group) < MIN_OCCURRENCES:
            continue
        group = group.sort_values("date")
        dates = group["date"]
        gaps = np.diff(dates.values).astype("timedelta64[D]").astype(float)
        if len(gaps) == 0:
            continue
        cadence = _cadence_for(float(np.median(gaps)), gaps)
        if cadence is None:
            continue
        name, fit = cadence
        amounts = group["amount"].astype(float)
        mean = float(amounts.mean())
        cv = float(amounts.std(ddof=0) / mean) if mean else 0.0
        per_month = next(m for n, _, _, m in CADENCES if n == name)
        median_amount = float(amounts.median())
        last = dates.iloc[-1]
        step = next(t for n, t, _, _ in CADENCES if n == name)
        label = Counter(group["description"].astype(str)).most_common(1)[0][0]
        items.append({
            "merchant": label,
            "cadence": name,
            "occurrences": int(len(group)),
            "regularity": round(fit, 3),
            "typical_amount": round(median_amount, 2),
            "amount_type": "variable" if cv > AMOUNT_CV_VARIABLE else "fixed",
            "monthly_cost": round(median_amount * per_month, 2),
            "last_charged": last.strftime("%Y-%m-%d"),
            "next_expected": (last + pd.Timedelta(days=step)).strftime("%Y-%m-%d"),
        })

    items.sort(key=lambda i: i["monthly_cost"], reverse=True)
    return {
        "available": True,
        "items": items,
        "monthly_total": round(sum(i["monthly_cost"] for i in items), 2),
        "count": len(items),
    }
