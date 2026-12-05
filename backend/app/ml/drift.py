"""
Data drift monitoring.

The models were trained and evaluated on a reference sample. When an upload's
spending looks different (for example, much larger amounts), the forecasts and the
anomaly thresholds may no longer hold, so the app says so.

Drift is measured with the population stability index (PSI) on log amounts, binned
by the reference sample's own deciles. Common reading of PSI:
    < 0.10  stable            0.10 to 0.25  moderate            > 0.25  significant
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_PATH = Path(__file__).parent / "reference" / "amount_reference.json"
EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two proportion vectors over the same bins."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    return counts / total if total else np.zeros(len(edges) - 1)


def build_reference(expenses: pd.Series, bins: int = 10) -> dict:
    """Bin edges from the reference sample's deciles of log amounts, plus its proportions."""
    logs = np.log1p(expenses.astype(float).to_numpy())
    inner = np.quantile(logs, np.linspace(0, 1, bins + 1))[1:-1]
    edges = np.concatenate([[-np.inf], inner, [np.inf]])
    proportions = _proportions(logs, edges)
    return {
        "feature": "log1p(expense amount)",
        "edges": [None if not np.isfinite(e) else float(e) for e in edges],
        "proportions": [float(p) for p in proportions],
        "sample_size": int(len(logs)),
    }


def load_reference(path: Path = REFERENCE_PATH) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_drift(df: pd.DataFrame, reference: dict | None = None) -> dict:
    reference = reference or load_reference()
    if reference is None:
        return {"available": False, "reason": "No drift reference is bundled with this build."}
    expenses = df.loc[df["amount"] > 0, "amount"]
    if len(expenses) < 30:
        return {"available": False, "reason": "Too few expense rows to compare distributions (need 30)."}
    edges = np.array([-np.inf if e is None else e for e in reference["edges"]], dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf
    actual = _proportions(np.log1p(expenses.astype(float).to_numpy()), edges)
    score = psi(np.array(reference["proportions"]), actual)
    if score < 0.10:
        status = "stable"
    elif score <= 0.25:
        status = "moderate"
    else:
        status = "significant"
    return {
        "available": True,
        "feature": reference["feature"],
        "psi": round(score, 4),
        "status": status,
        "reference_rows": reference["sample_size"],
        "upload_rows": int(len(expenses)),
        "message": None if status == "stable" else (
            f"Spending amounts differ {status}ly from the reference data the models were built on "
            f"(PSI {score:.2f}). Treat the forecast and anomaly flags with extra care."
        ),
    }
