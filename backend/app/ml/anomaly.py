"""
Anomaly detection with Isolation Forest, explained per transaction with SHAP.

The contamination rate fixes the share of rows flagged (5% by default). The
flags are a ranking of the most unusual expenses, not proof of fraud.
"""
import json

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

RANDOM_STATE = 42
CONTAMINATION = 0.05
MAX_TRAINING_SAMPLES = 10000
MAX_EXPLAINED = 300  # SHAP is computed for at most this many flagged rows
MIN_ROWS = 10


def _feature_frame(expenses: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder | None]:
    cols = ["abs_amount", "weekday", "month", "day_of_month", "is_weekend"]
    X = expenses[cols].astype(float).copy()
    le = None
    if "category" in expenses.columns and expenses["category"].notna().any():
        le = LabelEncoder()
        X["category_encoded"] = le.fit_transform(expenses["category"].fillna("Unknown").astype(str))
    return X, le


def detect_anomalies(df: pd.DataFrame) -> dict:
    expenses = df[df["amount"] > 0].copy()
    if len(expenses) < MIN_ROWS:
        return {"available": False, "reason": f"Need at least {MIN_ROWS} expense rows."}

    X_df, _ = _feature_frame(expenses)
    X = X_df.to_numpy()

    model = IsolationForest(contamination=CONTAMINATION, random_state=RANDOM_STATE, n_estimators=100, n_jobs=1)
    if len(X) > MAX_TRAINING_SAMPLES:
        rng = np.random.RandomState(RANDOM_STATE)
        model.fit(X[rng.choice(len(X), MAX_TRAINING_SAMPLES, replace=False)])
    else:
        model.fit(X)

    labels = model.predict(X)              # 1 normal, -1 anomaly
    scores = model.decision_function(X)    # lower = more anomalous
    flagged_idx = np.where(labels == -1)[0]
    order = flagged_idx[np.argsort(scores[flagged_idx])]

    explanations: dict[int, dict] = {}
    if len(order) > 0:
        try:
            explainer = shap.TreeExplainer(model)
            to_explain = order[:MAX_EXPLAINED]
            sv = explainer.shap_values(X[to_explain])
            sv = np.asarray(sv)
            for row, i in enumerate(to_explain):
                contrib = sv[row]
                top = np.argsort(-np.abs(contrib))[:3]
                explanations[int(i)] = {
                    "top_features": [
                        {
                            "feature": X_df.columns[j],
                            "value": round(float(X[i, j]), 2),
                            "contribution": round(float(contrib[j]), 4),
                        }
                        for j in top
                    ]
                }
        except Exception:
            explanations = {}

    flagged = []
    for i in order:
        row = expenses.iloc[i]
        flagged.append({
            "row_index": int(i),
            "date": row["date"].strftime("%Y-%m-%d"),
            "amount": round(float(row["amount"]), 2),
            "description": str(row.get("description", "")),
            "category": str(row.get("category")) if pd.notna(row.get("category")) else None,
            "score": round(float(scores[i]), 4),
            "explanation": explanations.get(int(i)),
        })

    threshold = float(np.percentile(scores, CONTAMINATION * 100))
    return {
        "available": True,
        "total_expense_rows": int(len(expenses)),
        "total_anomalies": int(len(flagged_idx)),
        "anomaly_rate": round(100 * len(flagged_idx) / len(expenses), 2),
        "threshold": round(threshold, 4),
        "flagged": flagged[:200],
        # Per-row labels and scores, aligned with the expense rows, used to write back to the DB.
        "row_labels": labels.tolist(),
        "row_scores": scores.tolist(),
        "features": list(X_df.columns),
    }


def explanation_json(expl: dict | None) -> str | None:
    return json.dumps(expl) if expl else None
