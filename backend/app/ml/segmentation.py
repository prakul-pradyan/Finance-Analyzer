"""
Spending segmentation: K-Means over monthly spending profiles.

Changes from v1: each cluster's top categories are computed from the data
(v1 hardcoded them), and the number of clusters is chosen by silhouette score.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MIN_CLUSTERS = 2
MAX_CLUSTERS = 8
MIN_MONTHS = MIN_CLUSTERS + 1


def segment_spending(df: pd.DataFrame) -> dict:
    expenses = df[df["amount"] > 0].copy()
    if expenses.empty:
        return {"available": False, "reason": "No expense rows to segment."}

    expenses["year_month"] = expenses["date"].dt.to_period("M").astype(str)
    rows = []
    month_categories: dict[str, dict[str, float]] = {}
    for ym, g in expenses.groupby("year_month"):
        cat_totals = (
            g.groupby(g["category"].fillna("Uncategorized").astype(str))["amount"].sum().to_dict()
            if g["category"].notna().any() else {"Uncategorized": float(g["amount"].sum())}
        )
        month_categories[ym] = cat_totals
        rows.append({
            "year_month": ym,
            "total_spending": float(g["amount"].sum()),
            "avg_transaction": float(g["amount"].mean()),
            "spending_variance": float(g["amount"].var()) if len(g) > 1 else 0.0,
            "num_transactions": int(len(g)),
            "top_category_ratio": float(g["category"].value_counts(normalize=True).iloc[0]) if g["category"].notna().any() else 0.0,
            "num_categories": int(g["category"].nunique()),
        })
    profiles = pd.DataFrame(rows)
    if len(profiles) < MIN_MONTHS:
        return {"available": False, "reason": f"Need at least {MIN_MONTHS} months of data (found {len(profiles)})."}

    feature_cols = ["total_spending", "avg_transaction", "spending_variance",
                    "num_transactions", "top_category_ratio", "num_categories"]
    X = StandardScaler().fit_transform(profiles[feature_cols].to_numpy(dtype=float))

    max_k = min(MAX_CLUSTERS, len(profiles) - 1)
    k_range = list(range(MIN_CLUSTERS, max_k + 1))
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X, km.labels_)) if k < len(X) else 0.0)
    best_k = k_range[int(np.argmax(silhouettes))]

    final = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10).fit(X)
    profiles["cluster"] = final.labels_
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    profiles["pca_x"], profiles["pca_y"] = pca[:, 0], pca[:, 1]

    overall_q25 = profiles["total_spending"].quantile(0.25)
    overall_q75 = profiles["total_spending"].quantile(0.75)
    clusters = []
    for c in range(best_k):
        members = profiles[profiles["cluster"] == c]
        avg_total = float(members["total_spending"].mean())
        cat_sum: dict[str, float] = {}
        for ym in members["year_month"]:
            for cat, amt in month_categories[ym].items():
                cat_sum[cat] = cat_sum.get(cat, 0.0) + amt
        top = sorted(cat_sum.items(), key=lambda kv: kv[1], reverse=True)[:3]
        if avg_total > overall_q75:
            label = "High Spender"
        elif avg_total < overall_q25:
            label = "Low Spender"
        else:
            label = "Moderate Spender"
        clusters.append({
            "cluster_id": int(c),
            "label": label,
            "num_months": int(len(members)),
            "avg_total_spending": round(avg_total, 2),
            "avg_transactions": round(float(members["num_transactions"].mean()), 2),
            "avg_transaction_size": round(float(members["avg_transaction"].mean()), 2),
            "top_categories": [{"category": cat, "amount": round(amt, 2)} for cat, amt in top],
            "months": members["year_month"].tolist(),
        })

    return {
        "available": True,
        "best_k": int(best_k),
        "silhouette_score": round(float(silhouette_score(X, final.labels_)) if best_k > 1 else 0.0, 4),
        "elbow": {"k_values": k_range, "inertias": inertias, "silhouettes": silhouettes},
        "cluster_profiles": clusters,
        "points": [
            {
                "x": round(float(r.pca_x), 4), "y": round(float(r.pca_y), 4),
                "cluster": int(r.cluster), "label": r.year_month,
                "total_spending": round(float(r.total_spending), 2),
            }
            for r in profiles.itertuples()
        ],
    }
