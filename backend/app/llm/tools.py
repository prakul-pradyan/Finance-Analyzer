"""
Typed tools the chat assistant may call.

The model never writes SQL. Each tool is a fixed function over one upload's
data, with a JSON schema the model sees. Tools return computed facts; the model
(or the local router) only phrases them. Ownership is enforced before a ToolKit
is built, in the API layer.
"""
from __future__ import annotations

import pandas as pd


class ToolKit:
    def __init__(self, transactions: pd.DataFrame, results: dict[str, dict]):
        """
        transactions: columns date, amount, description, category (final), is_anomaly
        results: dict keyed by kind ('summary', 'anomaly', 'prediction', 'segmentation')
        """
        self.df = transactions.copy()
        self.results = results
        self.expenses = self.df[self.df["amount"] > 0]
        self.income = self.df[self.df["amount"] < 0]

    # ----- tool implementations ------------------------------------------

    def get_summary(self) -> dict:
        exp = self.expenses
        top = None
        if not exp.empty:
            by_cat = exp.groupby(exp["category"].fillna("Uncategorized"))["amount"].sum().sort_values(ascending=False)
            top = str(by_cat.index[0]) if len(by_cat) else None
        return {
            "expense_count": int(len(exp)),
            "total_spending": round(float(exp["amount"].sum()), 2),
            "avg_expense": round(float(exp["amount"].mean()), 2) if len(exp) else 0.0,
            "total_income": round(float(abs(self.income["amount"].sum())), 2),
            "top_category": top,
        }

    def get_spend_by_category(self, category: str | None = None) -> dict:
        exp = self.expenses
        if category:
            sub = exp[exp["category"].fillna("").str.lower() == category.lower()]
            return {"category": category, "amount": round(float(sub["amount"].sum()), 2), "count": int(len(sub))}
        grouped = (
            exp.groupby(exp["category"].fillna("Uncategorized"))["amount"]
            .agg(["sum", "count"]).sort_values("sum", ascending=False)
        )
        return {
            "categories": [
                {"category": str(i), "amount": round(float(r["sum"]), 2), "count": int(r["count"])}
                for i, r in grouped.iterrows()
            ]
        }

    def get_monthly_totals(self) -> dict:
        exp = self.expenses
        if exp.empty:
            return {"months": []}
        monthly = exp.groupby(exp["date"].dt.to_period("M"))["amount"].sum()
        return {"months": [{"month": str(p), "amount": round(float(v), 2)} for p, v in monthly.items()]}

    def list_anomalies(self, limit: int = 5) -> dict:
        a = self.results.get("anomaly", {})
        flagged = a.get("flagged", []) if a.get("available") else []
        limit = max(1, min(int(limit or 5), 20))
        return {
            "total": int(a.get("total_anomalies", 0)) if a.get("available") else 0,
            "anomalies": [
                {"date": f["date"], "description": f["description"], "amount": f["amount"]}
                for f in flagged[:limit]
            ],
        }

    def get_forecast(self) -> dict:
        p = self.results.get("prediction", {})
        if not p.get("available"):
            return {"available": False, "reason": p.get("reason", "No forecast for this upload.")}
        return {
            "available": True,
            "horizon_days": p["horizon_days"],
            "best_model": p["best_model"],
            "total_predicted_30d": p["total_predicted_30d"],
            "avg_predicted_daily": p["avg_predicted_daily"],
            "interval_halfwidth": p["conformal"]["interval_halfwidth"],
            "empirical_coverage": p["conformal"]["empirical_coverage"],
        }

    def get_segments(self) -> dict:
        s = self.results.get("segmentation", {})
        if not s.get("available"):
            return {"clusters": []}
        return {"clusters": [
            {"label": c["label"], "num_months": c["num_months"], "avg_total_spending": c["avg_total_spending"]}
            for c in s["cluster_profiles"]
        ]}

    def search_transactions(self, query: str, limit: int = 10) -> dict:
        q = (query or "").strip().lower()
        limit = max(1, min(int(limit or 10), 25))
        if not q:
            return {"total": 0, "matches": []}
        hits = self.df[self.df["description"].fillna("").str.lower().str.contains(q, regex=False)]
        hits = hits.sort_values("date", ascending=False)
        return {
            "total": int(len(hits)),
            "matches": [
                {"date": d.strftime("%Y-%m-%d"), "description": str(desc), "amount": round(float(a), 2)}
                for d, desc, a in zip(hits["date"].head(limit), hits["description"].head(limit), hits["amount"].head(limit))
            ],
        }

    # ----- dispatch and schemas --------------------------------------------

    def run(self, name: str, args: dict) -> dict:
        try:
            if name == "get_summary":
                return self.get_summary()
            if name == "get_spend_by_category":
                return self.get_spend_by_category(args.get("category"))
            if name == "get_monthly_totals":
                return self.get_monthly_totals()
            if name == "list_anomalies":
                return self.list_anomalies(args.get("limit", 5))
            if name == "get_forecast":
                return self.get_forecast()
            if name == "get_segments":
                return self.get_segments()
            if name == "search_transactions":
                return self.search_transactions(args.get("query", ""), args.get("limit", 10))
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": f"Tool {name} failed: {exc}"}
        return {"error": f"Unknown tool: {name}"}

    def schemas(self) -> list[dict]:
        return TOOL_SCHEMAS


TOOL_SCHEMAS = [
    {"name": "get_summary", "description": "Total spending, expense count, average expense, income and top category for this upload.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_spend_by_category", "description": "Spending per category, or the total for one category if given.",
     "input_schema": {"type": "object", "properties": {"category": {"type": "string"}}}},
    {"name": "get_monthly_totals", "description": "Total spending per calendar month.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "list_anomalies", "description": "The most unusual transactions flagged by the anomaly detector.",
     "input_schema": {"type": "object", "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}}}},
    {"name": "get_forecast", "description": "Spending forecast for the next 30 days, with the chosen model and interval width.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "get_segments", "description": "Spending segments (clusters of months) with their labels.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "search_transactions", "description": "Find transactions whose description contains a term.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                      "required": ["query"]}},
]
