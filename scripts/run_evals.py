"""
Evaluation harness. Writes evals/results.json and docs/evaluation_report.md.

  1. Categorization: classifier-only vs. hybrid (classifier + LLM/rules) on a held-out 30% of
     the sample labels, across confidence thresholds.
  2. Anomaly detection: precision / recall / PR-AUC against the 'UNUSUAL:' descriptions in the
     sample (the only ground-truth signal in the data; the sample is synthetic).
  3. Forecasting: walk-forward backtest errors and empirical interval coverage.
  4. Chat: tool selection and answer correctness on fixed questions, with ground truth
     recomputed directly with pandas (independent of the tools).

The Claude provider is NOT evaluated here, since that requires a paid API key. The local
provider is the default and the one reported. Run:  python scripts/run_evals.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("LLM_PROVIDER", "local")
os.environ.setdefault("ANTHROPIC_API_KEY", "")
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///" + str(ROOT / "data" / "mlflow_evals.db"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score  # noqa: E402

from app.llm.categorize import route_categories  # noqa: E402
from app.llm.providers import CATEGORIES, LocalProvider  # noqa: E402
from app.llm.tools import ToolKit  # noqa: E402
from app.ml.anomaly import detect_anomalies  # noqa: E402
from app.ml.categorizer import train_categorizer  # noqa: E402
from app.ml.forecasting import forecast_spending  # noqa: E402
from app.ml.preprocessing import daily_expense_series, preprocess  # noqa: E402

SAMPLE = ROOT / "data" / "sample_transactions.csv"
EVALS = ROOT / "evals"
DOCS = ROOT / "docs"
SEED = 42
HOLDOUT = 0.30
THRESHOLDS = [0.0, 0.4, 0.6, 0.8, 1.01]  # 1.01 = never trust the classifier (pure LLM/rules)


def eval_categorization(raw: pd.DataFrame) -> dict:
    rng = np.random.RandomState(SEED)
    df, _ = preprocess(raw.assign(is_unusual=raw["description"].str.upper().str.startswith("UNUSUAL")))
    holdout_mask = rng.rand(len(df)) < HOLDOUT
    truth = df.loc[holdout_mask, "category"].to_numpy()

    hidden = df.copy()
    hidden.loc[holdout_mask, "category"] = None  # the classifier must not see these labels
    bundle, metrics = train_categorizer(hidden)
    holdout_df = hidden.loc[holdout_mask]

    rows = []
    for thr in THRESHOLDS:
        provider = LocalProvider()
        out, sources = route_categories(holdout_df, bundle, provider, db=None, threshold=thr)
        pred = out["predicted_category"].to_numpy()
        src = Counter(out["category_source"].tolist())
        llm_rows = sum(v for k, v in src.items() if k in ("local", "claude"))
        rows.append({
            "threshold": thr if thr <= 1 else None,
            "label": "classifier only" if thr == 0.0 else ("LLM/rules only" if thr > 1 else f"hybrid (threshold {thr})"),
            "accuracy": round(float(accuracy_score(truth, pred)), 4),
            "macro_f1": round(float(f1_score(truth, pred, average="macro", zero_division=0)), 4),
            "rows_to_llm": int(llm_rows),
            "sources": dict(src),
        })

    majority = pd.Series(hidden.loc[~holdout_mask, "category"]).mode().iloc[0]
    maj = np.full(len(truth), majority)
    keyword_only = LocalProvider().categorize(list(holdout_df["description"]), CATEGORIES)[0]
    kw_pred = np.array([c if c else "Uncategorized" for c, _ in keyword_only])
    return {
        "holdout_rows": int(holdout_mask.sum()),
        "classes": sorted(set(truth)),
        "majority_baseline": {
            "accuracy": round(float(accuracy_score(truth, maj)), 4),
            "macro_f1": round(float(f1_score(truth, maj, average="macro", zero_division=0)), 4),
        },
        "keyword_rules_only": {
            "accuracy": round(float(accuracy_score(truth, kw_pred)), 4),
            "macro_f1": round(float(f1_score(truth, kw_pred, average="macro", zero_division=0)), 4),
            "coverage": round(float(np.mean(kw_pred != "Uncategorized")), 4),
        },
        "classifier_selection": {
            "best_model": metrics.get("best_model"),
            "comparison": metrics.get("model_comparison"),
        },
        "hybrid_sweep": rows,
    }


def eval_anomaly(raw: pd.DataFrame) -> dict:
    df, _ = preprocess(raw.assign(is_unusual=raw["description"].str.upper().str.startswith("UNUSUAL")))
    res = detect_anomalies(df)
    expenses = df[df["amount"] > 0]
    y_true = expenses["is_unusual"].to_numpy(dtype=bool)
    y_pred = np.array(res["row_labels"]) == -1
    scores = -np.array(res["row_scores"])  # higher = more anomalous
    return {
        "expense_rows": int(len(expenses)),
        "positives": int(y_true.sum()),
        "flagged": int(y_pred.sum()),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "random_baseline_precision": round(float(y_true.mean()), 4),
    }


def eval_forecast(raw: pd.DataFrame) -> dict:
    df, _ = preprocess(raw)
    fc = forecast_spending(daily_expense_series(df))
    return {
        "best_model": fc["best_model"],
        "backtest_folds": fc["backtest"]["folds"],
        "models": fc["backtest"]["models"],
        "nominal_coverage": fc["conformal"]["nominal_coverage"],
        "empirical_coverage": fc["conformal"]["empirical_coverage"],
        "interval_halfwidth": fc["conformal"]["interval_halfwidth"],
    }


def eval_chat(raw: pd.DataFrame) -> dict:
    df, _ = preprocess(raw)
    expenses = df[df["amount"] > 0]
    # Ground truth computed directly, independent of the tools.
    total = round(float(expenses["amount"].sum()), 2)
    dining = round(float(expenses.loc[expenses["category"] == "Dining", "amount"].sum()), 2)
    months = sorted(expenses["date"].dt.to_period("M").astype(str).unique())
    unusual_n = int(df["description"].str.upper().str.startswith("UNUSUAL").sum())

    forecast = forecast_spending(daily_expense_series(df))
    anomaly = detect_anomalies(df.assign(is_anomaly=False))
    tx = df.assign(is_anomaly=False)
    tk = ToolKit(tx[["date", "amount", "description", "category", "is_anomaly"]], {
        "prediction": forecast, "anomaly": anomaly,
    })

    cases = [
        {"q": "What is my total spending?", "tool": "get_summary", "must_contain": f"{total:,.2f}"},
        {"q": "How much did I spend on Dining?", "tool": "get_spend_by_category", "must_contain": f"{dining:,.2f}"},
        {"q": "Show my spending by month", "tool": "get_monthly_totals", "must_contain": months[0]},
        {"q": "Which transactions look unusual?", "tool": "list_anomalies",
         "must_contain": f"{anomaly['total_anomalies']} transactions"},
        {"q": "Forecast my spending for the next month", "tool": "get_forecast", "must_contain": "Forecast for the next"},
        {"q": "Find transactions for Netflix", "tool": "search_transactions", "must_contain": "matching transactions"},
    ]
    lp = LocalProvider()
    results = []
    for c in cases:
        r = lp.chat(c["q"], tk)
        tool_ok = any(t["name"] == c["tool"] for t in r.tool_calls)
        text_ok = c["must_contain"].lower() in r.answer.lower()
        results.append({
            "question": c["q"], "expected_tool": c["tool"], "tool_selected": [t["name"] for t in r.tool_calls],
            "tool_correct": tool_ok, "answer_correct": text_ok, "answer": r.answer,
        })
    return {
        "cases": results,
        "tool_accuracy": round(float(np.mean([r["tool_correct"] for r in results])), 4),
        "answer_accuracy": round(float(np.mean([r["answer_correct"] for r in results])), 4),
        "ground_truth_unusual_rows": unusual_n,
    }


def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(res: dict) -> str:
    c, a, f, ch = res["categorization"], res["anomaly"], res["forecast"], res["chat"]
    parts = [
        "# Evaluation report",
        "",
        f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by `scripts/run_evals.py`. "
        "Dataset: `data/sample_transactions.csv` (synthetic, 1,200 rows). Results on synthetic data show that "
        "the pipeline behaves as designed; they are not a claim about real-world accuracy._",
        "",
        "## 1. Categorization (held-out 30% of labels)",
        "",
        f"Holdout rows: {c['holdout_rows']}. Majority-class baseline macro-F1: **{c['majority_baseline']['macro_f1']}**. "
        f"Keyword rules alone: macro-F1 **{c['keyword_rules_only']['macro_f1']}**, coverage {c['keyword_rules_only']['coverage']:.0%}.",
        "",
        _md_table(["Configuration", "Accuracy", "Macro-F1", "Rows sent to LLM/rules", "Sources"],
                  [[r["label"], r["accuracy"], r["macro_f1"], r["rows_to_llm"],
                    ", ".join(f"{k}: {v}" for k, v in r["sources"].items())] for r in c["hybrid_sweep"]]),
        "",
        f"Selected classifier: **{c['classifier_selection']['best_model']}** (by holdout macro-F1).",
        "",
        "> Caveat: the keyword rules were written after reading the sample's merchant names, so their score is "
        "optimistic. Treat the 'LLM/rules only' row as an upper bound for rules on unseen merchants.",
        "",
        "## 2. Anomaly detection (against `UNUSUAL:` labels)",
        "",
        "> Caveat: only 10 labeled anomalies, so precision and recall are noisy. Precision is capped by design: "
        "the contamination setting flags 5% of rows whatever the data looks like.",
        "",
        _md_table(["Metric", "Value"], [
            ["Expense rows", a["expense_rows"]], ["Labeled anomalies", a["positives"]],
            ["Flagged", a["flagged"]], ["Precision", a["precision"]], ["Recall", a["recall"]],
            ["PR-AUC", a["pr_auc"]], ["Random-baseline precision", a["random_baseline_precision"]],
        ]),
        "",
        "## 3. Forecasting (walk-forward backtest)",
        "",
        _md_table(["Model", "MAE", "RMSE", "MASE (<1 beats naive)"],
                  [[m, v["mae"], v["rmse"], v["mase"]] for m, v in sorted(f["models"].items(), key=lambda kv: kv[1]["mase"])]),
        "",
        f"Folds: {f['backtest_folds']}. Selected: **{f['best_model']}**. Interval nominal coverage "
        f"{f['nominal_coverage']:.0%}, measured leave-one-fold-out coverage **{f['empirical_coverage']:.1%}**, "
        f"half-width about {f['interval_halfwidth']:,.2f} per day.",
        "",
        "## 4. Chat assistant (local provider)",
        "",
        f"Tool selection accuracy: **{ch['tool_accuracy']:.0%}**. Answer correctness vs independently computed ground truth: "
        f"**{ch['answer_accuracy']:.0%}**.",
        "",
        _md_table(["Question", "Expected tool", "Selected", "Correct answer"],
                  [[r["question"], r["expected_tool"], ", ".join(r["tool_selected"]) or "-",
                    "yes" if r["answer_correct"] else "no"] for r in ch["cases"]]),
        "",
        "> Caveat: six hand-written questions, matched by the local router's patterns. This checks the router and "
        "the tool outputs, not open-ended language understanding. The Claude provider is what handles free-form phrasing.",
        "",
        "## 5. Not evaluated here",
        "",
        "- The Claude provider (Haiku for categorization, Sonnet for chat and insights). It needs a paid API key, "
        "so its accuracy and cost are not reported. The code path is covered by unit tests against a fake client.",
        "- Performance on real bank exports, which have messier merchant strings than this synthetic sample.",
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    raw = pd.read_csv(SAMPLE)
    res = {
        "categorization": eval_categorization(raw),
        "anomaly": eval_anomaly(raw),
        "forecast": eval_forecast(raw),
        "chat": eval_chat(raw),
    }
    EVALS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    (EVALS / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (DOCS / "evaluation_report.md").write_text(write_report(res), encoding="utf-8")
    print(json.dumps({
        "categorization_hybrid_0.6_macro_f1": next(r["macro_f1"] for r in res["categorization"]["hybrid_sweep"] if r["threshold"] == 0.6),
        "anomaly_pr_auc": res["anomaly"]["pr_auc"],
        "forecast_coverage": res["forecast"]["empirical_coverage"],
        "chat_answer_accuracy": res["chat"]["answer_accuracy"],
    }, indent=2))


if __name__ == "__main__":
    main()
