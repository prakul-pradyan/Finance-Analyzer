import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { errorMessage } from "../auth";
import { money, pct, sourceLabel } from "../format";
import type { Analysis } from "../pages/UploadPage";
import type { Insights } from "../types";
import { Kpi } from "./Kpi";
import { Button } from "./Button";
import { SERIES, seriesColor, CHART } from "../theme";


export function OverviewTab({ uploadId, analysis }: { uploadId: number; analysis: Analysis }) {
  const { summary, categorization, anomaly } = analysis;
  const [insights, setInsights] = useState<Insights | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadInsights() {
    setBusy(true);
    setError(null);
    try {
      setInsights(await api.post<Insights>(`/uploads/${uploadId}/insights`));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  const sources = Object.entries(categorization.source_counts).sort((a, b) => b[1] - a[1]);
  const totalRows = sources.reduce((s, [, n]) => s + n, 0);

  return (
    <div className="stack-lg">
      <div className="kpis">
        <Kpi label="Total spending" value={money(summary.total_spending)} />
        <Kpi label="Expenses" value={summary.expense_count.toLocaleString()} />
        <Kpi label="Average expense" value={money(summary.avg_expense)} />
        <Kpi label="Income" value={money(summary.total_income)} />
        <Kpi label="Flagged unusual" value={String(anomaly.total_anomalies ?? 0)} hint={anomaly.anomaly_rate !== undefined ? `${anomaly.anomaly_rate}% of expenses` : undefined} />
      </div>

      <div className="grid-2">
        <section className="card">
          <h2>Monthly spending</h2>
          <div className="chart">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={summary.monthly_spending}>
                <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" vertical={false} />
                <XAxis tick={CHART.tick} dataKey="month" />
                <YAxis tick={CHART.tick} tickFormatter={(v) => money(v, 0)} width={70} />
                <Tooltip cursor={CHART.cursor} contentStyle={CHART.tooltip} formatter={(v) => money(Number(v))} />
                <Bar dataKey="amount" fill={SERIES.primary} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card">
          <h2>Spending by category</h2>
          <div className="chart">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={summary.category_spending.slice(0, 8)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" horizontal={false} />
                <XAxis tick={CHART.tick} type="number" tickFormatter={(v) => money(v, 0)} />
                <YAxis tick={CHART.tick} type="category" dataKey="category" width={110} />
                <Tooltip cursor={CHART.cursor} contentStyle={CHART.tooltip} formatter={(v) => money(Number(v))} />
                <Bar dataKey="amount" radius={[0, 4, 4, 0]}>
                  {summary.category_spending.slice(0, 8).map((_, i) => <Cell key={i} fill={seriesColor(i)} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      <div className="grid-2">
        <section className="card">
          <div className="row between">
            <h2>Insights</h2>
            <Button variant="primary" loading={busy} onClick={loadInsights}>Generate insights</Button>
          </div>
          <p className="muted small">Every figure is computed by the ML pipeline first; the writer only phrases them.</p>
          {error && <div className="alert" role="alert">{error}</div>}
          {insights && (
            <>
              <ul className="bullets">
                {insights.bullets.map((b, i) => <li key={i}>{b}</li>)}
              </ul>
              <p className="hint">
                Written by {insights.provider === "claude" ? "Claude" : "local templates"}
                {insights.ungrounded_numbers.length > 0 && ` · ${insights.ungrounded_numbers.length} number(s) could not be traced to the data`}
              </p>
            </>
          )}
        </section>

        <section className="card">
          <h2>How categories were assigned</h2>
          {categorization.skipped && <p className="muted small">{categorization.skipped}</p>}
          {categorization.best_model && (
            <p className="small">
              Classifier: <strong>{categorization.best_model}</strong>, held-out macro-F1{" "}
              <strong>{categorization.holdout_macro_f1?.toFixed(3)}</strong>
              {categorization.majority_baseline && (
                <> (majority-class baseline {categorization.majority_baseline.macro_f1.toFixed(3)})</>
              )}
              .
            </p>
          )}
          <ul className="source-list">
            {sources.map(([src, n]) => (
              <li key={src}>
                <span>{sourceLabel[src] ?? src}</span>
                <span className="bar"><span style={{ width: `${(100 * n) / Math.max(totalRows, 1)}%` }} /></span>
                <span className="muted small">{n} ({pct(n / Math.max(totalRows, 1), 0)})</span>
              </li>
            ))}
          </ul>
        </section>
      </div>

      <section className="card">
        <h2>Most recent transactions</h2>
        <table>
          <thead>
            <tr><th>Date</th><th>Description</th><th>Category</th><th className="right">Amount</th></tr>
          </thead>
          <tbody>
            {summary.recent_transactions.map((t, i) => (
              <tr key={i}>
                <td>{t.date}</td>
                <td>{t.description}</td>
                <td><span className="pill">{t.category}</span></td>
                <td className="right">{money(t.amount)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
