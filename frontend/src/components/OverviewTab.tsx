import { useEffect, useState, type FormEvent } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { errorMessage } from "../auth";
import { money, pct, providerName, sourceLabel } from "../format";
import type { Analysis } from "../pages/UploadPage";
import type { Insights, Recurring, Drift } from "../types";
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
                Written by {insights.provider === "local" ? "local templates" : providerName(insights.provider)}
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

      <BudgetsCard uploadId={uploadId} categories={summary.category_spending.map((c) => c.category)} />

      {(analysis.recurring?.available || analysis.drift?.available) && (
        <div className="grid-2">
          {analysis.recurring?.available && <RecurringCard recurring={analysis.recurring} />}
          {analysis.drift?.available && <DriftCard drift={analysis.drift} />}
        </div>
      )}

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

function RecurringCard({ recurring }: { recurring: Recurring }) {
  return (
    <section className="card">
      <div className="row between">
        <h2>Recurring payments</h2>
        <span className="pill">{money(recurring.monthly_total)} / month</span>
      </div>
      {recurring.items.length === 0 ? (
        <p className="muted small">No payments repeat on a regular weekly, monthly or yearly cycle.</p>
      ) : (
        <table>
          <thead>
            <tr><th>Merchant</th><th>Cadence</th><th className="right">Monthly</th><th>Next expected</th></tr>
          </thead>
          <tbody>
            {recurring.items.map((r) => (
              <tr key={r.merchant}>
                <td>
                  {r.merchant}
                  <div className="hint">{r.occurrences} charges · {r.amount_type} amount</div>
                </td>
                <td className="small">{r.cadence}</td>
                <td className="right">{money(r.monthly_cost)}</td>
                <td className="small nowrap">{r.next_expected}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function DriftCard({ drift }: { drift: Drift }) {
  const tone = drift.status === "significant" ? "badge-failed" : drift.status === "moderate" ? "badge-processing" : "badge-completed";
  return (
    <section className="card">
      <div className="row between">
        <h2>Data check</h2>
        <span className={`badge ${tone}`}>{drift.status}</span>
      </div>
      <p className="small">
        Spending amounts compared with the reference data the models were built on.
      </p>
      <ul className="plain small">
        <li>Population stability index: <strong>{drift.psi?.toFixed(3)}</strong> (below 0.10 is stable, above 0.25 is significant)</li>
        <li>Reference sample: {drift.reference_rows?.toLocaleString()} expenses · this file: {drift.upload_rows?.toLocaleString()} expenses</li>
      </ul>
      {drift.message && <p className="notice small" style={{ marginTop: "var(--s3)" }}>{drift.message}</p>}
    </section>
  );
}

interface BudgetItem {
  id: number;
  category: string;
  monthly_limit: number;
  spent: number;
  ratio: number;
  status: "ok" | "near" | "over";
  remaining: number;
}

interface BudgetStatus {
  month: string | null;
  items: BudgetItem[];
}

const BUDGET_TONE: Record<BudgetItem["status"], { badge: string; label: string }> = {
  ok: { badge: "badge-completed", label: "On track" },
  near: { badge: "badge-processing", label: "Near limit" },
  over: { badge: "badge-failed", label: "Over" },
};

function BudgetsCard({ uploadId, categories }: { uploadId: number; categories: string[] }) {
  const [data, setData] = useState<BudgetStatus | null>(null);
  const [category, setCategory] = useState("");
  const [limit, setLimit] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setData(await api.get<BudgetStatus>(`/uploads/${uploadId}/budget-status`));
  }

  useEffect(() => {
    load().catch((err) => setError(errorMessage(err)));
  }, [uploadId]);

  async function save(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.put("/budgets", { category: category.trim(), monthly_limit: Number(limit) });
      setCategory("");
      setLimit("");
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: number) {
    setError(null);
    try {
      await api.del(`/budgets/${id}`);
      await load();
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  return (
    <section className="card">
      <div className="row between">
        <h2>Budgets</h2>
        {data?.month && <span className="pill">{data.month}</span>}
      </div>
      <p className="muted small">Monthly limits per category, measured against the latest month in this file.</p>

      {data === null && !error && <div className="skeleton-list" role="status" aria-label="Loading budgets"><div className="skeleton" style={{ width: "70%" }} /></div>}

      {data && data.items.length === 0 && (
        <p className="muted small">No budgets yet. Add a monthly limit below to track a category.</p>
      )}

      {data && data.items.length > 0 && (
        <ul className="plain budget-list">
          {data.items.map((b) => (
            <li key={b.id} className="budget-row">
              <div className="row between">
                <span className="strong">{b.category}</span>
                <span className="small">
                  {money(b.spent)} of {money(b.monthly_limit)}
                  <span className={`badge ${BUDGET_TONE[b.status].badge}`} style={{ marginLeft: "var(--s2)" }}>
                    {BUDGET_TONE[b.status].label}
                  </span>
                </span>
              </div>
              <div className="row between" style={{ marginTop: "var(--s2)" }}>
                <span className={`bar budget-${b.status}`} style={{ flex: 1 }}>
                  <span style={{ width: `${Math.min(b.ratio, 1) * 100}%` }} />
                </span>
                <Button variant="ghost" className="btn-sm" onClick={() => remove(b.id)} aria-label={`Remove the ${b.category} budget`}>
                  Remove
                </Button>
              </div>
            </li>
          ))}
        </ul>
      )}

      <form onSubmit={save} className="budget-form" aria-label="Add or update a budget">
        <label>
          Category
          <input list="budget-categories" required value={category} onChange={(e) => setCategory(e.target.value)} placeholder="e.g. Dining" maxLength={64} />
          <datalist id="budget-categories">
            {categories.map((c) => <option key={c} value={c} />)}
          </datalist>
        </label>
        <label>
          Monthly limit
          <input type="number" min="1" step="1" required value={limit} onChange={(e) => setLimit(e.target.value)} placeholder="200" />
        </label>
        <Button type="submit" variant="primary" loading={busy}>Save budget</Button>
      </form>
      {error && <div className="alert" role="alert" style={{ marginTop: "var(--s3)" }}>{error}</div>}
    </section>
  );
}
