import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api";
import { errorMessage } from "../auth";
import { providerName } from "../format";
import { AnomaliesTab } from "../components/AnomaliesTab";
import { AssistantTab } from "../components/AssistantTab";
import { ForecastTab } from "../components/ForecastTab";
import { OverviewTab } from "../components/OverviewTab";
import { SegmentsTab } from "../components/SegmentsTab";
import { TransactionsTab } from "../components/TransactionsTab";
import type {
  Anomaly, Categorization, Drift, Forecast, Meta, Recurring, Segmentation, Summary, UploadInfo,
} from "../types";

type Tab = "overview" | "forecast" | "anomalies" | "segments" | "transactions" | "assistant";
const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "forecast", label: "Forecast" },
  { id: "anomalies", label: "Anomalies" },
  { id: "segments", label: "Segments" },
  { id: "transactions", label: "Transactions" },
  { id: "assistant", label: "Assistant" },
];

export interface Analysis {
  summary: Summary;
  forecast: Forecast;
  anomaly: Anomaly;
  segmentation: Segmentation;
  categorization: Categorization;
  meta: Meta;
  // Added after the first release: older uploads do not have these, so they may be null.
  recurring: Recurring | null;
  drift: Drift | null;
}

export function UploadPage() {
  const { id } = useParams();
  const uploadId = Number(id);
  const [info, setInfo] = useState<UploadInfo | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [tab, setTab] = useState<Tab>("overview");
  const [error, setError] = useState<string | null>(null);

  // Poll the status until analysis finishes, then load every result once.
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function tick() {
      try {
        const u = await api.get<UploadInfo>(`/uploads/${uploadId}`);
        if (cancelled) return;
        setInfo(u);
        if (u.status === "processing") {
          timer = setTimeout(tick, 2000);
          return;
        }
        if (u.status === "completed") {
          const get = <T,>(kind: string) => api.get<{ data: T }>(`/uploads/${uploadId}/results/${kind}`).then((r) => r.data);
          const optional = <T,>(kind: string) => get<T>(kind).catch(() => null);
          const [summary, forecast, anomaly, segmentation, categorization, meta, recurring, drift] = await Promise.all([
            get<Summary>("summary"),
            get<Forecast>("prediction"),
            get<Anomaly>("anomaly"),
            get<Segmentation>("segmentation"),
            get<Categorization>("categorization"),
            get<Meta>("meta"),
            optional<Recurring>("recurring"),
            optional<Drift>("drift"),
          ]);
          if (!cancelled) setAnalysis({ summary, forecast, anomaly, segmentation, categorization, meta, recurring, drift });
        }
      } catch (err) {
        if (!cancelled) setError(errorMessage(err));
      }
    }

    tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [uploadId]);

  if (error) {
    return (
      <div className="stack">
        <Link to="/">← Back to uploads</Link>
        <div className="alert" role="alert">{error}</div>
      </div>
    );
  }
  if (!info) return <p className="muted">Loading…</p>;

  if (info.status === "failed") {
    return (
      <div className="stack">
        <Link to="/">← Back to uploads</Link>
        <div className="card">
          <h1>Analysis failed</h1>
          <p className="alert">{info.error ?? "Unknown error."}</p>
          <p className="muted">Check the CSV columns and values, then upload it again.</p>
        </div>
      </div>
    );
  }

  if (!analysis) {
    return (
      <div className="stack-lg" role="status" aria-label={`Analysing ${info.filename}`}>
        <div className="page-head">
          <div>
            <h1>{info.filename}</h1>
            <p className="muted small">Analysing {info.num_rows.toLocaleString()} rows. This usually takes a few seconds.</p>
          </div>
        </div>
        <div className="kpis">
          {[0, 1, 2, 3].map((i) => <div key={i} className="skeleton kpi" />)}
        </div>
        <div className="grid-2">
          <div className="skeleton tall" />
          <div className="skeleton tall" />
        </div>
      </div>
    );
  }

  return (
    <div className="stack-lg">
      <div className="page-head">
        <div>
          <Link to="/">← Uploads</Link>
          <h1>{info.filename}</h1>
          <p className="muted small">
            {info.num_rows.toLocaleString()} rows · categories by {analysis.categorization.provider === "local" ? "classifier + local rules" : `classifier + ${providerName(analysis.categorization.provider)}`}
          </p>
        </div>
        <div className="row">
          <a className="btn btn-secondary btn-sm" href={`/api/uploads/${uploadId}/export.csv`} download>Export CSV</a>
          <a className="btn btn-secondary btn-sm" href={`/api/uploads/${uploadId}/report.pdf`} download>Export PDF</a>
        </div>
      </div>

      {analysis.meta.warnings.length > 0 && (
        <div className="notice" role="status">
          <strong>Notes on this analysis</strong>
          <ul>
            {analysis.meta.warnings.map((w) => <li key={w}>{w}</li>)}
          </ul>
        </div>
      )}

      <nav className="tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            className={tab === t.id ? "tab active" : "tab"}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "overview" && <OverviewTab uploadId={uploadId} analysis={analysis} />}
      {tab === "forecast" && <ForecastTab forecast={analysis.forecast} />}
      {tab === "anomalies" && <AnomaliesTab anomaly={analysis.anomaly} />}
      {tab === "segments" && <SegmentsTab segmentation={analysis.segmentation} />}
      {tab === "transactions" && <TransactionsTab uploadId={uploadId} />}
      {tab === "assistant" && <AssistantTab uploadId={uploadId} />}
    </div>
  );
}
