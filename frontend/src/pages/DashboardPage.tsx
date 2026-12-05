import { useEffect, useRef, useState, type DragEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api";
import { errorMessage } from "../auth";
import type { UploadInfo } from "../types";
import { Button } from "../components/Button";

type MappedField = "date" | "amount" | "description";
const FIELD_LABEL: Record<MappedField, string> = { date: "Date", amount: "Amount", description: "Description" };

export function DashboardPage() {
  const [uploads, setUploads] = useState<UploadInfo[] | null>(null);
  const [mapping, setMapping] = useState<Record<MappedField, string>>({ date: "", amount: "", description: "" });
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  async function load() {
    try {
      setUploads(await api.get<UploadInfo[]>("/uploads"));
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  useEffect(() => {
    load();
  }, []);

  // Poll while any analysis is still running.
  useEffect(() => {
    if (!uploads?.some((u) => u.status === "processing")) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [uploads]);

  async function onFile(file: File | undefined) {
    if (!file) return;
    setError(null);
    setUploading(true);
    try {
      const res = await api.upload<{ upload_id: number }>(file, mapping);
      navigate(`/uploads/${res.upload_id}`);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragging(false);
    if (!uploading) onFile(e.dataTransfer.files?.[0]);
  }

  async function remove(id: number) {
    if (!confirm("Delete this upload and all of its analysis?")) return;
    try {
      await api.del(`/uploads/${id}`);
      await load();
    } catch (err) {
      setError(errorMessage(err));
    }
  }

  const completed = uploads?.filter((u) => u.status === "completed") ?? [];
  const totalRows = completed.reduce((s, u) => s + u.num_rows, 0);

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <h1>Analyses</h1>
          <p className="muted">Upload a bank export to see where your money goes.</p>
        </div>
      </header>

      <div className="stats">
        <div className="stat">
          <span className="stat-label">Analyses</span>
          <span className="stat-value">{uploads?.length ?? "–"}</span>
        </div>
        <div className="stat">
          <span className="stat-label">Completed</span>
          <span className="stat-value">{uploads ? completed.length : "–"}</span>
        </div>
        <div className="stat">
          <span className="stat-label">Transactions analysed</span>
          <span className="stat-value">{uploads ? totalRows.toLocaleString() : "–"}</span>
        </div>
      </div>

      <section
        className={`dropzone ${dragging ? "is-dragging" : ""} ${uploading ? "is-busy" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <div className="dropzone-icon" aria-hidden>
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
          </svg>
        </div>
        <div className="dropzone-text">
          <strong>{uploading ? "Uploading…" : "Drop a CSV here"}</strong>
          <span className="muted small">
            Needs <code>date</code> and <code>amount</code> columns. Optional <code>category</code> and <code>description</code>.
          </span>
        </div>
        <label className="btn btn-secondary">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            disabled={uploading}
            onChange={(e) => onFile(e.target.files?.[0])}
            hidden
          />
          Choose file
        </label>
      </section>

      <details className="mapping">
        <summary>Column names (only if your headers are not detected)</summary>
        <div className="mapping-grid">
          {(Object.keys(FIELD_LABEL) as MappedField[]).map((field) => (
            <label key={field}>
              {FIELD_LABEL[field]} column
              <input
                value={mapping[field]}
                onChange={(e) => setMapping({ ...mapping, [field]: e.target.value })}
                placeholder="detected automatically"
                autoComplete="off"
              />
            </label>
          ))}
        </div>
        <p className="hint">Use the exact header from your CSV, for example “Posted Date”. Leave a field empty to auto-detect it.</p>
      </details>

      {error && <div className="alert" role="alert">{error}</div>}

      <section className="card">
        <div className="card-head">
          <h2>Your analyses</h2>
        </div>
        {uploads === null && (
          <div className="skeleton-list" aria-label="Loading analyses" role="status">
            <div className="skeleton" style={{ width: "40%" }} />
            <div className="skeleton" style={{ width: "70%" }} />
            <div className="skeleton" style={{ width: "55%" }} />
          </div>
        )}
        {uploads?.length === 0 && (
          <div className="empty">
            <div className="empty-title">No analyses yet</div>
            <p className="muted">Upload the sample file in the project's <code>data</code> folder to see a full example.</p>
          </div>
        )}
        {uploads && uploads.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>File</th>
                  <th className="right">Rows</th>
                  <th>Status</th>
                  <th>Uploaded</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {uploads.map((u) => (
                  <tr key={u.id}>
                    <td>
                      {u.status === "completed"
                        ? <Link to={`/uploads/${u.id}`} className="strong">{u.filename}</Link>
                        : <span className="strong">{u.filename}</span>}
                    </td>
                    <td className="right">{u.num_rows.toLocaleString()}</td>
                    <td>
                      <span className={`badge badge-${u.status}`}>{u.status}</span>
                      {u.error && <div className="hint error-text">{u.error}</div>}
                    </td>
                    <td className="muted small nowrap">{new Date(u.created_at).toLocaleString()}</td>
                    <td className="right">
                      <Button variant="danger" className="btn-sm" disabled={u.status === "processing"} onClick={() => remove(u.id)}>
                        Delete
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
