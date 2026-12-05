import { useEffect, useState } from "react";
import { api } from "../api";
import { errorMessage } from "../auth";
import { Button } from "./Button";
import { money, pct, sourceLabel } from "../format";
import type { TransactionItem } from "../types";

const PAGE_SIZE = 25;

export function TransactionsTab({ uploadId }: { uploadId: number }) {
  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const [items, setItems] = useState<TransactionItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .get<{ total: number; items: TransactionItem[] }>(`/uploads/${uploadId}/transactions?page=${page}&size=${PAGE_SIZE}`)
      .then((r) => {
        setTotal(r.total);
        setItems(r.items);
      })
      .catch((err) => setError(errorMessage(err)));
  }, [uploadId, page]);

  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <section className="card">
      <div className="row between">
        <h2>Transactions</h2>
        <span className="muted small">{total.toLocaleString()} rows</span>
      </div>
      {error && <div className="alert" role="alert">{error}</div>}
      <table>
        <thead>
          <tr>
            <th>Date</th><th>Description</th><th>Category</th><th>Source</th><th className="right">Amount</th><th>Flag</th>
          </tr>
        </thead>
        <tbody>
          {items.map((t) => (
            <tr key={t.id}>
              <td className="nowrap">{t.date}</td>
              <td>{t.description}</td>
              <td>
                <span className="pill">{t.category}</span>
              </td>
              <td className="small muted" title={t.category_confidence !== null ? `confidence ${pct(t.category_confidence, 0)}` : undefined}>
                {t.category_source ? sourceLabel[t.category_source] ?? t.category_source : "–"}
              </td>
              <td className="right">{money(t.amount)}</td>
              <td>{t.is_anomaly && <span className="badge badge-failed">unusual</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="row between pager">
        <Button variant="secondary" disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</Button>
        <span className="muted small">Page {page} of {pages}</span>
        <Button variant="secondary" disabled={page >= pages} onClick={() => setPage(page + 1)}>Next</Button>
      </div>
    </section>
  );
}
