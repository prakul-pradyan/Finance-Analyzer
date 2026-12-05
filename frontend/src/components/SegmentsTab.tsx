import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { money } from "../format";
import { seriesColor, CHART } from "../theme";
import type { Segmentation } from "../types";


export function SegmentsTab({ segmentation }: { segmentation: Segmentation }) {
  if (!segmentation.available) {
    return (
      <section className="card">
        <h2>Segments unavailable</h2>
        <p className="muted">{segmentation.reason}</p>
      </section>
    );
  }
  const clusters = segmentation.cluster_profiles ?? [];
  const points = segmentation.points ?? [];

  return (
    <div className="stack-lg">
      <section className="card">
        <h2>Spending segments</h2>
        <p className="muted small">
          K-Means on monthly spending profiles. Chose {segmentation.best_k} segments by silhouette score
          ({segmentation.silhouette_score?.toFixed(2)}). The chart is a 2-D projection (PCA) of each month.
        </p>
        <div className="chart">
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart>
              <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" />
              <XAxis type="number" dataKey="x" name="PC1" tick={false} />
              <YAxis type="number" dataKey="y" name="PC2" tick={false} width={20} />
              <Tooltip contentStyle={CHART.tooltip}
                cursor={{ strokeDasharray: "3 3" }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const p = payload[0].payload as { label: string; total_spending: number; cluster: number };
                  return (
                    <div className="tooltip">
                      <strong>{p.label}</strong>
                      <div>{money(p.total_spending)}</div>
                      <div className="muted small">segment {p.cluster + 1}</div>
                    </div>
                  );
                }}
              />
              {clusters.map((c) => (
                <Scatter
                  key={c.cluster_id}
                  name={c.label}
                  data={points.filter((p) => p.cluster === c.cluster_id)}
                  fill={seriesColor(c.cluster_id)}
                />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </section>

      <div className="grid-3">
        {clusters.map((c) => (
          <section key={c.cluster_id} className="card">
            <div className="row between">
              <h3 style={{ color: seriesColor(c.cluster_id) }}>{c.label}</h3>
              <span className="pill">{c.num_months} months</span>
            </div>
            <p className="small">Average monthly spend <strong>{money(c.avg_total_spending)}</strong></p>
            <p className="small muted">{c.avg_transactions.toFixed(0)} transactions a month, average {money(c.avg_transaction_size)}</p>
            <h4>Top categories</h4>
            <ul className="plain">
              {c.top_categories.map((t) => (
                <li key={t.category} className="row between small">
                  <span>{t.category}</span><span>{money(t.amount, 0)}</span>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </div>
  );
}
