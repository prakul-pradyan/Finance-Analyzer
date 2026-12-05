import { money } from "../format";
import type { Anomaly } from "../types";

export function AnomaliesTab({ anomaly }: { anomaly: Anomaly }) {
  if (!anomaly.available) {
    return (
      <section className="card">
        <h2>Anomalies unavailable</h2>
        <p className="muted">{anomaly.reason}</p>
      </section>
    );
  }
  const flagged = anomaly.flagged ?? [];
  return (
    <div className="stack-lg">
      <section className="card">
        <h2>Unusual transactions</h2>
        <p className="muted small">
          Isolation Forest flags the {anomaly.anomaly_rate}% most isolated expenses ({anomaly.total_anomalies} of{" "}
          {anomaly.total_expense_rows?.toLocaleString()}). A flag is a ranking of unusual spending, not proof of fraud.
          Each row shows the three features that pushed it furthest from normal (SHAP values).
        </p>
        {flagged.length === 0 && <p className="muted">Nothing was flagged.</p>}
        {flagged.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>Date</th><th>Description</th><th className="right">Amount</th><th>Why it was flagged</th>
              </tr>
            </thead>
            <tbody>
              {flagged.slice(0, 100).map((f) => (
                <tr key={f.row_index}>
                  <td className="nowrap">{f.date}</td>
                  <td>
                    {f.description}
                    {f.category && <div className="hint">{f.category}</div>}
                  </td>
                  <td className="right">{money(f.amount)}</td>
                  <td>
                    {f.explanation ? (
                      <div className="chips">
                        {f.explanation.top_features.map((t) => (
                          <span
                            key={t.feature}
                            className={`chip ${t.contribution < 0 ? "chip-up" : "chip-down"}`}
                            title={`SHAP contribution ${t.contribution}`}
                          >
                            {t.feature.replace(/_/g, " ")} = {t.value}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <span className="muted small">–</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}
