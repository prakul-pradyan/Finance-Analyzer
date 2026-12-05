import {
  Area, AreaChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { money, pct } from "../format";
import type { Forecast } from "../types";
import { SERIES, CHART } from "../theme";

export function ForecastTab({ forecast }: { forecast: Forecast }) {
  if (!forecast.available) {
    return (
      <section className="card">
        <h2>Forecast unavailable</h2>
        <p className="muted">{forecast.reason}</p>
      </section>
    );
  }

  const bt = forecast.backtest!;
  const conf = forecast.conformal!;
  const models = Object.entries(bt.models).sort((a, b) => a[1].mase - b[1].mase);

  // Stacked area: an invisible base at the lower bound, plus the band width on top.
  const bandData = (forecast.forecast ?? []).map((p) => ({
    date: p.date, predicted: p.predicted, base: p.lower, band: p.upper - p.lower,
  }));

  return (
    <div className="stack-lg">
      <div className="kpis">
        <div className="kpi"><div className="kpi-label">Next {forecast.horizon_days} days</div>
          <div className="kpi-value">{money(forecast.total_predicted_30d)}</div></div>
        <div className="kpi"><div className="kpi-label">Average per day</div>
          <div className="kpi-value">{money(forecast.avg_predicted_daily)}</div></div>
        <div className="kpi"><div className="kpi-label">Selected model</div>
          <div className="kpi-value small-value">{forecast.best_model}</div>
          <div className="kpi-hint">chosen by backtest MASE</div></div>
        <div className="kpi"><div className="kpi-label">90% interval coverage</div>
          <div className="kpi-value">{pct(conf.empirical_coverage)}</div>
          <div className="kpi-hint">target {pct(conf.nominal_coverage, 0)}, measured on held-out folds</div></div>
      </div>

      <section className="card">
        <h2>Daily spending forecast with 90% interval</h2>
        <div className="chart">
          <ResponsiveContainer width="100%" height={300}>
            <AreaChart data={bandData}>
              <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" vertical={false} />
              <XAxis tick={CHART.tick} dataKey="date" minTickGap={24} />
              <YAxis tick={CHART.tick} tickFormatter={(v) => money(v, 0)} width={70} />
              <Tooltip contentStyle={CHART.tooltip} formatter={(v) => money(Number(v))} />
              <Area type="monotone" dataKey="base" stackId="band" stroke="none" fill="transparent" name="lower" />
              <Area type="monotone" dataKey="band" stackId="band" stroke="none" fill={SERIES.band} fillOpacity={0.18} name="90% interval" />
              <Line type="monotone" dataKey="predicted" stroke={SERIES.forecast} strokeWidth={2} dot={false} name="forecast" />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <p className="hint">
          Interval half-width about {money(conf.interval_halfwidth)} per day, from split-conformal calibration on the backtest residuals.
        </p>
      </section>

      <div className="grid-2">
        <section className="card">
          <h2>Backtest: actual vs predicted</h2>
          <p className="muted small">Each point is a held-out day, predicted by a model trained only on earlier data.</p>
          <div className="chart">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={forecast.backtest_series ?? []}>
                <CartesianGrid stroke={CHART.grid} strokeDasharray="3 3" vertical={false} />
                <XAxis tick={CHART.tick} dataKey="date" minTickGap={28} />
                <YAxis tick={CHART.tick} tickFormatter={(v) => money(v, 0)} width={70} />
                <Tooltip contentStyle={CHART.tooltip} formatter={(v) => money(Number(v))} />
                <Line type="monotone" dataKey="actual" stroke={SERIES.compare} dot={false} strokeWidth={1.5} name="actual" />
                <Line type="monotone" dataKey="predicted" stroke={SERIES.predicted} dot={false} strokeWidth={1.5} name="predicted" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card">
          <h2>Model comparison</h2>
          <p className="muted small">
            {bt.folds} walk-forward folds of {forecast.horizon_days} days. MASE below 1 beats the naive forecast.
          </p>
          <table>
            <thead>
              <tr><th>Model</th><th className="right">MAE</th><th className="right">RMSE</th><th className="right">MASE</th></tr>
            </thead>
            <tbody>
              {models.map(([name, m]) => (
                <tr key={name} className={name === forecast.best_model ? "selected" : undefined}>
                  <td>{name}{name === forecast.best_model && <span className="pill">selected</span>}</td>
                  <td className="right">{money(m.mae)}</td>
                  <td className="right">{money(m.rmse)}</td>
                  <td className="right">{m.mase.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>
    </div>
  );
}
