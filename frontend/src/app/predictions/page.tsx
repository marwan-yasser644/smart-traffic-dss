"use client";

import type { Data } from "plotly.js";
import { useMemo } from "react";

import { useDemoTime } from "@/components/DemoTime";
import { PlotlyChart } from "@/components/PlotlyChart";
import { Async, Card, ClassBadge, Note, PageHeader, SeverityBadge } from "@/components/ui";
import { withQuery } from "@/lib/api";
import { CHART, num } from "@/lib/format";
import type { ForecastResponse, SensorDetail, SensorsResponse } from "@/lib/types";
import { useApi } from "@/lib/useApi";

export default function PredictionsPage() {
  const { at, sensor, setSensor } = useDemoTime();
  const sensors = useApi<SensorsResponse>(withQuery("/sensors", { at }));

  const options = useMemo(() => {
    const list = sensors.data?.sensors ?? [];
    return [...list].sort((a, b) => a.sensor_id.localeCompare(b.sensor_id));
  }, [sensors.data]);
  // Default: the usable sensor furthest below its free-flow speed at the demo time.
  const worst = useMemo(() => {
    const ranked = (sensors.data?.sensors ?? [])
      .filter((s) => !s.excluded_low_quality && s.current_speed_mph !== null && s.free_flow_speed_mph)
      .sort(
        (a, b) =>
          a.current_speed_mph! / a.free_flow_speed_mph! - b.current_speed_mph! / b.free_flow_speed_mph!,
      );
    return ranked[0]?.sensor_id ?? null;
  }, [sensors.data]);
  const selected = sensor ?? worst ?? options[0]?.sensor_id ?? null;

  const forecast = useApi<ForecastResponse>(
    selected ? withQuery(`/forecast/${selected}`, { at }) : null,
  );
  const detail = useApi<SensorDetail>(selected ? withQuery(`/sensors/${selected}`, { at }) : null);

  return (
    <>
      <PageHeader
        title="Prediction center"
        subtitle="Speed forecasts 15, 30 and 60 minutes ahead with 80% prediction intervals. Actual readings are shown only up to the demo time."
      />
      <Card className="mb-6">
        <label className="flex flex-wrap items-center gap-3 text-sm">
          <span className="font-medium text-slate-700">Sensor</span>
          <select
            value={selected ?? ""}
            onChange={(e) => setSensor(e.target.value)}
            disabled={!options.length}
            className="min-w-56 rounded-md border border-slate-300 bg-white px-3 py-1.5 font-mono text-sm"
          >
            {options.map((s) => (
              <option key={s.sensor_id} value={s.sensor_id}>
                {s.sensor_id}
                {s.excluded_low_quality ? " (low quality)" : ""}
                {s.current_class ? ` — ${s.current_class}` : " — no reading"}
              </option>
            ))}
          </select>
          {sensors.error && <span className="text-red-700">Could not load sensors.</span>}
        </label>
      </Card>

      <div className="grid gap-6 xl:grid-cols-3">
        <Card title={selected ? `Sensor ${selected}: actual vs. forecast` : "Forecast"} className="xl:col-span-2">
          <Async state={forecast} label="Loading forecast…">
            {(f) => <ForecastChart f={f} />}
          </Async>
        </Card>
        <div className="space-y-6">
          <Card title="Forecasts at demo time">
            <Async state={forecast}>
              {(f) => (
                <>
                  <table className="w-full text-sm">
                    <thead className="text-xs uppercase text-slate-500">
                      <tr>
                        <th className="py-1 text-left">Horizon</th>
                        <th className="py-1 pl-3 text-right">Speed</th>
                        <th className="py-1 pl-3 text-right">80% interval</th>
                        <th className="py-1 pl-2 text-left">Forecast-derived class</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 tabular-nums">
                      {f.forecasts.map((p) => (
                        <tr key={p.horizon_min}>
                          <td className="py-2">{p.horizon_min} min</td>
                          <td className="py-2 text-right">{num(p.speed_mph)}</td>
                          <td className="py-2 text-right text-slate-600">
                            {num(p.interval_low_mph)}–{num(p.interval_high_mph)}
                          </td>
                          <td className="py-2 pl-2"><ClassBadge cls={p.forecast_class} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <Note>
                    Forecast-derived class = the sensor&apos;s train-derived thresholds applied to
                    the speed forecast (not a separate classifier output). Test MAE:{" "}
                    {Object.entries(f.test_mae_mph)
                      .map(([h, v]) => `${h} min ${v.toFixed(2)} mph`)
                      .join(" · ")}
                    .
                  </Note>
                </>
              )}
            </Async>
          </Card>
          <Card title="Sensor status">
            <Async state={detail}>
              {(d) => (
                <div className="space-y-3 text-sm">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="tabular-nums">Now: {num(d.current_speed_mph)} mph</span>
                    <ClassBadge cls={d.current_class} />
                    {d.excluded_low_quality && (
                      <span className="text-xs text-amber-800">Low-quality sensor</span>
                    )}
                  </div>
                  <div className="text-xs text-slate-600">
                    Free Flow ≥ {num(d.thresholds.free_flow_min_mph)} mph · Moderate ≥{" "}
                    {num(d.thresholds.moderate_min_mph)} mph · free-flow speed{" "}
                    {num(d.thresholds.free_flow_speed_mph)} mph (train) · cluster {d.cluster ?? "—"}
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <div className="mb-1 flex items-center gap-2">
                      <SeverityBadge severity={d.recommendation.severity} />
                      {d.recommendation.confidence === "low" && (
                        <span className="text-xs text-slate-500">low confidence</span>
                      )}
                    </div>
                    <p>{d.recommendation.recommendation}</p>
                  </div>
                </div>
              )}
            </Async>
          </Card>
        </div>
      </div>
    </>
  );
}

function ForecastChart({ f }: { f: ForecastResponse }) {
  const s = f.series;
  const x = s.map((p) => p.timestamp);
  const f15 = f.forecasts.find((p) => p.horizon_min === 15);
  const lo = f15 && f15.speed_mph !== null && f15.interval_low_mph !== null ? f15.interval_low_mph - f15.speed_mph : null;
  const hi = f15 && f15.speed_mph !== null && f15.interval_high_mph !== null ? f15.interval_high_mph - f15.speed_mph : null;
  const shift = (v: number | null, d: number | null) => (v === null || d === null ? null : v + d);

  const data: Data[] = [];
  if (lo !== null && hi !== null) {
    data.push(
      { x, y: s.map((p) => shift(p.pred_15_mph, hi)), type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      {
        x,
        y: s.map((p) => shift(p.pred_15_mph, lo)),
        type: "scatter",
        mode: "lines",
        fill: "tonexty",
        fillcolor: "rgba(42,120,214,0.15)",
        line: { width: 0 },
        name: "80% interval (15 min)",
        hoverinfo: "skip",
      },
    );
  }
  data.push(
    { x, y: s.map((p) => p.actual_mph), type: "scatter", mode: "lines", name: "Actual", line: { color: CHART.ink, width: 2 }, connectgaps: false },
    { x, y: s.map((p) => p.pred_15_mph), type: "scatter", mode: "lines", name: "Forecast 15 min", line: { color: CHART.blue, width: 1.5 } },
    { x, y: s.map((p) => p.pred_30_mph), type: "scatter", mode: "lines", name: "Forecast 30 min", line: { color: CHART.aqua, width: 1.5, dash: "dot" } },
    { x, y: s.map((p) => p.pred_60_mph), type: "scatter", mode: "lines", name: "Forecast 60 min", line: { color: CHART.orange, width: 1.5, dash: "dash" } },
    {
      x: f.forecasts.map((p) => p.target_timestamp),
      y: f.forecasts.map((p) => p.speed_mph),
      error_y: {
        type: "data",
        symmetric: false,
        array: f.forecasts.map((p) => (p.interval_high_mph ?? 0) - (p.speed_mph ?? 0)),
        arrayminus: f.forecasts.map((p) => (p.speed_mph ?? 0) - (p.interval_low_mph ?? 0)),
        color: CHART.violet,
      },
      type: "scatter",
      mode: "markers",
      marker: { color: CHART.violet, size: 9 },
      name: "Forecasts from demo time (80% interval)",
    },
  );
  return (
    <>
      <PlotlyChart
        ariaLabel="Actual speed and 15, 30, 60 minute forecasts with 80% intervals"
        height={380}
        data={data}
        layout={{
          xaxis: { title: { text: "Timestamp (timezone unknown)" } },
          yaxis: { title: { text: "Speed (mph)" }, rangemode: "tozero" },
          shapes: [
            {
              type: "line",
              x0: f.timestamp,
              x1: f.timestamp,
              yref: "paper",
              y0: 0,
              y1: 1,
              line: { color: CHART.muted, dash: "dot", width: 1 },
            },
          ],
          annotations: [
            { x: f.timestamp, yref: "paper", y: 1, text: "demo time", showarrow: false, yanchor: "bottom", font: { size: 10 } },
          ],
        }}
      />
      <Note>{f.note}</Note>
    </>
  );
}
