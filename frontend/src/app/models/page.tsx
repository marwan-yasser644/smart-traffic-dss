"use client";

import { PlotlyChart } from "@/components/PlotlyChart";
import { Async, Card, Note, PageHeader } from "@/components/ui";
import { CHART, int, num, pct, recall } from "@/lib/format";
import type { ClassMetrics, JsonDocument, ModelMetrics } from "@/lib/types";
import { useApi } from "@/lib/useApi";

const METHODS = [
  ["model", "Gradient boosting (model)", CHART.blue],
  ["last_value", "Last value (baseline)", CHART.orange],
  ["historical_average", "Historical average (baseline)", CHART.aqua],
] as const;

export default function ModelsPage() {
  const metrics = useApi<JsonDocument<ModelMetrics>>("/models/metrics");
  return (
    <>
      <PageHeader
        title="Model evaluation"
        subtitle="All metrics are computed on the held-out test period (2012-06-04 to 06-27); models and thresholds were fitted on the training period only."
      />
      <Async state={metrics} label="Loading metrics…">
        {({ data: m }) => (
          <div className="space-y-6">
            <Forecasting m={m} />
            <Classification m={m} />
          </div>
        )}
      </Async>
    </>
  );
}

function Forecasting({ m }: { m: ModelMetrics }) {
  const horizons = Object.keys(m.forecasting);
  return (
    <div className="grid gap-6 xl:grid-cols-5">
      <Card title="Speed forecasting: MAE by horizon" className="xl:col-span-2">
        <PlotlyChart
          ariaLabel="Forecast mean absolute error by horizon for model and baselines"
          data={METHODS.map(([key, label, color]) => ({
            x: horizons.map((h) => `${h} min`),
            y: horizons.map((h) => m.forecasting[h][key].mae),
            type: "bar",
            name: label,
            marker: { color },
            hovertemplate: "%{x}: %{y:.2f} mph<extra>" + label + "</extra>",
          }))}
          layout={{ barmode: "group", yaxis: { title: { text: "MAE (mph)" }, rangemode: "tozero" }, hovermode: "closest" }}
        />
      </Card>
      <Card title="Forecasting metrics (same test rows for all methods)" className="xl:col-span-3">
        <div className="overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
              <tr>
                <th className="py-2 text-left">Horizon</th>
                <th className="py-2 text-left">Method</th>
                <th className="py-2 pl-4 text-right">MAE</th>
                <th className="py-2 pl-4 text-right">RMSE</th>
                <th className="py-2 pl-4 text-right">MAPE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {horizons.flatMap((h) =>
                METHODS.map(([key, label]) => {
                  const r = m.forecasting[h][key];
                  const isModel = key === "model";
                  return (
                    <tr key={`${h}-${key}`} className={isModel ? "font-semibold" : "text-slate-600"}>
                      <td className="py-1.5">{isModel ? `${h} min` : ""}</td>
                      <td className="py-1.5">{label}</td>
                      <td className="py-1.5 pl-4 text-right">{num(r.mae, 3)}</td>
                      <td className="py-1.5 pl-4 text-right">{num(r.rmse, 3)}</td>
                      <td className="py-1.5 pl-4 text-right">{pct(r.mape_pct, 2)}</td>
                    </tr>
                  );
                }),
              )}
            </tbody>
          </table>
        </div>
        <Note>
          The model has the lowest MAE, RMSE and MAPE at every horizon. 80% interval coverage on
          test:{" "}
          {horizons.map((h) => `${h} min ${pct(m.forecasting[h].interval_test_coverage_pct)}`).join(" · ")}{" "}
          (nominal 80%). Test rows per horizon: {horizons.map((h) => int(m.forecasting[h].model.n)).join(" / ")}.
          MAPE is unreliable at low speeds; MAE and RMSE are the primary metrics.
        </Note>
      </Card>
    </div>
  );
}

function Classification({ m }: { m: ModelMetrics }) {
  const c = m.classification;
  const names = c.class_names;
  const selected = c.candidates[c.selected_candidate].test;
  const rows: [string, ClassMetrics, ClassMetrics | null][] = [
    ...Object.entries(c.candidates).map(([name, v]) => [
      `RandomForest, ${name}${name === c.selected_candidate ? " (selected)" : ""}`,
      v.test,
      v.validation,
    ] as [string, ClassMetrics, ClassMetrics]),
    ["Persistence baseline", c.persistence_baseline, c.persistence_baseline_validation],
  ];
  const rfModerate = recall(selected.confusion_matrix, 1);
  const persistModerate = recall(c.persistence_baseline.confusion_matrix, 1);
  const cm = selected.confusion_matrix;
  const rowPct = cm.map((row) => {
    const t = row.reduce((a, b) => a + b, 0);
    return row.map((v) => (t ? (100 * v) / t : 0));
  });

  return (
    <div className="grid gap-6 xl:grid-cols-5">
      <Card title="Traffic-state classifier: class 15 minutes ahead" className="xl:col-span-3">
        <div className="overflow-x-auto">
          <table className="w-full text-sm tabular-nums">
            <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
              <tr>
                <th className="py-2 text-left">Method</th>
                <th className="py-2 pl-4 text-right">Val. macro-F1</th>
                <th className="py-2 pl-4 text-right">Test accuracy</th>
                <th className="py-2 pl-4 text-right">Test macro-F1</th>
                <th className="py-2 pl-4 text-right">Moderate recall</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map(([label, t, v]) => (
                <tr key={label} className={label.includes("selected") ? "font-semibold" : "text-slate-700"}>
                  <td className="py-1.5">{label}</td>
                  <td className="py-1.5 pl-4 text-right">{v ? num(v.macro_f1, 4) : "—"}</td>
                  <td className="py-1.5 pl-4 text-right">{num(t.accuracy, 4)}</td>
                  <td className="py-1.5 pl-4 text-right">{num(t.macro_f1, 4)}</td>
                  <td className="py-1.5 pl-4 text-right">{pct(100 * recall(t.confusion_matrix, 1))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-950">
          <strong>Honest summary.</strong> The selected classifier (chosen on the validation period,
          never on test) beats persistence on test accuracy ({num(selected.accuracy, 4)} vs{" "}
          {num(c.persistence_baseline.accuracy, 4)}) and macro-F1 ({num(selected.macro_f1, 4)} vs{" "}
          {num(c.persistence_baseline.macro_f1, 4)}), but the gain is small. It detects fewer
          Moderate Traffic periods: recall {pct(100 * rfModerate)} vs {pct(100 * persistModerate)} for
          persistence. Moderate Traffic is a narrow transitional band and is hard for every method.
        </div>
        <Note>
          Labels: {c.rule}. Selection rule: {c.selection_rule}.
        </Note>
      </Card>
      <Card title="Confusion matrix (selected, test)" className="xl:col-span-2">
        <PlotlyChart
          ariaLabel="Confusion matrix of the selected classifier, row percentages"
          height={340}
          data={[
            {
              z: rowPct,
              x: names.map((n) => n.replace(" ", "<br>")),
              y: names,
              type: "heatmap",
              colorscale: [
                [0, "#cde2fb"],
                [1, "#0d366b"],
              ],
              zmin: 0,
              zmax: 100,
              text: cm.map((row, i) => row.map((v, j) => `${rowPct[i][j].toFixed(1)}%<br>(${v.toLocaleString("en-US")})`)) as unknown as string[],
              texttemplate: "%{text}",
              hovertemplate: "Actual %{y}<br>Predicted %{x}<br>%{text}<extra></extra>",
              showscale: false,
            },
          ]}
          layout={{
            xaxis: { title: { text: "Predicted class" }, gridcolor: "rgba(0,0,0,0)" },
            yaxis: { title: { text: "Actual class" }, autorange: "reversed", gridcolor: "rgba(0,0,0,0)" },
            margin: { l: 130, r: 16, t: 16, b: 72 },
            hovermode: "closest",
          }}
        />
        <Note>Row percentages; counts in brackets.</Note>
      </Card>
    </div>
  );
}
