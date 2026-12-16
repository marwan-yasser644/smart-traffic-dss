"use client";

import { PlotlyChart } from "@/components/PlotlyChart";
import { Async, Card, Note, PageHeader } from "@/components/ui";
import { API_URL } from "@/lib/api";
import { CHART, HOUR_LABEL, SERIES, num } from "@/lib/format";
import type { ClustersResponse, EdaSummary, JsonDocument } from "@/lib/types";
import { useApi } from "@/lib/useApi";

const HOURS = Array.from({ length: 24 }, (_, h) => h);
const FIGURES = [
  ["eda/06_heatmap_mean_speed.png", "Mean network speed by timestamp weekday and hour"],
  ["eda/05_hourly_by_weekday.png", "Hourly profile per timestamp weekday"],
  ["eda/14_correlation_heatmaps.png", "Sensor correlation: ordinary vs. deseasonalized"],
];

export default function PatternsPage() {
  const clusters = useApi<ClustersResponse>("/clusters");
  const eda = useApi<JsonDocument<EdaSummary>>("/eda/summary");

  return (
    <>
      <PageHeader
        title="Pattern explorer"
        subtitle="Recurring congestion patterns: K-Means clusters of sensor daily profiles (training period) and descriptive time patterns from the exploratory analysis."
      />
      <div className="grid gap-6 xl:grid-cols-3">
        <Card title="Cluster daily profiles" className="xl:col-span-2">
          <Async state={clusters} label="Loading clusters…">
            {(c) => (
              <>
                <PlotlyChart
                  ariaLabel="Mean speed by timestamp hour for each cluster"
                  data={c.clusters.map((cl, i) => ({
                    x: HOURS,
                    y: cl.hourly_profile_mph,
                    type: "scatter",
                    mode: "lines",
                    name: `Cluster ${cl.cluster} (n=${cl.n_sensors})`,
                    line: { color: SERIES[i % SERIES.length], width: 2 },
                  }))}
                  layout={{
                    xaxis: { title: { text: HOUR_LABEL }, dtick: 2 },
                    yaxis: { title: { text: "Mean speed (mph)" } },
                  }}
                />
                <Note>{c.note}</Note>
              </>
            )}
          </Async>
        </Card>
        <Card title="Cluster summary">
          <Async state={clusters}>
            {(c) => (
              <>
                <table className="w-full text-sm">
                  <thead className="text-xs uppercase text-slate-500">
                    <tr>
                      <th className="py-1 text-left">Cluster</th>
                      <th className="py-1 text-right">Sensors</th>
                      <th className="py-1 text-right">Mean</th>
                      <th className="py-1 text-right">Slowest hour</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {c.clusters.map((cl) => (
                      <tr key={cl.cluster}>
                        <td className="py-1.5">{cl.cluster}</td>
                        <td className="py-1.5 text-right">{cl.n_sensors}</td>
                        <td className="py-1.5 text-right">{num(cl.mean_speed_mph)} mph</td>
                        <td className="py-1.5 text-right">
                          {cl.min_hour}:00 ({num(cl.min_hour_speed_mph)})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <Note>
                  k = {c.k}, chosen by silhouette score:{" "}
                  {Object.entries(c.silhouette_by_k)
                    .map(([k, v]) => `k=${k}: ${v.toFixed(3)}`)
                    .join(", ")}
                  . A silhouette near 0.33 means moderately separated, overlapping groups.
                </Note>
              </>
            )}
          </Async>
        </Card>

        <Card title="Network speed by timestamp hour" className="xl:col-span-2">
          <Async state={eda} label="Loading EDA summary…">
            {({ data }) => {
              const t = data.full_dataset_descriptive.temporal;
              return (
                <PlotlyChart
                  ariaLabel="Network mean speed by timestamp hour, all days and weekdays"
                  data={[
                    {
                      x: t.hourly_profile.map((p) => p.key),
                      y: t.hourly_profile.map((p) => p.mean),
                      type: "scatter",
                      mode: "lines",
                      name: "All days",
                      line: { color: CHART.blue, width: 2 },
                    },
                    {
                      x: t.hourly_profile_weekdays_only.map((p) => p.key),
                      y: t.hourly_profile_weekdays_only.map((p) => p.mean),
                      type: "scatter",
                      mode: "lines",
                      name: "Weekdays only",
                      line: { color: CHART.orange, width: 2, dash: "dash" },
                    },
                  ]}
                  layout={{
                    xaxis: { title: { text: HOUR_LABEL }, dtick: 2 },
                    yaxis: { title: { text: "Network mean speed (mph)" } },
                  }}
                />
              );
            }}
          </Async>
        </Card>
        <Card title="By timestamp weekday">
          <Async state={eda}>
            {({ data }) => {
              const w = data.full_dataset_descriptive.temporal.weekday_profile;
              return (
                <>
                  <PlotlyChart
                    ariaLabel="Network mean speed by timestamp weekday"
                    height={280}
                    data={[
                      {
                        x: w.map((d) => d.weekday),
                        y: w.map((d) => d.mean),
                        type: "scatter",
                        mode: "markers",
                        marker: { color: CHART.blue, size: 10 },
                        name: "Mean",
                        hovertemplate: "%{x}: %{y:.1f} mph<extra></extra>",
                      },
                    ]}
                    layout={{
                      yaxis: { title: { text: "Mean speed (mph)" } },
                      xaxis: { title: { text: "Timestamp weekday (timezone unknown)" } },
                      showlegend: false,
                    }}
                  />
                  <Note>
                    Descriptive, full dataset; {w[0]?.n_days} days per weekday. The y-axis does not
                    start at zero.
                  </Note>
                </>
              );
            }}
          </Async>
        </Card>
      </div>

      <h2 className="mt-8 mb-3 text-base font-semibold text-slate-900">Selected EDA figures</h2>
      <div className="grid gap-6 lg:grid-cols-2">
        {FIGURES.map(([src, caption]) => (
          <figure key={src} className="rounded-xl border border-slate-200 bg-white p-3 shadow-sm">
            {/* eslint-disable-next-line @next/next/no-img-element -- static PNG served by the API */}
            <img src={`${API_URL}/figures/${src}`} alt={caption} className="w-full" loading="lazy" />
            <figcaption className="mt-2 text-xs text-slate-500">{caption}</figcaption>
          </figure>
        ))}
      </div>
      <Note>
        All hours and weekdays refer to stored timestamps; the timezone is unknown, so no period is
        labelled as local rush hour.
      </Note>
    </>
  );
}
