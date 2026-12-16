"use client";

import { useRouter } from "next/navigation";

import { useDemoTime } from "@/components/DemoTime";
import { SensorMap } from "@/components/SensorMap";
import { Async, Card, ClassBadge, Kpi, Note, PageHeader } from "@/components/ui";
import { withQuery } from "@/lib/api";
import { int, num } from "@/lib/format";
import type {
  JsonDocument,
  ModelMetrics,
  OverviewResponse,
  RecommendationsResponse,
  SensorsResponse,
} from "@/lib/types";
import { useApi } from "@/lib/useApi";

export default function OverviewPage() {
  const { at, setSensor } = useDemoTime();
  const router = useRouter();
  const overview = useApi<OverviewResponse>(withQuery("/overview", { at }));
  const metrics = useApi<JsonDocument<ModelMetrics>>("/models/metrics");
  const sensors = useApi<SensorsResponse>(withQuery("/sensors", { at }));
  const recs = useApi<RecommendationsResponse>(withQuery("/recommendations", { at }));
  const openSensor = (id: string) => {
    setSensor(id);
    router.push("/predictions");
  };

  return (
    <>
      <PageHeader
        title="Network overview"
        subtitle="Current traffic state across all sensors at the selected demo time, with active alerts and forecast quality."
      />
      <Async state={overview} label="Loading network state…">
        {(o) => {
          const active = (o.severity_counts.critical ?? 0) + (o.severity_counts.high ?? 0);
          return (
            <>
              <div className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
                <Kpi label="Free Flow" value={int(o.class_counts["Free Flow"])} tone="good" hint="sensors" />
                <Kpi label="Moderate Traffic" value={int(o.class_counts["Moderate Traffic"])} tone="warn" hint="sensors" />
                <Kpi label="Heavy Congestion" value={int(o.class_counts["Heavy Congestion"])} tone="bad" hint="sensors" />
                <Kpi label="No reading" value={int(o.class_counts["No reading"])} hint="missing or suspect" />
                <Kpi
                  label="Active alerts"
                  value={int(active)}
                  tone={active ? "bad" : "good"}
                  hint={`${o.severity_counts.critical} critical · ${o.severity_counts.high} high`}
                />
                <Kpi label="Network mean speed" value={`${num(o.network_mean_speed_mph)} mph`} hint={`${o.sensors_with_reading} of ${o.n_sensors} reporting`} />
              </div>

              <Card title="Sensor map" className="mt-6">
                <Async state={sensors} label="Loading sensor map…">
                  {(sd) => <SensorMap sensors={sd} recommendations={recs.data} onOpenSensor={openSensor} />}
                </Async>
              </Card>

              <div className="mt-6 grid gap-6 xl:grid-cols-3">
                <Card title="Top 10 worst sensors" className="xl:col-span-2">
                  {o.worst_sensors.length === 0 ? (
                    <p className="text-sm text-slate-500">No sensors with a current reading.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-sm">
                        <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                          <tr>
                            <th className="py-2 pr-4">Sensor</th>
                            <th className="py-2 pr-4 text-right">Speed (mph)</th>
                            <th className="py-2 pr-4 text-right">Free-flow (mph)</th>
                            <th className="py-2 pr-4 text-right">Ratio</th>
                            <th className="py-2 pr-4">Class</th>
                            <th className="py-2 pr-4">Cluster</th>
                            <th className="py-2" />
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {o.worst_sensors.map((s) => (
                            <tr key={s.sensor_id}>
                              <td className="py-2 pr-4 font-mono">{s.sensor_id}</td>
                              <td className="py-2 pr-4 text-right tabular-nums">{num(s.current_speed_mph)}</td>
                              <td className="py-2 pr-4 text-right tabular-nums">{num(s.free_flow_speed_mph)}</td>
                              <td className="py-2 pr-4 text-right tabular-nums">{num(s.speed_ratio, 2)}</td>
                              <td className="py-2 pr-4"><ClassBadge cls={s.current_class} /></td>
                              <td className="py-2 pr-4">{s.cluster ?? "—"}</td>
                              <td className="py-2 text-right">
                                <button
                                  type="button"
                                  onClick={() => openSensor(s.sensor_id)}
                                  className="text-xs font-medium text-blue-700 hover:underline"
                                >
                                  Forecast →
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                  <Note>{o.note}</Note>
                </Card>

                <Card title="Forecast accuracy (test period)">
                  <Async state={metrics} label="Loading metrics…">
                    {({ data: m }) => (
                      <ul className="space-y-3 text-sm">
                        {Object.entries(m.forecasting).map(([h, r]) => {
                          const best = Math.min(r.last_value.mae, r.historical_average.mae);
                          const gain = (100 * (best - r.model.mae)) / best;
                          return (
                            <li key={h} className="rounded-lg bg-slate-50 p-3">
                              <div className="font-medium text-slate-900">{h}-minute forecast</div>
                              <div className="mt-1 tabular-nums text-slate-700">
                                Model MAE <strong>{num(r.model.mae, 2)} mph</strong> vs best baseline{" "}
                                {num(best, 2)} mph
                              </div>
                              <div className={`text-xs ${gain > 0 ? "text-emerald-700" : "text-red-700"}`}>
                                {gain > 0 ? `${num(gain)}% lower error` : `${num(-gain)}% higher error`}
                              </div>
                            </li>
                          );
                        })}
                      </ul>
                    )}
                  </Async>
                </Card>
              </div>
            </>
          );
        }}
      </Async>
    </>
  );
}
