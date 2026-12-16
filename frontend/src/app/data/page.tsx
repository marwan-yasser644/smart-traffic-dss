"use client";

import { useDemoTime } from "@/components/DemoTime";
import { Async, Card, Note, PageHeader } from "@/components/ui";
import { int, num, pct } from "@/lib/format";
import type { EdaSummary, JsonDocument, ModelMetrics } from "@/lib/types";
import { useApi } from "@/lib/useApi";

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-1 gap-1 py-2 sm:grid-cols-3">
      <dt className="text-sm text-slate-500">{label}</dt>
      <dd className="text-sm text-slate-900 sm:col-span-2">{children}</dd>
    </div>
  );
}

function Commit({ git }: { git: { commit: string | null; dirty: boolean | null } }) {
  return (
    <span className="font-mono text-xs break-all">
      {git.commit ?? "unknown"} {git.dirty === false ? "(clean)" : git.dirty ? "(uncommitted changes)" : ""}
    </span>
  );
}

export default function DataPage() {
  const { health } = useDemoTime();
  const eda = useApi<JsonDocument<EdaSummary>>("/eda/summary");
  const metrics = useApi<JsonDocument<ModelMetrics>>("/models/metrics");

  return (
    <>
      <PageHeader
        title="Data management"
        subtitle="Dataset provenance, data quality and the preprocessing rules applied before modelling."
      />
      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="Dataset and provenance">
          <Async state={eda} label="Loading provenance…">
            {({ data: e }) => (
              <dl className="divide-y divide-slate-100">
                <Row label="Dataset">METR-LA (Li et al., ICLR 2018) — 207 loop detectors, Los Angeles County highways</Row>
                <Row label="SHA-256">
                  <span className="font-mono text-xs break-all">{e.provenance.dataset_sha256}</span>
                </Row>
                <Row label="Shape">
                  {int(e.full_dataset_descriptive.shape[0])} timestamps × {e.full_dataset_descriptive.shape[1]} sensors (5-minute steps)
                </Row>
                <Row label="Period">
                  {e.full_dataset_descriptive.start} to {e.full_dataset_descriptive.end} (timezone unknown)
                </Row>
                <Row label="EDA generated from"><Commit git={e.provenance.source_git} /></Row>
                {metrics.data && (
                  <Row label="Models generated from"><Commit git={metrics.data.data.provenance.source_git} /></Row>
                )}
                {health.data && (
                  <Row label="Sensor locations">
                    {health.data.locations_available ? "Loaded" : "Not loaded"} — {health.data.locations_status}
                    <div className="text-xs text-slate-500">
                      Official DCRNN graph_sensor_locations.csv; SHA-256 and source URL in data/raw/manifest.json.
                      Used only to place sensors on the map.
                    </div>
                  </Row>
                )}
                {health.data && (
                  <Row label="Model files loaded">
                    {Object.values(health.data.models_available).filter(Boolean).length} of{" "}
                    {Object.keys(health.data.models_available).length}
                  </Row>
                )}
                <Row label="Consistency checks">
                  {Object.entries(e.consistency_checks)
                    .map(([k, v]) => `${k}: ${v.match ? "pass" : "FAIL"}`)
                    .join(" · ")}
                </Row>
              </dl>
            )}
          </Async>
        </Card>

        <Card title="Missing data and outages (raw view)">
          <Async state={eda}>
            {({ data: e }) => {
              const mv = e.full_dataset_descriptive.missingness_raw_view;
              return (
                <>
                  <dl className="divide-y divide-slate-100">
                    <Row label="Zero readings (treated as missing)">
                      {int(mv.raw_zero_count)} ({pct(mv.raw_zero_pct, 4)})
                    </Row>
                    <Row label="Network-wide outages">
                      {int(mv.all_zero_timestamps)} timestamps in {mv.outage_blocks.count} blocks; longest{" "}
                      {mv.outage_blocks.longest_steps} steps ({num((mv.outage_blocks.longest_steps * 5) / 60)} h)
                    </Row>
                    <Row label="Zero % by month">
                      {Object.entries(mv.zero_pct_by_month)
                        .map(([k, v]) => `${k}: ${v.toFixed(2)}%`)
                        .join(" · ")}
                    </Row>
                    <Row label="Zero % by partition">
                      {Object.entries(mv.per_partition)
                        .map(([k, v]) => `${k} ${v.raw_zero_pct.toFixed(2)}%`)
                        .join(" · ")}
                    </Row>
                  </dl>
                  <Note>The test period (June) has more missing data than training.</Note>
                </>
              );
            }}
          </Async>
        </Card>

        <Card title="Excluded and stuck sensors" className="xl:col-span-2">
          <Async state={metrics} label="Loading preprocessing summary…">
            {({ data: m }) => {
              const p = m.preprocessing;
              const flat = eda.data?.data.full_dataset_descriptive.missingness_raw_view.flat_nonzero_runs;
              return (
                <dl className="divide-y divide-slate-100">
                  <Row label="Excluded (low quality)">
                    <span className="font-mono">{p.excluded_sensors.join(", ") || "none"}</span>
                    <div className="text-xs text-slate-500">Rule: {p.missing_rate_rule}</div>
                  </Row>
                  <Row label="Stuck-sensor readings masked">
                    {int(p.flat_readings_masked_total)} readings on {p.sensors_with_flat_runs} sensors (≥ 1 h of identical
                    non-zero values below the {num(p.train_cap_mph)} mph cap)
                    {flat && (
                      <div className="font-mono text-xs text-slate-500">
                        Sensors: {flat.sensors_with_runs_below_cap.join(", ")}
                      </div>
                    )}
                  </Row>
                  <Row label="Gap filling">
                    {p.fill_method}, up to {p.fill_limit_steps} steps ({p.fill_limit_steps * 5} min), limit chosen on the training period
                  </Row>
                  <Row label="Missing after cleaning / filling">
                    {pct(p.clean_missing_pct, 2)} / {pct(p.filled_missing_pct, 2)}
                  </Row>
                  <Row label="Chronological split">
                    {Object.entries(m.partitions)
                      .map(([k, v]) => `${k}: ${int(v.rows)} rows (${v.start.slice(0, 10)} → ${v.end.slice(0, 10)})`)
                      .join(" · ")}
                  </Row>
                </dl>
              );
            }}
          </Async>
        </Card>
      </div>
    </>
  );
}
