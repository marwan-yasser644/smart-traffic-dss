"use client";

import dynamic from "next/dynamic";
import { useMemo, useState } from "react";

import { useDemoTime } from "./DemoTime";
import type { MapPoint } from "./SensorMapLeaflet";
import { Note } from "./ui";
import type { RecommendationsResponse, SensorsResponse, Severity } from "@/lib/types";

const LeafletMap = dynamic(() => import("./SensorMapLeaflet"), {
  ssr: false,
  loading: () => <div className="h-[420px] w-full animate-pulse rounded-lg bg-slate-100" />,
});

// Status colors; every color is paired with a text label in the legend and popup.
const CLASS_COLORS: [string, string][] = [
  ["Free Flow", "#0ca30c"],
  ["Moderate Traffic", "#eda100"],
  ["Heavy Congestion", "#d03b3b"],
  ["No reading", "#898781"],
];
const SEVERITY_COLORS: [Severity, string][] = [
  ["critical", "#b42323"],
  ["high", "#ec835a"],
  ["medium", "#eda100"],
  ["low", "#0ca30c"],
  ["info", "#898781"],
];

type Mode = "class" | "severity";

export function SensorMap({
  sensors,
  recommendations,
  onOpenSensor,
}: {
  sensors: SensorsResponse;
  recommendations: RecommendationsResponse | null;
  onOpenSensor: (id: string) => void;
}) {
  const { health } = useDemoTime();
  const [mode, setMode] = useState<Mode>("class");
  const severityById = useMemo(
    () => new Map((recommendations?.items ?? []).map((r) => [r.sensor_id, r.severity])),
    [recommendations],
  );
  const severityReady = severityById.size > 0;
  const activeMode: Mode = mode === "severity" && severityReady ? "severity" : "class";

  const points = useMemo<MapPoint[]>(() => {
    const classColor = new Map(CLASS_COLORS);
    const sevColor = new Map(SEVERITY_COLORS);
    return sensors.sensors
      .filter((s) => s.latitude !== null && s.longitude !== null && s.latitude !== undefined)
      .map((s) => {
        const cls = s.current_class ?? "No reading";
        const sev = severityById.get(s.sensor_id) ?? null;
        const bySeverity = activeMode === "severity";
        return {
          id: s.sensor_id,
          lat: s.latitude!,
          lon: s.longitude!,
          color: bySeverity ? sevColor.get(sev ?? "info")! : classColor.get(cls)!,
          label: bySeverity ? (sev ?? "—") : cls,
          speed: s.current_speed_mph,
          cls: s.current_class,
          severity: sev,
          cluster: s.cluster,
          excluded: s.excluded_low_quality,
        };
      });
  }, [sensors, severityById, activeMode]);

  if (points.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-slate-300 p-6 text-sm text-slate-600">
        <p className="font-medium">Sensor map unavailable</p>
        <p className="mt-1">
          No official sensor coordinates are loaded
          {health.data ? ` (${health.data.locations_status})` : ""}. Coordinates are never guessed;
          run <code className="rounded bg-slate-100 px-1">python backend/scripts/fetch_sensor_locations.py</code>{" "}
          and restart the API.
        </p>
      </div>
    );
  }

  const legend = activeMode === "class" ? CLASS_COLORS : SEVERITY_COLORS;
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <fieldset className="flex items-center gap-3 text-sm">
          <legend className="sr-only">Color sensors by</legend>
          <span className="text-slate-600">Color by</span>
          {(["class", "severity"] as const).map((m) => (
            <label key={m} className="flex items-center gap-1.5">
              <input
                type="radio"
                name="map-mode"
                value={m}
                checked={activeMode === m}
                disabled={m === "severity" && !severityReady}
                onChange={() => setMode(m)}
              />
              {m === "class" ? "Traffic class" : "Recommendation severity"}
            </label>
          ))}
        </fieldset>
        <ul className="flex flex-wrap gap-3 text-xs text-slate-700" aria-label="Legend">
          {legend.map(([name, color]) => (
            <li key={name} className="flex items-center gap-1.5">
              <span aria-hidden className="inline-block h-3 w-3 rounded-full ring-1 ring-white" style={{ background: color }} />
              <span className="capitalize">{name}</span>
            </li>
          ))}
          <li className="flex items-center gap-1.5">
            <span aria-hidden className="inline-block h-3 w-3 rounded-full border border-dashed border-slate-500" />
            low-quality sensor
          </li>
        </ul>
      </div>
      <LeafletMap points={points} onOpenSensor={onOpenSensor} />
      <Note>
        {points.length} of {sensors.count} sensors at {sensors.timestamp} (timezone unknown).
        Positions come only from the official METR-LA locations file (DCRNN
        graph_sensor_locations.csv, SHA-256 verified). Map data © OpenStreetMap contributors.
      </Note>
    </>
  );
}
