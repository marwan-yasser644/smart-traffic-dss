import type { Severity } from "./types";

export const SEVERITY_ORDER: Severity[] = ["critical", "high", "medium", "low", "info"];

// Status colors always ship with a text label (never color alone).
export const SEVERITY_STYLE: Record<Severity, string> = {
  critical: "bg-red-100 text-red-800 ring-red-300",
  high: "bg-orange-100 text-orange-800 ring-orange-300",
  medium: "bg-amber-100 text-amber-900 ring-amber-300",
  low: "bg-emerald-100 text-emerald-800 ring-emerald-300",
  info: "bg-slate-100 text-slate-700 ring-slate-300",
};

export const CLASS_STYLE: Record<string, string> = {
  "Free Flow": "bg-emerald-100 text-emerald-800 ring-emerald-300",
  "Moderate Traffic": "bg-amber-100 text-amber-900 ring-amber-300",
  "Heavy Congestion": "bg-red-100 text-red-800 ring-red-300",
};

export const CHART = {
  blue: "#2a78d6",
  orange: "#eb6834",
  aqua: "#1baf7a",
  yellow: "#eda100",
  magenta: "#e87ba4",
  green: "#008300",
  violet: "#4a3aa7",
  ink: "#0b0b0b",
  muted: "#898781",
  grid: "#e4e3df",
};
export const SERIES = [CHART.blue, CHART.orange, CHART.aqua, CHART.yellow, CHART.magenta];

export const HOUR_LABEL = "Timestamp hour (timezone unknown)";

export function num(v: number | null | undefined, digits = 1): string {
  return v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(digits);
}

export function pct(v: number | null | undefined, digits = 1): string {
  return v === null || v === undefined ? "—" : `${v.toFixed(digits)}%`;
}

export function int(v: number | null | undefined): string {
  return v === null || v === undefined ? "—" : v.toLocaleString("en-US");
}

/** Recall of class ``k`` from a confusion matrix (rows = actual). */
export function recall(cm: number[][], k: number): number {
  const row = cm[k] ?? [];
  const total = row.reduce((a, b) => a + b, 0);
  return total ? row[k] / total : NaN;
}

// Demo timestamps are naive ("YYYY-MM-DD HH:MM:SS"). Arithmetic is done in UTC so no
// local timezone is ever applied.
export function addMinutes(ts: string, minutes: number): string {
  const d = new Date(ts.replace(" ", "T") + "Z");
  d.setUTCMinutes(d.getUTCMinutes() + minutes);
  return d.toISOString().slice(0, 19).replace("T", " ");
}

export function compareTs(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}
