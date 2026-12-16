"use client";

import { createContext, useContext, useMemo, useState, type ReactNode } from "react";

import { addMinutes, compareTs } from "@/lib/format";
import type { Health } from "@/lib/types";
import { useApi } from "@/lib/useApi";

export const DEFAULT_DEMO_TIME = "2012-06-11 08:00:00";

interface DemoTimeState {
  at: string;
  setAt: (ts: string) => void;
  range: [string, string] | null;
  health: ReturnType<typeof useApi<Health>>;
  sensor: string | null;
  setSensor: (id: string | null) => void;
}

const Ctx = createContext<DemoTimeState | null>(null);

export function DemoTimeProvider({ children }: { children: ReactNode }) {
  const health = useApi<Health>("/health");
  const [at, setAtRaw] = useState(DEFAULT_DEMO_TIME);
  const [sensor, setSensor] = useState<string | null>(null);
  const range = health.data?.demo_time_range ?? null;

  const value = useMemo<DemoTimeState>(() => {
    const setAt = (ts: string) => {
      if (!range) return setAtRaw(ts);
      if (compareTs(ts, range[0]) < 0) return setAtRaw(range[0]);
      if (compareTs(ts, range[1]) > 0) return setAtRaw(range[1]);
      setAtRaw(ts);
    };
    return { at, setAt, range, health, sensor, setSensor };
  }, [at, range, health, sensor]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useDemoTime(): DemoTimeState {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useDemoTime must be used inside DemoTimeProvider");
  return ctx;
}

const STEPS: [string, number][] = [
  ["−1 h", -60],
  ["−5 min", -5],
  ["+5 min", 5],
  ["+1 h", 60],
];

export function DemoTimeStepper() {
  const { at, setAt, range } = useDemoTime();
  const atStart = range ? compareTs(at, range[0]) <= 0 : false;
  const atEnd = range ? compareTs(at, range[1]) >= 0 : false;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="text-right">
        <div className="text-[10px] font-medium uppercase tracking-wide text-slate-500">
          Demo time (historical replay, timezone unknown)
        </div>
        <div className="font-mono text-sm font-semibold tabular-nums text-slate-900" aria-live="polite">
          {at}
        </div>
      </div>
      <div className="flex overflow-hidden rounded-lg border border-slate-300 bg-white">
        {STEPS.map(([label, delta]) => {
          const disabled = delta < 0 ? atStart : atEnd;
          return (
            <button
              key={label}
              type="button"
              disabled={disabled}
              onClick={() => setAt(addMinutes(at, delta))}
              className="border-r border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 last:border-r-0 hover:bg-slate-50 disabled:cursor-not-allowed disabled:text-slate-300"
            >
              {label}
            </button>
          );
        })}
      </div>
      <button
        type="button"
        onClick={() => setAt(DEFAULT_DEMO_TIME)}
        className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
      >
        Reset to 08:00
      </button>
    </div>
  );
}
