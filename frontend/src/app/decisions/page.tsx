"use client";

import { useState } from "react";

import { useDemoTime } from "@/components/DemoTime";
import { Async, Badge, Card, Empty, Note, PageHeader, SeverityBadge } from "@/components/ui";
import { apiPost, withQuery } from "@/lib/api";
import { SEVERITY_ORDER, num } from "@/lib/format";
import type {
  LogEntry,
  LogResponse,
  LogStatus,
  Recommendation,
  RecommendationsResponse,
  Severity,
} from "@/lib/types";
import { useApi } from "@/lib/useApi";

const STATUS_STYLE: Record<LogStatus, string> = {
  new: "bg-blue-50 text-blue-800 ring-blue-200",
  acknowledged: "bg-emerald-50 text-emerald-800 ring-emerald-200",
  dismissed: "bg-slate-100 text-slate-600 ring-slate-300",
};

export default function DecisionsPage() {
  const [tab, setTab] = useState<"current" | "history">("current");
  return (
    <>
      <PageHeader
        title="Decision center"
        subtitle="Explainable, rule-based recommendations for human operators, sorted by severity and then by how far each sensor is below its free-flow speed. Advisory only."
      />
      <div role="tablist" className="mb-4 flex gap-1 border-b border-slate-200">
        {(["current", "history"] as const).map((t) => (
          <button
            key={t}
            role="tab"
            type="button"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`-mb-px border-b-2 px-4 py-2 text-sm font-medium ${
              tab === t ? "border-slate-900 text-slate-900" : "border-transparent text-slate-500 hover:text-slate-800"
            }`}
          >
            {t === "current" ? "Recommendations" : "History"}
          </button>
        ))}
      </div>
      {tab === "current" ? <Current /> : <History />}
    </>
  );
}

function Current() {
  const { at } = useDemoTime();
  const [severity, setSeverity] = useState<Severity | "">("");
  const [showAll, setShowAll] = useState(false);
  const recs = useApi<RecommendationsResponse>(withQuery("/recommendations", { at, severity }));

  return (
    <Card
      action={
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <label className="flex items-center gap-2">
            <span className="text-slate-600">Severity</span>
            <select
              value={severity}
              onChange={(e) => setSeverity(e.target.value as Severity | "")}
              className="rounded-md border border-slate-300 bg-white px-2 py-1"
            >
              <option value="">All</option>
              {SEVERITY_ORDER.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            onClick={() => setShowAll((v) => !v)}
            className="rounded-md border border-slate-300 px-3 py-1 font-medium text-slate-700 hover:bg-slate-50"
          >
            {showAll ? "Show top 10" : "Show all"}
          </button>
        </div>
      }
      title="Recommendations at demo time"
    >
      <Async state={recs} label="Loading recommendations…">
        {(r) => {
          const items = showAll ? r.items : r.items.slice(0, 10);
          if (!items.length) return <Empty>No recommendations for this filter.</Empty>;
          return (
            <>
              <p className="mb-3 text-xs text-slate-500">
                Showing {items.length} of {r.count} at {r.timestamp}.
              </p>
              <ul className="space-y-3">
                {items.map((item) => (
                  <RecommendationCard key={`${item.timestamp}-${item.sensor_id}`} item={item} />
                ))}
              </ul>
            </>
          );
        }}
      </Async>
    </Card>
  );
}

function RecommendationCard({ item }: { item: Recommendation }) {
  const [status, setStatus] = useState<LogStatus>(item.status ?? "new");
  const [note, setNote] = useState(item.operator_note ?? "");
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function act(action: "ack" | "dismiss") {
    if (!item.log_id) return;
    setBusy(true);
    setError(null);
    try {
      const entry = await apiPost<LogEntry>(`/recommendations/${item.log_id}/${action}`, {
        note: note.trim() || null,
      });
      setStatus(entry.status);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <li className="rounded-lg border border-slate-200 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <SeverityBadge severity={item.severity} />
        <span className="font-mono text-sm font-semibold">{item.sensor_id}</span>
        {item.speed_ratio !== null && item.speed_ratio !== undefined && (
          <span className="text-xs text-slate-500">at {num(item.speed_ratio * 100, 0)}% of free-flow speed</span>
        )}
        {item.confidence === "low" && <Badge className="bg-slate-100 text-slate-600 ring-slate-300">low confidence</Badge>}
        <Badge className={STATUS_STYLE[status]}>{status}</Badge>
      </div>
      <p className="mt-2 text-sm text-slate-800">{item.recommendation}</p>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="mt-2 text-xs font-medium text-blue-700 hover:underline"
      >
        {open ? "Hide why" : "Why?"}
      </button>
      {open && (
        <div className="mt-2 rounded-md bg-slate-50 p-3 text-xs text-slate-700">
          <ul className="list-disc space-y-1 pl-4">
            {item.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
          <div className="mt-2 flex flex-wrap gap-1">
            {item.rules.map((rule) => (
              <code key={rule} className="rounded bg-white px-1.5 py-0.5 ring-1 ring-slate-200">
                {rule}
              </code>
            ))}
          </div>
        </div>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <input
          value={note}
          onChange={(e) => setNote(e.target.value)}
          maxLength={500}
          placeholder="Operator note (optional)"
          aria-label={`Operator note for sensor ${item.sensor_id}`}
          className="min-w-48 flex-1 rounded-md border border-slate-300 px-2 py-1 text-sm"
        />
        <button
          type="button"
          disabled={busy || !item.log_id || status === "acknowledged"}
          onClick={() => act("ack")}
          className="rounded-md bg-emerald-700 px-3 py-1 text-sm font-medium text-white hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          Acknowledge
        </button>
        <button
          type="button"
          disabled={busy || !item.log_id || status === "dismissed"}
          onClick={() => act("dismiss")}
          className="rounded-md border border-slate-300 px-3 py-1 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:text-slate-300"
        >
          Dismiss
        </button>
      </div>
      {error && (
        <p role="alert" className="mt-2 text-xs text-red-700">
          {error}
        </p>
      )}
    </li>
  );
}

function History() {
  const [status, setStatus] = useState<LogStatus | "">("acknowledged");
  const log = useApi<LogResponse>(withQuery("/recommendations/log", { status, limit: "200" }));
  return (
    <Card
      title="Operator action history"
      action={
        <div className="flex items-center gap-2 text-sm">
          <label className="flex items-center gap-2">
            <span className="text-slate-600">Status</span>
            <select
              value={status}
              onChange={(e) => setStatus(e.target.value as LogStatus | "")}
              className="rounded-md border border-slate-300 bg-white px-2 py-1"
            >
              <option value="acknowledged">acknowledged</option>
              <option value="dismissed">dismissed</option>
              <option value="new">new</option>
              <option value="">all</option>
            </select>
          </label>
          <button type="button" onClick={log.reload} className="rounded-md border border-slate-300 px-3 py-1 font-medium hover:bg-slate-50">
            Refresh
          </button>
        </div>
      }
    >
      <Async state={log} label="Loading history…">
        {(l) =>
          l.items.length === 0 ? (
            <Empty>No entries with this status yet.</Empty>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                  <tr>
                    <th className="py-2 pr-3">Updated (UTC)</th>
                    <th className="py-2 pr-3">Demo time</th>
                    <th className="py-2 pr-3">Sensor</th>
                    <th className="py-2 pr-3">Severity</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Recommendation</th>
                    <th className="py-2">Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {l.items.map((e) => (
                    <tr key={e.id} className="align-top">
                      <td className="py-2 pr-3 whitespace-nowrap font-mono text-xs">{e.updated_at.replace("T", " ").slice(0, 19)}</td>
                      <td className="py-2 pr-3 whitespace-nowrap font-mono text-xs">{e.demo_time}</td>
                      <td className="py-2 pr-3 font-mono">{e.sensor_id}</td>
                      <td className="py-2 pr-3"><SeverityBadge severity={e.severity} /></td>
                      <td className="py-2 pr-3"><Badge className={STATUS_STYLE[e.status]}>{e.status}</Badge></td>
                      <td className="py-2 pr-3">{e.recommendation}</td>
                      <td className="py-2 text-slate-600">{e.operator_note ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        }
      </Async>
      <Note>Stored in the local SQLite database (data/app.db); survives API restarts.</Note>
    </Card>
  );
}
