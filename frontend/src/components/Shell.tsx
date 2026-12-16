"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

import { DemoTimeProvider, DemoTimeStepper, useDemoTime } from "./DemoTime";

const NAV = [
  { href: "/", label: "Overview" },
  { href: "/patterns", label: "Pattern Explorer" },
  { href: "/predictions", label: "Prediction Center" },
  { href: "/decisions", label: "Decision Center" },
  { href: "/models", label: "Model Evaluation" },
  { href: "/data", label: "Data Management" },
];

function ApiStatus() {
  const { health } = useDemoTime();
  const ok = !!health.data && !health.error;
  const text = health.loading ? "Connecting…" : ok ? "API connected" : "API unavailable";
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-slate-600">
      <span
        aria-hidden
        className={`h-2 w-2 rounded-full ${health.loading ? "bg-slate-400" : ok ? "bg-emerald-500" : "bg-red-500"}`}
      />
      {text}
    </span>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  return (
    <DemoTimeProvider>
      <div className="flex min-h-screen flex-col bg-slate-50 lg:flex-row">
        <aside className="border-b border-slate-200 bg-slate-900 text-slate-100 lg:w-60 lg:shrink-0 lg:border-b-0">
          <div className="lg:sticky lg:top-0">
          <div className="px-5 py-4">
            <div className="text-lg font-semibold tracking-tight">STCP-DSS</div>
            <div className="text-xs text-slate-400">Traffic decision support</div>
          </div>
          <nav aria-label="Sections" className="flex gap-1 overflow-x-auto px-3 pb-3 lg:flex-col lg:overflow-visible">
            {NAV.map((item) => {
              const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className={`whitespace-nowrap rounded-md px-3 py-2 text-sm font-medium ${
                    active ? "bg-slate-700 text-white" : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>
          </div>
        </aside>
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-10 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/90 px-6 py-3 backdrop-blur">
            <ApiStatus />
            <DemoTimeStepper />
          </header>
          <main className="flex-1 px-6 py-6">{children}</main>
          <footer className="border-t border-slate-200 bg-white px-6 py-4 text-xs text-slate-500">
            Recommendations are advisory only, for human operators. This system controls no real
            traffic signals or infrastructure. Data: METR-LA (2012) historical replay; timestamps
            have no timezone.
          </footer>
        </div>
      </div>
    </DemoTimeProvider>
  );
}
