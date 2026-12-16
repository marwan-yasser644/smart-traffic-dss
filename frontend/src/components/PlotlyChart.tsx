"use client";

import dynamic from "next/dynamic";
import type { Data, Layout } from "plotly.js";

import { CHART } from "@/lib/format";

// Plotly reads `window` on import, so it is loaded only in the browser.
const Plot = dynamic(
  async () => {
    const [{ default: Plotly }, { default: createPlotlyComponent }] = await Promise.all([
      import("plotly.js-dist-min"),
      import("react-plotly.js/factory"),
    ]);
    return createPlotlyComponent(Plotly);
  },
  {
    ssr: false,
    loading: () => <div className="h-full min-h-48 animate-pulse rounded-lg bg-slate-100" />,
  },
);

const BASE_LAYOUT: Partial<Layout> = {
  margin: { l: 56, r: 16, t: 16, b: 56 },
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "ui-sans-serif, system-ui, sans-serif", size: 12, color: "#52514e" },
  xaxis: { gridcolor: CHART.grid, zeroline: false },
  yaxis: { gridcolor: CHART.grid, zeroline: false },
  legend: { orientation: "h", y: -0.3, yanchor: "top" },
  hovermode: "x unified",
};

export function PlotlyChart({
  data,
  layout,
  height = 320,
  ariaLabel,
}: {
  data: Data[];
  layout?: Partial<Layout>;
  height?: number;
  ariaLabel: string;
}) {
  const merged: Partial<Layout> = {
    ...BASE_LAYOUT,
    ...layout,
    xaxis: { ...BASE_LAYOUT.xaxis, ...layout?.xaxis },
    yaxis: { ...BASE_LAYOUT.yaxis, ...layout?.yaxis },
    height,
    autosize: true,
  };
  return (
    <div role="img" aria-label={ariaLabel} style={{ height }} className="w-full">
      <Plot
        data={data}
        layout={merged}
        config={{ displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] }}
        style={{ width: "100%", height: "100%" }}
        useResizeHandler
      />
    </div>
  );
}
