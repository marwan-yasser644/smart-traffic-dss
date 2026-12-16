# STCP-DSS dashboard

Next.js 16 (App Router) + React 19 + TypeScript + Tailwind CSS 4 + Plotly
(`react-plotly.js` with `plotly.js-dist-min`, loaded client-only). It reads everything from
the STCP-DSS API and contains no ML logic.

```bash
npm ci
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run build   # inlined at build time
npm start                                                  # http://localhost:3000
npm run lint
```

Usually started together with the API via `scripts/start_demo.ps1` / `start_demo.sh` in the
repository root.

- `src/lib/` — typed API client (`api.ts`, `types.ts`), `useApi` hook, formatting helpers.
- `src/components/` — shell (navigation, demo-time stepper, footer), UI primitives with
  loading / error / empty states, Plotly wrapper.
- `src/app/` — the six sections: Overview, Pattern Explorer (`/patterns`), Prediction Center
  (`/predictions`), Decision Center (`/decisions`), Model Evaluation (`/models`), Data
  Management (`/data`).

`.npmrc` sets `legacy-peer-deps` because `react-plotly.js` declares the full `plotly.js` as a
peer; the dashboard uses the smaller `plotly.js-dist-min` bundle through
`react-plotly.js/factory` instead.
