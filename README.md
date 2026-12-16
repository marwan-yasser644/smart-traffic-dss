# STCP-DSS — Smart Traffic Congestion Pattern Recognition & Decision Support System

A traffic analytics and decision-support platform built on **historical** sensor data
(METR-LA: 207 loop detectors on Los Angeles County highways, March–June 2012). It cleans the
data, classifies traffic states, discovers recurring congestion patterns, forecasts speed 15,
30 and 60 minutes ahead, and turns all of it into explainable recommendations for a human
operator — served by a FastAPI backend and a Next.js dashboard.

> **Scope.** The demo replays a past test day (2012-06-11); it is not live data.
> Recommendations are advisory text only — the system controls no traffic signals.
> Timestamps carry no timezone, so no time of day is presented as local "rush hour".

![Overview](docs/screenshots/overview.png)

## Quick start (Windows)

Prerequisites: **Python 3.11** (exactly; 3.10 and 3.12 are rejected), Node.js 20+, internet
access for the first install, and the dataset file placed at `data/raw/metr-la.h5`
(download link in [docs/dataset.md](docs/dataset.md); it is not redistributed here).

```powershell
# 1. Python 3.11 environment (~6 min on first install)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
# 2. Verify the dataset, then create the trained models in models/ (~2 min)
.\.venv\Scripts\python.exe backend/scripts/verify_raw_data.py
.\.venv\Scripts\python.exe backend/scripts/fetch_sensor_locations.py   # official map coordinates
.\.venv\Scripts\python.exe backend/scripts/train_all.py
# 3. Start the API and the dashboard; opens http://localhost:3000 (~1.5 min on first run)
powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1
```

- `py -3.11` is the Windows Python launcher; it picks Python 3.11 even if another version is
  first on PATH. On Linux/macOS use `python3.11 -m venv .venv` and `.venv/bin/python`.
- The trained models (`models/*.joblib`) are **not** in Git. A fresh clone has none until
  step 2's `train_all.py` creates them (measured: 107 s on an 8-core laptop). It is
  deterministic: it reproduces the committed `reports/models/` outputs exactly; only the
  provenance fields (timestamp, commit, runtime) in `metrics.json` change.
- `fetch_sensor_locations.py` downloads the official sensor coordinates (6 KB, SHA-256
  verified against `data/raw/manifest.json`) for the Overview map. Without it the map shows a
  notice instead of markers; coordinates are never guessed.
- Without trained models the dashboard still runs from the committed precomputed outputs,
  but `/health` reports `models_available: false`.
- Step 3 runs `npm ci` and builds the dashboard the first time. The start scripts refuse to
  start if port 8000 or 3000 is busy, write logs to `logs/`, and stop both servers on Ctrl+C.
  On Linux/macOS/Git Bash use `scripts/start_demo.sh`. Use `-Rebuild` / `--rebuild` after
  frontend changes.

## Documentation

- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) — 6-minute live-demo walkthrough and Q&A
- [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) — project report (problem, method, results)
- [docs/dataset.md](docs/dataset.md), [docs/eda.md](docs/eda.md), [docs/models.md](docs/models.md)

## Architecture

```mermaid
flowchart LR
  raw[("data/raw/metr-la.h5<br/>(SHA-256 verified)")] --> loader["stcp.data<br/>loader + validation"]
  loader --> eda["stcp.eda<br/>run_eda.py"]
  loader --> prep["stcp.preprocessing<br/>masks, fill (train-fitted)"]
  prep --> feat["stcp.features<br/>leakage-free"]
  feat --> models["stcp.models<br/>classifier · K-Means · forecasters"]
  models -->|train_all.py| artifacts[("models/*.joblib<br/>reports/models/*.json, demo/")]
  eda --> edaout[("reports/eda/summary.json<br/>reports/figures/")]
  artifacts --> api["FastAPI (stcp.api)<br/>read-only replay"]
  edaout --> api
  decision["stcp.decision<br/>rule engine"] --> api
  api <--> db[("data/app.db<br/>SQLite: operator actions")]
  api -->|REST / JSON| web["Next.js dashboard<br/>frontend/"]
```

Training happens offline in scripts. At runtime the API only reads precomputed artifacts
(it never trains), applies the decision rules, and stores operator actions in SQLite.

## Results (test period 2012-06-04 → 06-27)

From [`reports/models/metrics.json`](reports/models/metrics.json); every threshold and model
was fitted on the training period only. Details: [docs/models.md](docs/models.md).

**Speed forecasting** — one global gradient-boosting model vs. two baselines (same test rows):

| Horizon | Model MAE | Last value MAE | Historical avg. MAE | Model RMSE | 80% interval coverage |
|---|---|---|---|---|---|
| 15 min | **3.12 mph** | 3.48 | 4.21 | 5.74 | 78.5% |
| 30 min | **3.54 mph** | 4.17 | 4.21 | 6.61 | 78.8% |
| 60 min | **3.90 mph** | 5.35 | 4.21 | 7.32 | 79.3% |

**Traffic-state classification** (class 15 min ahead; model chosen on validation):

| Method | Accuracy | Macro-F1 | Moderate recall |
|---|---|---|---|
| RandomForest (selected) | **0.932** | **0.743** | 39.0% |
| Persistence baseline | 0.922 | 0.735 | 45.8% |

The classifier's gain over persistence is small, and it detects fewer Moderate Traffic periods.

**Congestion patterns** — K-Means on training-period daily profiles: k = 4 (silhouette 0.333):
free-flowing (81 sensors), morning slowdown (45), afternoon slowdown (64), slow most of the
day (17).

**Data quality** — 8.11% of raw readings are zero (treated as missing), including 2,148
network-wide outage timestamps; 4 low-quality sensors excluded; 284 stuck-sensor readings
masked. See [docs/dataset.md](docs/dataset.md) and [docs/eda.md](docs/eda.md).

## Dashboard

| | |
|---|---|
| **Overview** — class counts, active alerts, sensor map, forecast accuracy, worst sensors ![](docs/screenshots/overview.png) | **Pattern Explorer** — cluster profiles, hourly/weekday patterns, EDA figures ![](docs/screenshots/patterns.png) |
| **Prediction Center** — actual vs. 15/30/60-min forecasts with 80% intervals and forecast-derived classes ![](docs/screenshots/predictions.png) | **Decision Center** — sorted recommendations with "why", Acknowledge/Dismiss ![](docs/screenshots/decisions_ack.png) |
| **Model Evaluation** — model vs. baselines, classifier vs. persistence ![](docs/screenshots/models.png) | **Data Management** — provenance, missing data, excluded and stuck sensors ![](docs/screenshots/data.png) |

Without internet the map still renders every sensor on a plain background, with a notice:
![Offline map](docs/screenshots/map_offline.png)

Operator actions persist in SQLite across API restarts (Decision Center → History):
![History](docs/screenshots/decisions_history.png)

The header's demo-time stepper moves the replay cursor (default 2012-06-11 08:00, 5-minute
steps); forecasts and recommendations are recomputed for that moment, and actual readings
after the cursor are never shown.

## API

`python backend/scripts/serve.py` → http://127.0.0.1:8000 (interactive docs at `/docs`).
Most endpoints accept `?at=2012-06-11 08:00:00` (00:00–22:55, 5-minute grid).

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, demo time range, model availability, artifact commit |
| `GET /overview` | Class and severity counts, network mean speed, worst sensors |
| `GET /sensors`, `GET /sensors/{id}` | Current state and official latitude/longitude (null if the locations file is unavailable); per-sensor thresholds, forecasts, recommendation |
| `GET /forecast/{id}` | Forecasts with 80% intervals and the day series up to the cursor |
| `GET /classification/{id}` | Current and forecast-derived classes, classifier test metrics |
| `GET /clusters` | K-Means clusters, silhouette scores, membership |
| `GET /recommendations` | Sorted by severity then speed ratio; `?severity=` filter; includes log id and status |
| `GET /recommendations/log` | Operator action history (`?status=new\|acknowledged\|dismissed`) |
| `POST /recommendations/{id}/ack`, `/dismiss` | Record an operator action (optional `{"note": "..."}`) |
| `GET /eda/summary`, `GET /models/metrics` | Generated JSON reports |
| `GET /figures/...` | Generated PNG figures (read-only) |

## Repository layout

```
backend/    Python 3.11 package `stcp`: data, eda, preprocessing, features, models,
            decision, db, api; scripts/; tests/
frontend/   Next.js 16 (App Router) + React 19 + TypeScript + Tailwind 4 + Plotly
scripts/    start_demo.ps1, start_demo.sh
data/       raw/ and processed/ datasets, app.db (not committed)
models/     trained models (not committed; created by train_all.py)
reports/    metrics, demo outputs and figures (committed)
docs/       dataset, EDA and model documentation; screenshots
```

## Development

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest
..\.venv\Scripts\python.exe -m ruff check .
..\.venv\Scripts\python.exe -m ruff format --check .
cd ..\frontend
npm run lint
npm run build
```

`NEXT_PUBLIC_API_URL` (default `http://localhost:8000`) is inlined at **build time**; rebuild
the dashboard after changing it. To reset operator actions before a demo, delete
`data/app.db` (it is recreated on API startup). Configuration lives in
`backend/config/settings.yaml` (override with `STCP_CONFIG`; see `.env.example`).

## Dataset and license

Code: MIT. Dataset: METR-LA, introduced by Li et al., *Diffusion Convolutional Recurrent
Neural Network: Data-Driven Traffic Forecasting*, ICLR 2018. Its data license is not clearly
established, so the raw data is not redistributed here (see [docs/dataset.md](docs/dataset.md)).
