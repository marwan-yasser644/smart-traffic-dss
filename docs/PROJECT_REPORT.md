# Smart Traffic Congestion Pattern Recognition and Decision Support System (STCP-DSS)

**Project report — version 1.0.0**

All numbers in this report are taken from the generated files
`reports/eda/summary.json` (exploratory analysis) and `reports/models/metrics.json`
(models). Both record their provenance:

| | Generated from Git commit | Dataset SHA-256 |
|---|---|---|
| EDA (`summary.json`) | `918f29330a45fb4f8d94231bc8d7f2905a1374fd` (clean) | `64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05` |
| Models (`metrics.json`) | `6a1205c27b471606a4cf84a8378df161d11f429e` (clean) | same |

Detailed documentation: `docs/dataset.md`, `docs/eda.md`, `docs/models.md`.

---

## 1. Problem

Traffic operators must notice congestion early and decide where to look first. Raw sensor
feeds are noisy, contain gaps and failures, and show only the present. The project builds a
decision-support platform that, from historical traffic-speed data:

1. analyses and validates the data and documents its quality problems;
2. classifies the traffic state (Free Flow, Moderate Traffic, Heavy Congestion);
3. discovers recurring congestion patterns across sensors;
4. forecasts speed 15, 30 and 60 minutes ahead with uncertainty;
5. turns these into explainable, prioritised recommendations for a human operator;
6. presents everything in a web dashboard.

**Scope.** Historical data only (a replay of a past day); no live data and no control of
signals or infrastructure. Recommendations are advisory text for a human decision-maker.

## 2. Dataset

| Property | Value |
|---|---|
| Name and source | METR-LA, introduced with DCRNN (Li, Yu, Shahabi, Liu; ICLR 2018) |
| Content | Speed (mph) from loop detectors on Los Angeles County highways |
| Shape | 34,272 timestamps × 207 sensors, 5-minute intervals |
| Period | 2012-03-01 00:00 to 2012-06-27 23:55 |
| Integrity | SHA-256 recorded in `data/raw/manifest.json`; verified before every run |
| Licence | Not clearly established for the data; the raw file is not redistributed |

**Measured quality issues** (raw view):

- 575,302 readings (8.1094%) are exactly 0; no NaN, infinite or negative values.
- 2,148 timestamps where all 207 sensors read 0 (network-wide outages), in 97 blocks; the
  longest lasts 381 steps.
- Per-sensor zero share: median 6.97% overall but only 0.75% once outage rows are excluded —
  most missing data comes from network-wide outages.
- Zero share by month: March 9.04%, April 8.38%, May 2.63%, June 13.04%.
- Speeds are capped at 70.0 mph (33,073 readings exactly at the cap; none above).
- 135 runs of at least one hour of identical non-zero readings on 7 sensors; 125 sit at the
  70 mph cap (plausible), 10 are below it on sensors 717804, 718076, 718496 and 772669
  (suspected stuck sensors).
- Timestamps carry no timezone and do not follow Los Angeles daylight saving time, so the
  timezone is unknown.

## 3. Methodology

### 3.1 Phase 1 — Engineering foundation

Python 3.11 package `stcp` with validated YAML configuration, central logging, pinned
dependencies, Ruff linting and Pytest. All scripts use a fixed random seed (42) and record the
dataset checksum and Git commit in their outputs.

### 3.2 Phase 2 — Data engineering and exploratory analysis

- **Loader:** a safe h5py reader for the pandas HDF5 layout that validates structure, never
  unpickles metadata, and returns the data unchanged (zeros preserved).
- **Validation:** shape, timestamps, duplicates, value ranges, zero statistics and outages; the
  verification script exits with an error on any critical problem or checksum mismatch.
- **EDA:** distributions, temporal profiles, sensor comparison, missing-data analysis and
  sensor correlation, using two explicit views: a *raw* view (zeros included) and a *masked*
  view (zeros treated as missing). Key findings:
  - Masking zeros changes the picture: mean speed 53.72 mph (raw) vs. 58.46 mph (masked);
    standard deviation 20.26 vs. 13.02 mph.
  - On weekdays, the lowest mean speeds fall at timestamp hours 8, 9, 15, 16, 17 and 18. The
    slowest weekday-hour cell is Thursday hour 17 (43.58 mph), where 33.44% of readings are
    below 30 mph.
  - Sensor correlation is largely driven by the shared daily cycle: median pairwise r is
    0.1839 for raw speeds but 0.0549 after removing each sensor's weekday-hour profile.

### 3.3 Phase 3 — Preprocessing (fitted on the training period only)

| Step | Rule | Result |
|---|---|---|
| Missing values | zeros → missing (documented assumption) | outages kept and flagged, not deleted |
| Stuck sensors | ≥ 12 identical consecutive non-zero readings (1 h), excluding the 70.0 mph cap | 284 readings on 4 sensors masked |
| Sensor quality | exclude if training missing rate (non-outage rows) > 10% | 4 sensors excluded: 769405, 760987, 769418, 718076 |
| Gap filling | causal forward fill; limit = largest gap with simulated fill error ≤ 3.0 mph | limit 2 steps (10 min) |

Simulated forward-fill error on the training period: 2.705 mph (1 step), 2.900 (2),
3.019 (3), 3.376 (6), 4.002 (12). After cleaning, 8.11% of values are missing; after
filling, 7.49%.

### 3.4 Phase 4 — Features

Current speed; lags of 5, 15, 30 and 60 minutes; trailing one-hour mean and standard
deviation; time-of-day (sine/cosine); day of week and weekend flag; the training-period
historical average for the current and the target time slot; and the sensor's training mean.
Every feature at time *t* uses only data at or before *t*.

### 3.5 Phase 5 — Traffic-state classification

- **Labels.** The free-flow speed of each sensor is the 85th percentile of its training
  speeds (36.2 to 70.0 mph; median 66.4). Free Flow ≥ 0.75 × free-flow speed; Moderate
  Traffic ≥ 0.50 ×; otherwise Heavy Congestion.
- **Task.** Predict the class 15 minutes ahead.
- **Model.** RandomForest (60 trees, max depth 14, min leaf 20, 300,000 training samples).
  Two class-weight settings were compared on the **validation** period by macro-F1:
  unweighted 0.7451, balanced 0.7279; the unweighted model was selected.
- **Baseline.** Persistence (the current class continues).

### 3.6 Phase 6 — Congestion pattern recognition

K-Means on each sensor's mean speed per timestamp hour over the training period
(207 sensors × 24 values), with k chosen by silhouette score over 3–6.

### 3.7 Phase 7 — Speed forecasting

One global HistGradientBoosting regressor per horizon (300 iterations, learning rate 0.1,
1,000,000 training samples across sensors). Baselines: **last value** and **historical
average** (training mean for the same sensor, weekday and 5-minute slot). An 80% prediction
interval is built from the 10th and 90th percentiles of validation residuals.

### 3.8 Phase 8 — Decision support

A deterministic rule engine turns each sensor's current state, forecasts, intervals and
data-quality flags into a severity level (info, low, medium, high, critical), a short
recommendation and the list of rules and values that triggered it. Examples: congestion
expected to worsen within 30 minutes; recovery expected within 60 minutes; sustained heavy
congestion; low confidence because the interval spans several classes or the sensor is
flagged. Each rule is unit-tested.

### 3.9 Phases 9–11 — Application

- A read-only **FastAPI** backend serves the precomputed results. It never trains during a
  request, and it replays the test day 2012-06-11 with a 5-minute demo-time cursor without
  ever returning actual readings after that time.
- **SQLite** stores operator acknowledgements and dismissals, which persist across restarts.
- A **Next.js** dashboard has six sections: Overview, Pattern Explorer, Prediction Center,
  Decision Center, Model Evaluation and Data Management.
- An Overview map (Leaflet + OpenStreetMap) places sensors using only the official locations
  file, colored by traffic class or recommendation severity; it still renders markers on a
  plain background if map tiles cannot be loaded.
- One command starts the demo.

### 3.10 Leakage safeguards (summary)

- Chronological 70/10/20 split, no shuffling: training 23,990 rows (to 2012-05-23 07:05),
  validation 3,427 rows (to 2012-06-04 04:40), test 6,855 rows (to 2012-06-27 23:55).
- All thresholds, profiles, fill limits, exclusions and models are fitted on training data.
  Validation is used only for model selection and interval width; test only for reporting.
- Causal features and causal gap filling, checked by unit tests.
- Training samples whose target falls outside the training period are not used.
- Full-dataset EDA statistics are descriptive only and are not used by any model.

## 4. Results (test period 2012-06-04 → 2012-06-27)

### 4.1 Speed forecasting

All methods are scored on the same test rows.

| Horizon | Test rows | Model MAE | Last value MAE | Historical avg. MAE | Model RMSE | Last value RMSE | Historical avg. RMSE | Model MAPE |
|---|---|---|---|---|---|---|---|---|
| 15 min | 1,213,198 | **3.120** | 3.480 | 4.206 | **5.745** | 6.351 | 7.874 | 8.45% |
| 30 min | 1,204,447 | **3.537** | 4.174 | 4.205 | **6.608** | 7.973 | 7.870 | 10.07% |
| 60 min | 1,192,244 | **3.900** | 5.348 | 4.208 | **7.321** | 10.291 | 7.870 | 11.65% |

The model has the lowest error on every metric at every horizon. 80% interval coverage on
test: 78.5% (15 min), 78.8% (30 min), 79.3% (60 min), close to the nominal 80%.

### 4.2 Traffic-state classification (class 15 minutes ahead)

Test rows: 1,213,198. Test class distribution: Free Flow 1,041,217; Moderate Traffic 73,848;
Heavy Congestion 107,319.

| Method | Accuracy | Macro-F1 | F1 Free / Moderate / Heavy | Moderate recall |
|---|---|---|---|---|
| RandomForest, unweighted (selected) | **0.9319** | **0.7434** | 0.973 / 0.464 / 0.793 | 39.0% |
| RandomForest, balanced | 0.8877 | 0.7290 | 0.949 / 0.454 / 0.784 | 71.3% |
| Persistence baseline | 0.9224 | 0.7353 | 0.970 / 0.458 / 0.778 | 45.8% |

Moderate recall is computed from the confusion matrices in `metrics.json`. The selected model
beats persistence, but by a small margin, and it detects fewer Moderate Traffic periods.

### 4.3 Congestion patterns

Silhouette score: 0.3165 (k = 3), **0.3333 (k = 4)**, 0.3077 (k = 5), 0.3086 (k = 6).

| Cluster | Sensors | Mean speed | Slowest timestamp hour | Description |
|---|---|---|---|---|
| 0 | 81 | 63.5 mph | 8 | free-flowing most of the day |
| 1 | 17 | 43.6 mph | 16 | slow most of the day, deepest in the afternoon |
| 2 | 45 | 54.9 mph | 8 | mainly a morning slowdown |
| 3 | 64 | 59.1 mph | 17 | mainly an afternoon slowdown |

A silhouette of 0.33 indicates moderately separated, overlapping groups.

### 4.4 Software quality

166 automated backend tests (unit and API integration), Ruff lint and format checks, and a
TypeScript/ESLint-checked production build of the dashboard. A fresh clone of the repository,
retrained from scratch, reproduced all committed model outputs exactly.

## 5. Limitations

1. **Historical replay only.** No live data, no field validation, no effect on real traffic.
2. **Zero = missing is an assumption.** A genuine 0 mph reading cannot be told apart from an
   outage; stuck-sensor detection only catches exact repeats.
3. **Unknown timezone.** Hours are timestamp hours, so time-of-day findings cannot be mapped
   to local clock time with certainty.
4. **Short period.** 119 days in one season (March–June 2012); no yearly seasonality, and one
   public holiday (Memorial Day) inside the data.
5. **Speed cap at 70 mph** truncates the distribution and understates variability.
6. **Small classifier gain** and low Moderate Traffic recall (39.0%).
7. **Class thresholds** are fixed ratios of a learned free-flow speed — a design choice, not
   validated against an external definition of congestion.
8. **Constant-width intervals.** Prediction intervals do not adapt to conditions and are only
   approximately calibrated.
9. **Clusters overlap** (silhouette 0.33) and describe the training period only.
10. **Subsampling.** Models were trained on subsamples (1,000,000 and 300,000 rows) because
    of limited memory on the development machine.
11. **Locations are for display only.** Official sensor coordinates (DCRNN
    `graph_sensor_locations.csv`, SHA-256 verified) are used only to draw the dashboard map; no
    model uses them. Correlated sensors are not necessarily close to each other, and
    recommendations are per sensor, not per road segment.
12. **Data licence** for METR-LA is not clearly established.

## 6. Future work

- Evaluate on a second network (PEMS-BAY) and on more recent data.
- Use sensor locations and the road graph (for example a graph neural network such as DCRNN)
  to model how congestion spreads between sensors.
- Adaptive, condition-dependent prediction intervals (for example quantile regression or
  conformal prediction).
- Better Moderate Traffic detection (threshold tuning on validation, or a cost-sensitive
  objective).
- Validate the congestion thresholds and recommendation rules with traffic operators.
- A live-data adapter behind the same API, with monitoring of data quality and model drift.
- Role-based access and an audit trail for operator actions.

## 7. Reproducibility

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "backend[dev]"
.\.venv\Scripts\python.exe backend/scripts/verify_raw_data.py
.\.venv\Scripts\python.exe backend/scripts/run_eda.py
.\.venv\Scripts\python.exe backend/scripts/train_all.py
powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1
```

## References

- Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). *Diffusion Convolutional Recurrent Neural
  Network: Data-Driven Traffic Forecasting.* International Conference on Learning
  Representations (ICLR).
- METR-LA dataset distribution: https://github.com/liyaguang/DCRNN
