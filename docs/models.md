# Models: preprocessing, classification, clustering, forecasting (MVP)

All numbers below are copied from `reports/models/metrics.json`, produced by
`python backend/scripts/train_all.py` (runtime about 5 minutes on an 8-core laptop).
Figures: `reports/figures/models/`. Demo outputs: `reports/models/demo/`.

| Provenance | Value |
|---|---|
| Dataset SHA-256 | `64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05` |
| Source Git commit | `6a1205c27b471606a4cf84a8378df161d11f429e` (clean working tree; `dirty = false`) |
| Random seed | 42 (config `project.random_seed`) |

## 1. Leakage rules (apply to every section)

- Chronological split (config 70/10/20, no shuffling):
  train 2012-03-01 00:00 → 2012-05-23 07:05 (23,990 rows), validation → 2012-06-04 04:40
  (3,427 rows), test → 2012-06-27 23:55 (6,855 rows).
- Every threshold, profile, fill limit, sensor-exclusion decision and model is fitted on
  **TRAIN** only. Validation is used only for the forecast prediction-interval width.
  Test is used only for the reported metrics.
- A sample at time *t* with horizon *h* is used only if its target *t + h* lies in the same
  partition as *t*.
- Features at *t* use readings at or before *t*; gap filling is causal (forward fill only).
- Full-dataset EDA statistics (`docs/eda.md`) are not used by any model.

## 2. Preprocessing (`stcp/preprocessing/`)

| Step | Rule | Result |
|---|---|---|
| Zeros → missing | masked view from `stcp/eda/views.py` | — |
| Network outages | all 207 sensors zero | 2,148 rows flagged (1,301 in train); kept, not dropped |
| Flat runs | ≥ 12 identical consecutive non-zero readings (1 h), excluding the TRAIN maximum (70.0 mph cap) | 284 readings on 4 sensors masked as suspect (all inside train) |
| Sensor quality | exclude if TRAIN missing rate on non-outage rows > 10% (zeros + flat runs) | 4 sensors excluded from fitting and evaluation: 769405, 760987, 769418, 718076 |
| Gap fill | causal forward fill; limit = largest candidate whose simulated TRAIN fill MAE ≤ 3.0 mph | limit **2 steps (10 min)** |

Fill-limit simulation on TRAIN (artificial gaps on observed data):

| Gap (steps) | 1 | 2 | 3 | 6 | 12 |
|---|---|---|---|---|---|
| Forward-fill MAE (mph) | 2.705 | 2.900 | 3.019 | 3.376 | 4.002 |

- Missing after cleaning: 8.11% of readings; after filling: 7.49% (long gaps stay missing).
- **Why forward fill instead of interpolation:** linear interpolation uses the value after a
  gap, which leaks future information into features at the end of the gap.
- **EDA §9 closed:** the robust-z missing-data flag is replaced by the absolute 10% rule
  above; the flat-run open item is handled by the flat-run mask.
- Processed arrays: `data/processed/clean.parquet` and `filled.parquet` (gitignored).

## 3. Features (`stcp/features/build.py`)

`speed_now`, lags 5/15/30/60 min, trailing 1-h rolling mean and std, time-of-day sin/cos,
day of week, weekend flag, TRAIN historical average for the current slot and for the target
slot (sensor × day-of-week × 5-min slot), and the sensor's TRAIN mean speed.
Features are computed by index arithmetic on the filled array, so no shifted copies are held
in memory. A test destroys all values after *t* and checks that features at *t* are unchanged.

## 4. Traffic-state classification (`stcp/models/thresholds.py`, `classification.py`)

**Label rule.** Free-flow speed (FFS) per sensor = 85th percentile of its TRAIN speeds.
Free Flow if speed ≥ 0.75 × FFS; Moderate Traffic if ≥ 0.50 × FFS; otherwise Heavy
Congestion. Per-sensor FFS ranges from 36.2 to 70.0 mph (median 66.4). The ratios are a
design choice (config), not fitted values; FFS is fitted on TRAIN.

**Task.** Predict the class 15 minutes ahead. Model: RandomForest (60 trees, max depth 14,
min leaf 20), trained on a random 300,000-row TRAIN subsample.
Baseline: persistence (the class of the current speed continues).

**Model selection (validation only).** Two class-weight settings were trained and compared on
the VALIDATION partition by macro-F1; the test partition was not used to choose.

| Candidate | Validation accuracy | Validation macro-F1 |
|---|---|---|
| Unweighted (**selected**) | 0.9433 | **0.7451** |
| Balanced class weights (previous model) | 0.9027 | 0.7279 |
| Persistence baseline | 0.9352 | 0.7370 |

Test results (1,213,198 rows where all methods have an input; 99.25% of test rows):

| Method | Accuracy | Macro-F1 | F1 Free / Moderate / Heavy | Moderate recall |
|---|---|---|---|---|
| RandomForest, unweighted (**selected**) | **0.9319** | **0.7434** | 0.973 / 0.464 / 0.793 | 39.0% |
| RandomForest, balanced (previous) | 0.8877 | 0.7290 | 0.949 / 0.454 / 0.784 | **71.3%** |
| Persistence baseline | 0.9224 | 0.7353 | 0.970 / 0.458 / 0.778 | 45.8% |

Moderate recall is computed from the confusion matrices in `metrics.json`
(28,535, 52,177 and 33,527 of 73,224 actual Moderate rows).
Test class distribution: Free 1,041,217 · Moderate 73,848 · Heavy 107,319.

**The selected model beats persistence on test accuracy (+0.95 points) and macro-F1
(+0.008).** The gain is small. The trade-off: it detects fewer Moderate Traffic periods
(39.0% recall) than persistence (45.8%) and much fewer than the balanced model (71.3%), which
over-predicts Moderate for Free Flow. Moderate Traffic is hard for all methods (F1 ≈ 0.45):
it is a narrow, transitional band. History: the first MVP run used balanced weights and lost
to persistence; this single validation-based selection was the only follow-up attempt.

## 5. Congestion pattern clustering (`stcp/models/clustering.py`)

Input: per-sensor mean speed for each timestamp hour on TRAIN (207 sensors × 24 values).
K-Means (n_init 10, seed 42), k chosen by silhouette score over 3–6.

| k | 3 | 4 | 5 | 6 |
|---|---|---|---|---|
| Silhouette | 0.3165 | **0.3333** | 0.3077 | 0.3086 |

| Cluster | Sensors | Mean speed | Lowest hour (timestamp) | Speed at lowest hour | Daily range |
|---|---|---|---|---|---|
| 0 | 81 | 63.5 mph | 8 | 59.6 mph | 5.8 mph |
| 1 | 17 | 43.6 mph | 16 | 29.6 mph | 27.6 mph |
| 2 | 45 | 54.9 mph | 8 | 42.4 mph | 19.0 mph |
| 3 | 64 | 59.1 mph | 17 | 40.2 mph | 24.6 mph |

Interpretation: cluster 0 is mostly free-flowing all day; cluster 2 slows mainly in the
morning timestamp hours; cluster 3 mainly in the afternoon; cluster 1 is slow most of the day
with the deepest afternoon drop. A silhouette of 0.33 indicates moderate, overlapping
structure, not sharply separated groups. Hours are timestamp hours (timezone unknown).

## 6. Speed forecasting (`stcp/models/forecasting.py`)

One global `HistGradientBoostingRegressor` per horizon (300 iterations, learning rate 0.1),
trained on a random 1,000,000-row TRAIN subsample across all usable sensors.
Baselines: **last value** (current filled speed) and **historical average** (TRAIN mean
for the target's sensor × day-of-week × 5-min slot). All methods are scored on the same test
rows (rows where both baselines have a value).

| Horizon | Test rows | Model MAE | Last value MAE | Hist. avg MAE | Model RMSE | Last value RMSE | Hist. avg RMSE | Model MAPE | Last value MAPE | Hist. avg MAPE |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 min | 1,213,198 | **3.120** | 3.480 | 4.206 | **5.745** | 6.351 | 7.874 | **8.45%** | 8.53% | 13.10% |
| 30 min | 1,204,447 | **3.537** | 4.174 | 4.205 | **6.608** | 7.973 | 7.870 | **10.07%** | 10.75% | 13.08% |
| 60 min | 1,192,244 | **3.900** | 5.348 | 4.208 | **7.321** | 10.291 | 7.870 | **11.65%** | 14.45% | 13.11% |

**The model beats both baselines on MAE, RMSE and MAPE at every horizon.** The margin over
last value grows with the horizon (MAE −10% at 15 min, −27% at 60 min); the margin over the
historical average shrinks with the horizon (−26% at 15 min, −7% at 60 min).

**Uncertainty.** An 80% interval is built from the 10th/90th percentiles of VALIDATION
residuals. Test coverage: 78.5% (15 min), 78.8% (30 min), 79.3% (60 min), close to the
nominal 80%. The interval has a fixed width per horizon (it does not adapt to conditions).

## 7. Demo outputs (`reports/models/demo/`)

Precomputed so the API and dashboard only read files and never train during a demo.

| File | Content |
|---|---|
| `latest.json` | "Now" = last dataset timestamp 2012-06-27 23:55 (historical replay). Per sensor: current speed and class, class probabilities 15 min ahead, forecasts at 15/30/60 min with interval and both baselines. |
| `sensors.json` | Per sensor: cluster, exclusion flag, FFS and class thresholds (mph), TRAIN mean. |
| `clusters.json` | Chosen k and cluster profiles. |
| `test_day.csv` | Test day 2012-06-11 (full weekday in test with the lowest missing rate): actual speed and 15/30/60-min forecasts per sensor and 5-min target time. |

## 8. Limitations

1. **Small classifier gain.** The selected classifier beats persistence by under one
   accuracy point and has lower Moderate Traffic recall; persistence is a strong baseline
   at a 15-minute horizon.
2. **Class thresholds** use fixed ratios of a TRAIN-fitted free-flow speed; they are a design
   choice and have not been validated against an external congestion definition.
3. **Subsampling.** Forecast models use 1,000,000 of the TRAIN samples and the classifier
   300,000 (memory: about 0.8 GB was free on the development machine). Evaluation uses all
   test rows.
4. **Test period** (June) has more missing data than train; flat-run and sensor rules were
   fitted on train and may miss new faults in test.
5. **Clusters** are moderately separated (silhouette 0.33); cluster labels are descriptive.
6. **Prediction intervals** are constant-width and only approximately calibrated.
7. **Timezone unknown**; all hours are timestamp hours. No real-time data: the demo is a
   historical replay.
8. **MAPE** is sensitive at low speeds; MAE and RMSE are the primary metrics.
