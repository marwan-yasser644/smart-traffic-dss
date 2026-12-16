# Dataset: METR-LA

Labels used in this document:

- **Measured**: computed by this project on its copy of the file
  (SHA-256 `64784b76…77c05`, see `data/raw/manifest.json`).
- **Source**: stated by the original authors or repository.
- **Unknown / assumption**: not determinable from the file; treat with caution.

## 1. Source and citation

| Item | Value |
|---|---|
| Repository | <https://github.com/liyaguang/DCRNN> |
| Download | Google Drive link in the DCRNN README (Baidu mirror also listed) |
| Origin (Source) | Loop detectors on Los Angeles County highways; 207 sensors selected by the authors |

Cite the dataset via the paper that introduced it:

```bibtex
@inproceedings{li2018dcrnn_traffic,
  title     = {Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting},
  author    = {Li, Yaguang and Yu, Rose and Shahabi, Cyrus and Liu, Yan},
  booktitle = {International Conference on Learning Representations (ICLR '18)},
  year      = {2018}
}
```

## 2. License and redistribution

- The DCRNN repository is MIT licensed. That license covers the **code**.
- No explicit license or terms of use for the **data** were found from the authors or
  from the original data provider. Third-party mirrors labelling it MIT are not authoritative.
- **Status: not clearly established.** This project therefore:
  - never commits the raw or processed data (`.gitignore`: `data/raw/*`, `data/processed/*`);
  - documents how to obtain the file instead of redistributing it;
  - cites the DCRNN paper.

## 3. Obtaining and verifying the file

1. Download `metr-la.h5` from the Google Drive link in the DCRNN README.
2. Place it at `data/raw/metr-la.h5` (configured by `paths.raw_data` and
   `dataset.raw_filename` in `backend/config/settings.yaml`).
3. Run:

   ```powershell
   python backend/scripts/verify_raw_data.py
   ```

   The script checks the size and SHA-256 against `data/raw/manifest.json`, validates
   the HDF5 structure, prints a quality report, and exits non-zero on critical failures.
   The checksum is this project's reference value, **not** an official upstream checksum.

## 4. File structure (Measured)

```
/df                  group  pandas_type='frame', pandas_version='0.15.2', nblocks=1
/df/axis0            (207,)        |S6     sensor IDs (columns)
/df/axis1            (34272,)      int64   timestamps, nanoseconds since epoch
/df/block0_items     (207,)        |S6     sensor IDs (identical to axis0)
/df/block0_values    (34272, 207)  float64 speeds
```

- File size: 57,038,056 bytes. No compression or chunking.
- `axis1` carries a `freq` attribute that is a **Python 2 pickle**. The loader never reads
  it: unpickling untrusted data can execute arbitrary code, and it is not needed.
- PyTables is not installed, so `pandas.read_hdf` cannot open the file. The project uses an
  h5py-based reader (`backend/stcp/data/loader.py`) for this exact layout.

## 5. Dimensions and timestamps (Measured)

| Property | Value |
|---|---|
| Rows (timestamps) | 34,272 |
| Sensors | 207 unique numeric IDs (6 digits) |
| First timestamp | 2012-03-01 00:00:00 |
| Last timestamp | 2012-06-27 23:55:00 |
| Coverage | 119.0 days |
| Interval | 5 minutes for all 34,271 steps; no missing or duplicate timestamps; monotonic |
| NaN / infinite / negative | 0 / 0 / 0 |

The DCRNN paper states the period as 1 March to 30 June 2012. **The file actually ends
on 27 June 2012.** This project uses the measured dates.

## 6. Data-quality findings (Measured)

| Finding | Value |
|---|---|
| Raw zero readings | 575,302 of 7,094,304 = **8.1094%** |
| Timestamps where all 207 sensors read 0 | **2,148** (6.27% of rows, about 7.5 days) |
| Per-sensor raw zero % | min 6.27, median 6.97, max 20.10 (sensor 718076) |
| Longest zero run for one sensor | 1,683 steps, about 140 hours (sensor 717490) |
| Raw zero % by month | Mar 9.04, Apr 8.38, May 2.63, **Jun 13.04** |
| Non-zero range | min 0.333, max **70.0**, mean 58.46, median 63.22 |
| Readings exactly at 70.0 | 0.51% of non-zero readings; none above 70.0 |

Observations:

- Every sensor's minimum zero share (6.27%) equals the share of all-zero timestamps, so most
  missingness comes from **network-wide outages**, not individual sensors.
- **70 mph appears to be a hard ceiling.** Speeds above it are not represented, which matters
  for free-flow thresholds and for error metrics near the top of the range.
- **June has the highest zero rate.** June falls inside the chronological test period
  (last 20%), so test metrics will rest on fewer valid observations.
- About 87% of values are non-integers, consistent with the source statement that readings
  were averaged into 5-minute windows.

## 7. Unknowns and assumptions

- **Unit (Source):** mph. The unit is not stored in the file.
- **Timezone (Unknown):** timestamps are naive. The 02:00–03:00 hour skipped by daylight saving
  time in Los Angeles on 11 March 2012 **is present** (continuous 5-minute steps), so the
  timestamps are not local wall-clock time with DST. Whether they are standard time, UTC, or
  a regular grid is unknown. Time-of-day features may be offset by one hour after 11 March.
  This will be examined during EDA (timing of rush-hour speed drops).

## 8. Zero-value policy

- The raw file encodes missing readings as `0.0`; there are no NaNs.
- **Limitation:** a genuine 0 mph reading (fully stopped traffic) cannot be distinguished from a
  sensor outage. Only 0.05% of non-zero readings are below 5 mph, so true stops may be
  under-represented or recorded as 0.
- The loader returns zeros **unchanged**. Validation reports **raw** zero counts.
  Masking zeros as missing is an explicit preprocessing step (later phase), and statistics
  computed after masking will be reported separately from raw counts.
- No filling, interpolation, or dropping of rows or columns happens during loading or validation.

## 9. Why the raw file is preserved

- Reproducibility: every derived dataset can be regenerated from the verified original.
- Auditability: the SHA-256 in the manifest proves which copy the results came from.
- Safety: the file is opened read-only, and processed outputs are written only to
  `data/processed/`.

## 10. Sensor locations (official file)

Geography in this project comes **only** from the official METR-LA sensor locations file.
No coordinate is inferred, geocoded or guessed.

| Item | Value |
|---|---|
| File | `graph_sensor_locations.csv` (columns `index, sensor_id, latitude, longitude`) |
| Source | DCRNN repository, pinned to commit `602afd9d767d3aa1c9b3eac51710d6aeee12c227` |
| URL | <https://raw.githubusercontent.com/liyaguang/DCRNN/602afd9d767d3aa1c9b3eac51710d6aeee12c227/data/sensor_graph/graph_sensor_locations.csv> |
| Size / SHA-256 | 6,341 bytes / `eb8ea96e07358b45d0e4ba3b89c2673fa20c54af50150249e627389e749ade6f` |
| License / terms | Distributed in the DCRNN repository under the MIT License (Copyright (c) 2017 Yaguang Li). No separate terms were found for the coordinates themselves. |
| Local path | `data/raw/sensor_graph/graph_sensor_locations.csv` (gitignored, like the dataset) |

**Verified (Measured, 2026-12-16):** 207 rows; the sensor ids are exactly the 207 columns of
`metr-la.h5`, in the same order; no duplicate ids or coordinates; no missing values;
latitude 34.04301 to 34.22164 and longitude −118.5368 to −118.1829 (Los Angeles County).
Plotted on OpenStreetMap, the sensors lie along the area's freeways.

**Obtaining it:** `python backend/scripts/fetch_sensor_locations.py` downloads the pinned URL,
checks the SHA-256 recorded in `data/raw/manifest.json → sensor_locations`, never overwrites an
existing file, and validates it with `stcp/data/locations.py` (required columns, ids identical
to the dataset, no duplicates, numeric coordinates within valid ranges and inside a
Los Angeles plausibility box). The API loads coordinates at startup only if the checksum and
validation pass; otherwise `/sensors` returns `latitude: null` and `/health` reports why.

**Use:** coordinates are used only to draw sensors on the dashboard map. No model, threshold
or metric uses them; all reported results are unchanged.
