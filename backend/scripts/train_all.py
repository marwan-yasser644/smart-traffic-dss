"""Train and evaluate the full STCP-DSS MVP pipeline end to end.

Steps: verify raw data -> preprocess (TRAIN-fitted rules) -> features -> traffic-state
classification -> K-Means clustering -> speed forecasting -> metrics, figures, demo outputs.

Outputs:
    data/processed/{clean,filled}.parquet      (gitignored)
    models/*.joblib                            (gitignored)
    reports/models/metrics.json
    reports/models/demo/{sensors,latest,clusters}.json, demo/test_day.csv
    reports/figures/models/*.png

Usage:
    python backend/scripts/train_all.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from stcp.config import REPO_ROOT, get_settings
from stcp.data.loader import load_metr_la
from stcp.data.validation import validate_speed_frame
from stcp.eda.views import chronological_partitions
from stcp.features.build import FEATURE_NAMES, FeatureSource, sample_rows, valid_pairs
from stcp.logging_utils import configure_logging, get_logger
from stcp.models import classification, clustering, forecasting, plots
from stcp.models.metrics import classification_metrics, regression_metrics
from stcp.models.thresholds import CLASS_NAMES, fit_thresholds
from stcp.preprocessing.pipeline import preprocess
from stcp.provenance import git_state, sha256_file, to_jsonable

STEP_MINUTES = 5
logger = get_logger(__name__)


def _subsample(rows: np.ndarray, cols: np.ndarray, n: int, rng: np.random.Generator):
    if rows.size <= n:
        return rows, cols
    pick = np.sort(rng.choice(rows.size, size=n, replace=False))
    return rows[pick], cols[pick]


def _choose_demo_day(
    clean: np.ndarray, index: pd.DatetimeIndex, start: int, sensor_ok: np.ndarray
) -> pd.Timestamp:
    """Test weekday (full day inside the test partition) with the lowest missing rate."""
    dates = index[start:].normalize()
    frame = pd.DataFrame(np.isnan(clean[start:][:, sensor_ok]).mean(axis=1), index=dates)
    counts = frame.groupby(level=0).size()
    miss = frame.groupby(level=0).mean().iloc[:, 0]
    full_weekdays = miss[(counts == 288) & (miss.index.day_of_week < 5)]
    return full_weekdays.idxmin()


def main() -> int:
    t0 = time.perf_counter()
    source_git = git_state()
    settings = get_settings()
    configure_logging(settings.logging.level)
    seed = settings.project.random_seed
    rng = np.random.default_rng(seed)
    mcfg = settings.models
    paths = settings.paths
    raw_path = paths.raw_data / settings.dataset.raw_filename
    out_dir = paths.reports / "models"
    demo_dir = out_dir / "demo"
    fig_dir = paths.reports / "figures" / "models"
    for d in (out_dir, demo_dir, fig_dir, paths.models, paths.processed_data):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify and load ---------------------------------------------------------------
    manifest = json.loads((paths.raw_data / "manifest.json").read_text(encoding="utf-8"))
    sha = sha256_file(raw_path)
    if sha != manifest["file"]["sha256"]:
        logger.error("Dataset checksum does not match manifest; aborting.")
        return 1
    raw = load_metr_la(raw_path)
    sentinel = settings.dataset.missing_value_sentinel
    if not validate_speed_frame(raw, "5min", sentinel).passed:
        logger.error("Dataset failed critical validation; aborting.")
        return 1
    parts = chronological_partitions(raw.index, settings.split.train, settings.split.validation)
    train_sl = parts.slice("train")
    n_rows = len(raw)

    # 2. Preprocess --------------------------------------------------------------------
    logger.info("Preprocessing")
    pre = preprocess(raw, parts, settings.preprocessing, sentinel, seed)
    del raw
    for name, frame in pre.to_frames().items():
        frame.to_parquet(paths.processed_data / f"{name}.parquet")
    sensors = np.array(pre.sensors)
    sensor_ok = ~pre.excluded
    clean, index = pre.clean, pre.index

    # 3. Features + thresholds -----------------------------------------------------------
    src = FeatureSource.build(index, pre.filled, clean, train_sl)
    cc = settings.classification
    th = fit_thresholds(
        clean[train_sl], cc.free_flow_percentile, cc.free_flow_min_ratio, cc.moderate_min_ratio
    )
    class_targets = th.classify(clean)  # (T, S) class codes of observed readings

    def partition_pairs(name: str, h: int):
        sl = parts.slice(name)
        start, end = sample_rows(sl.start, sl.stop, h, n_rows)
        return valid_pairs(clean, start, end, h, sensor_ok)

    # 4. Forecasting -----------------------------------------------------------------------
    horizons = [m // STEP_MINUTES for m in settings.forecasting.horizons_minutes]
    forecast_results: dict[str, dict] = {}
    models: dict[int, object] = {}
    intervals: dict[int, tuple[float, float]] = {}
    for h in horizons:
        label = str(h * STEP_MINUTES)
        logger.info("Forecasting horizon %s min", label)
        tr_r, tr_c = _subsample(*partition_pairs("train", h), mcfg.forecast_train_rows, rng)
        X = src.matrix(tr_r, tr_c, h)
        y = clean[tr_r + h, tr_c]
        model = forecasting.train_forecaster(X, y, mcfg.hgb_max_iter, mcfg.hgb_learning_rate, seed)
        models[h] = model
        joblib.dump(model, paths.models / f"forecast_{label}min.joblib")
        del X, y

        va_r, va_c = partition_pairs("validation", h)
        Xv = src.matrix(va_r, va_c, h)
        intervals[h] = forecasting.residual_interval(clean[va_r + h, va_c], model.predict(Xv))
        del Xv

        te_r, te_c = partition_pairs("test", h)
        Xt = src.matrix(te_r, te_c, h)
        yt = clean[te_r + h, te_c].astype(np.float64)
        preds = {
            "model": model.predict(Xt),
            "last_value": forecasting.last_value_baseline(Xt).astype(np.float64),
            "historical_average": forecasting.historical_average_baseline(Xt).astype(np.float64),
        }
        common = ~np.isnan(preds["last_value"]) & ~np.isnan(preds["historical_average"])
        lo, hi = intervals[h]
        inside = (yt >= preds["model"] + lo) & (yt <= preds["model"] + hi)
        forecast_results[label] = {
            name: regression_metrics(yt[common], p[common]) for name, p in preds.items()
        }
        forecast_results[label]["model_all_test_rows"] = regression_metrics(yt, preds["model"])
        forecast_results[label]["test_rows_total"] = int(yt.size)
        forecast_results[label]["common_rows_share_pct"] = float(100 * common.mean())
        forecast_results[label]["interval_p10_p90_residual_mph"] = [lo, hi]
        forecast_results[label]["interval_test_coverage_pct"] = float(100 * inside.mean())
        del Xt, yt, preds

    # 5. Classification (class at t + class_horizon) ---------------------------------------
    ch = cc.class_horizon_minutes // STEP_MINUTES
    logger.info("Classification %s min ahead", ch * STEP_MINUTES)
    tr_r, tr_c = _subsample(*partition_pairs("train", ch), mcfg.classifier_train_rows, rng)
    Xc = classification.classifier_matrix(src.matrix(tr_r, tr_c, ch), tr_c, th)
    yc = class_targets[tr_r + ch, tr_c].astype(int)
    va_r, va_c = partition_pairs("validation", ch)
    Xfv = src.matrix(va_r, va_c, ch)
    Xcv = classification.classifier_matrix(Xfv, va_c, th)
    ycv = class_targets[va_r + ch, va_c].astype(int)
    persist_v = classification.persistence_classes(Xfv, va_c, th)
    common_v = ~np.isnan(persist_v)
    te_r, te_c = partition_pairs("test", ch)
    Xf = src.matrix(te_r, te_c, ch)
    Xct = classification.classifier_matrix(Xf, te_c, th)
    yct = class_targets[te_r + ch, te_c].astype(int)
    pred_persist = classification.persistence_classes(Xf, te_c, th)
    common = ~np.isnan(pred_persist)

    candidates: dict[str, dict] = {}
    fitted = {}
    for name, weight in classification.CLASS_WEIGHT_CANDIDATES.items():
        model = classification.train_classifier(
            Xc,
            yc,
            mcfg.rf_n_estimators,
            mcfg.rf_max_depth,
            mcfg.rf_min_samples_leaf,
            mcfg.n_jobs,
            seed,
            class_weight=weight,
        )
        fitted[name] = model
        pv = model.predict(Xcv)
        pt = model.predict(Xct)
        candidates[name] = {
            "class_weight": weight,
            "validation": classification_metrics(ycv[common_v], pv[common_v], 3),
            "test": classification_metrics(yct[common], pt[common], 3),
            "test_all_rows": classification_metrics(yct, pt, 3),
        }
    selected = max(candidates, key=lambda n: candidates[n]["validation"]["macro_f1"])
    clf = fitted[selected]
    joblib.dump(clf, paths.models / "classifier_15min.joblib")
    train_class_dist = np.bincount(yc, minlength=3)
    class_results = {
        "target": f"class at t + {ch * STEP_MINUTES} min",
        "selection_rule": "highest VALIDATION macro-F1 among class-weight candidates",
        "selected_candidate": selected,
        "candidates": candidates,
        "train_class_distribution": train_class_dist,
        "test_class_distribution": np.bincount(yct, minlength=3),
        "random_forest": candidates[selected]["test"],
        "random_forest_all_test_rows": candidates[selected]["test_all_rows"],
        "persistence_baseline": classification_metrics(
            yct[common], pred_persist[common].astype(int), 3
        ),
        "persistence_baseline_validation": classification_metrics(
            ycv[common_v], persist_v[common_v].astype(int), 3
        ),
        "common_rows_share_pct": float(100 * common.mean()),
    }
    del Xc, yc, Xfv, Xcv, ycv, Xf, Xct, yct, pred_persist, fitted

    # 6. Clustering ---------------------------------------------------------------------
    logger.info("Clustering")
    profiles = clustering.hourly_profiles(clean, index, train_sl)
    complete = ~np.isnan(profiles).any(axis=1)
    k_best, sil, kms = clustering.select_k(
        profiles[complete], range(mcfg.cluster_k_min, mcfg.cluster_k_max + 1), seed
    )
    km = kms[k_best]
    labels = np.full(len(sensors), -1)
    labels[complete] = km.labels_
    joblib.dump(km, paths.models / "kmeans_profiles.joblib")
    cluster_info = clustering.describe_clusters(profiles[complete], km.labels_)

    # 7. Demo outputs (read-only inputs for the API and dashboard) ----------------------
    logger.info("Writing demo outputs")
    all_cols = np.arange(len(sensors))
    test_start = parts.slice("test").start
    demo_day = _choose_demo_day(clean, index, test_start, sensor_ok)
    day_rows = np.flatnonzero(index.normalize() == demo_day)
    day = pd.DataFrame(
        {
            "target_timestamp": np.repeat(index[day_rows], len(sensors)),
            "sensor_id": np.tile(sensors, len(day_rows)),
            "actual": clean[day_rows].ravel(),
        }
    )
    for h in horizons:
        rows = np.repeat(day_rows - h, len(sensors))
        cols = np.tile(all_cols, len(day_rows))
        day[f"pred_{h * STEP_MINUTES}"] = models[h].predict(src.matrix(rows, cols, h))
    numeric = day.select_dtypes("number").columns
    day[numeric] = day[numeric].round(3)
    day.to_csv(demo_dir / "test_day.csv", index=False)

    ref = n_rows - 1
    ref_rows = np.full(len(sensors), ref)
    latest_forecasts = {}
    for h in horizons:
        Xl = src.matrix(ref_rows, all_cols, h)
        p = models[h].predict(Xl)
        lo, hi = intervals[h]
        latest_forecasts[h] = {
            "target_timestamp": index[ref] + pd.Timedelta(minutes=h * STEP_MINUTES),
            "model": p,
            "low": p + lo,
            "high": p + hi,
            "last_value": forecasting.last_value_baseline(Xl),
            "historical_average": forecasting.historical_average_baseline(Xl),
        }
    Xl = src.matrix(ref_rows, all_cols, ch)
    proba = clf.predict_proba(classification.classifier_matrix(Xl, all_cols, th))
    current_speed = clean[ref]
    current_class = th.classify(current_speed)
    latest = {
        "reference_timestamp": index[ref],
        "note": "Historical replay: the last timestamp of the dataset is treated as 'now'.",
        "class_names": CLASS_NAMES,
        "sensors": [
            {
                "sensor_id": s,
                "excluded_low_quality": bool(pre.excluded[j]),
                "current_speed_mph": current_speed[j],
                "current_class": None
                if np.isnan(current_class[j])
                else CLASS_NAMES[int(current_class[j])],
                "class_in_15min_probabilities": dict(zip(CLASS_NAMES, proba[j], strict=True)),
                "class_in_15min": CLASS_NAMES[int(proba[j].argmax())],
                "forecasts": [
                    {
                        "horizon_min": h * STEP_MINUTES,
                        "target_timestamp": f["target_timestamp"],
                        "speed_mph": f["model"][j],
                        "interval_p10_p90_mph": [f["low"][j], f["high"][j]],
                        "last_value_baseline_mph": f["last_value"][j],
                        "historical_average_baseline_mph": f["historical_average"][j],
                    }
                    for h, f in latest_forecasts.items()
                ],
            }
            for j, s in enumerate(sensors)
        ],
    }
    sensor_meta = [
        {
            "sensor_id": s,
            "cluster": int(labels[j]) if labels[j] >= 0 else None,
            "excluded_low_quality": bool(pre.excluded[j]),
            "free_flow_speed_mph": th.free_flow_speed[j],
            "free_flow_min_mph": th.free_min[j],
            "moderate_min_mph": th.moderate_min[j],
            "train_mean_speed_mph": src.sensor_train_mean[j],
        }
        for j, s in enumerate(sensors)
    ]
    for name, payload in (
        ("latest", latest),
        ("sensors", sensor_meta),
        ("clusters", {"k": k_best, "clusters": cluster_info}),
    ):
        (demo_dir / f"{name}.json").write_text(
            json.dumps(to_jsonable(payload), indent=1), encoding="utf-8"
        )

    # 8. Figures --------------------------------------------------------------------
    observed = day.groupby("sensor_id")["actual"].agg(["count", "min", "max"])
    observed = observed[observed["count"] >= 0.95 * len(day_rows)]
    observed = observed[observed.index.isin(sensors[sensor_ok])]
    example_sensor = str((observed["max"] - observed["min"]).idxmax())
    figures = [
        plots.confusion_matrix_figure(
            class_results["random_forest"]["confusion_matrix"],
            CLASS_NAMES,
            "Random forest: class 15 min ahead",
            fig_dir / "01_confusion_matrix.png",
        ),
        plots.cluster_profiles_figure(cluster_info, fig_dir / "02_cluster_profiles.png"),
        plots.forecast_error_figure(
            {k: v for k, v in forecast_results.items()}, fig_dir / "03_forecast_mae_by_horizon.png"
        ),
        plots.forecast_example_figure(day, example_sensor, fig_dir / "04_forecast_example.png"),
    ]

    # 9. Metrics ------------------------------------------------------------------------
    metrics = {
        "provenance": {
            "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_git": source_git,
            "dataset_sha256": sha,
            "runtime_seconds": time.perf_counter() - t0,
        },
        "partitions": parts.describe(),
        "config": {
            "preprocessing": settings.preprocessing.model_dump(),
            "models": mcfg.model_dump(),
            "classification": cc.model_dump(),
        },
        "preprocessing": pre.stats,
        "features": list(FEATURE_NAMES),
        "classification": {
            "rule": f"FFS = P{cc.free_flow_percentile:g} of TRAIN speeds per sensor; Free Flow "
            f">= {cc.free_flow_min_ratio} x FFS; Moderate >= {cc.moderate_min_ratio} x FFS; "
            "else Heavy Congestion",
            "class_names": CLASS_NAMES,
            "free_flow_speed_mph": {
                "min": float(np.nanmin(th.free_flow_speed)),
                "median": float(np.nanmedian(th.free_flow_speed)),
                "max": float(np.nanmax(th.free_flow_speed)),
            },
            **class_results,
        },
        "clustering": {
            "input": "per-sensor mean speed by timestamp hour, TRAIN partition",
            "sensors_clustered": int(complete.sum()),
            "silhouette_by_k": sil,
            "chosen_k": k_best,
            "clusters": cluster_info,
        },
        "forecasting": forecast_results,
        "demo": {
            "reference_timestamp": index[ref],
            "test_day": demo_day,
            "test_day_rule": "full weekday in the test partition with the lowest missing rate",
            "example_sensor": example_sensor,
            "example_sensor_rule": "largest actual speed range on the test day among usable "
            "sensors with >= 95% observed readings",
        },
        "figures": [str(p.relative_to(REPO_ROOT).as_posix()) for p in figures],
    }
    metrics["provenance"]["runtime_seconds"] = time.perf_counter() - t0
    (out_dir / "metrics.json").write_text(
        json.dumps(to_jsonable(metrics), indent=2), encoding="utf-8"
    )
    logger.info("Done in %.0f s", metrics["provenance"]["runtime_seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
