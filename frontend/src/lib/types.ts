// Types mirroring the FastAPI response models (backend/stcp/api/schemas.py).

export type Severity = "info" | "low" | "medium" | "high" | "critical";
export type LogStatus = "new" | "acknowledged" | "dismissed";

export interface Health {
  status: "ok";
  mode: string;
  demo_day: string;
  default_demo_time: string;
  demo_time_range: [string, string];
  step_minutes: number;
  n_sensors: number;
  models_available: Record<string, boolean>;
  artifacts_git_commit: string | null;
  artifacts_git_dirty: boolean | null;
  locations_available: boolean;
  locations_status: string;
}

export interface SensorSummary {
  sensor_id: string;
  cluster: number | null;
  excluded_low_quality: boolean;
  current_speed_mph: number | null;
  current_class: string | null;
  free_flow_speed_mph: number | null;
  latitude?: number | null;
  longitude?: number | null;
}

export interface SensorsResponse {
  timestamp: string;
  count: number;
  sensors: SensorSummary[];
}

export interface ForecastPoint {
  horizon_min: number;
  target_timestamp: string;
  speed_mph: number | null;
  interval_low_mph: number | null;
  interval_high_mph: number | null;
  forecast_class: string | null;
}

export interface Recommendation {
  sensor_id: string;
  timestamp: string;
  severity: Severity;
  confidence: "normal" | "low";
  recommendation: string;
  reasons: string[];
  rules: string[];
  current_class: string | null;
  speed_ratio?: number | null;
  log_id?: number | null;
  status?: LogStatus | null;
  operator_note?: string | null;
}

export interface Thresholds {
  free_flow_speed_mph: number;
  free_flow_min_mph: number;
  moderate_min_mph: number;
  rule: string;
}

export interface SensorDetail extends SensorSummary {
  timestamp: string;
  train_mean_speed_mph: number | null;
  thresholds: Thresholds;
  forecasts: ForecastPoint[];
  recommendation: Recommendation;
}

export interface SeriesPoint {
  timestamp: string;
  actual_mph: number | null;
  pred_15_mph: number | null;
  pred_30_mph: number | null;
  pred_60_mph: number | null;
}

export interface ForecastResponse {
  sensor_id: string;
  timestamp: string;
  forecasts: ForecastPoint[];
  series: SeriesPoint[];
  test_mae_mph: Record<string, number>;
  note: string;
}

export interface Cluster {
  cluster: number;
  n_sensors: number;
  mean_speed_mph: number;
  min_hour: number;
  min_hour_speed_mph: number;
  max_minus_min_mph: number;
  hourly_profile_mph: number[];
}

export interface ClustersResponse {
  k: number;
  silhouette_by_k: Record<string, number>;
  clusters: Cluster[];
  membership: Record<string, number | null>;
  note: string;
}

export interface WorstSensor extends SensorSummary {
  speed_ratio: number;
}

export interface OverviewResponse {
  timestamp: string;
  n_sensors: number;
  sensors_with_reading: number;
  network_mean_speed_mph: number | null;
  class_counts: Record<string, number>;
  severity_counts: Record<Severity, number>;
  worst_sensors: WorstSensor[];
  note: string;
}

export interface RecommendationsResponse {
  timestamp: string;
  count: number;
  items: Recommendation[];
}

export interface LogEntry {
  id: number;
  demo_time: string;
  sensor_id: string;
  severity: Severity;
  recommendation: string;
  why: { reasons?: string[]; rules?: string[] };
  status: LogStatus;
  operator_note: string | null;
  created_at: string;
  updated_at: string;
}

export interface LogResponse {
  count: number;
  items: LogEntry[];
}

export interface JsonDocument<T = Record<string, unknown>> {
  source: string;
  data: T;
}

// Subsets of metrics.json / summary.json used by the UI.
export interface RegressionMetrics {
  n: number;
  mae: number;
  rmse: number;
  mape_pct: number;
}

export interface HorizonMetrics {
  model: RegressionMetrics;
  last_value: RegressionMetrics;
  historical_average: RegressionMetrics;
  test_rows_total: number;
  common_rows_share_pct: number;
  interval_p10_p90_residual_mph: [number, number];
  interval_test_coverage_pct: number;
}

export interface ClassMetrics {
  n: number;
  accuracy: number;
  macro_f1: number;
  per_class_f1: number[];
  confusion_matrix: number[][];
}

export interface ModelMetrics {
  provenance: {
    generated_utc: string;
    source_git: { commit: string | null; dirty: boolean | null };
    dataset_sha256: string;
    runtime_seconds: number;
  };
  partitions: Record<string, { rows: number; start: string; end: string }>;
  preprocessing: {
    train_cap_mph: number;
    outage_rows_total: number;
    outage_rows_train: number;
    flat_readings_masked_total: number;
    sensors_with_flat_runs: number;
    missing_rate_rule: string;
    excluded_sensors: string[];
    fill_method: string;
    fill_limit_steps: number;
    clean_missing_pct: number;
    filled_missing_pct: number;
  };
  classification: {
    rule: string;
    class_names: string[];
    selected_candidate: string;
    selection_rule: string;
    candidates: Record<
      string,
      { class_weight: string | null; validation: ClassMetrics; test: ClassMetrics }
    >;
    persistence_baseline: ClassMetrics;
    persistence_baseline_validation: ClassMetrics;
    test_class_distribution: number[];
  };
  clustering: { silhouette_by_k: Record<string, number>; chosen_k: number };
  forecasting: Record<string, HorizonMetrics>;
}

export interface EdaSummary {
  provenance: {
    generated_utc: string;
    source_git: { commit: string | null; dirty: boolean | null };
    dataset_sha256: string;
  };
  consistency_checks: Record<string, { measured: number; expected: number; match: boolean }>;
  full_dataset_descriptive: {
    shape: [number, number];
    start: string;
    end: string;
    temporal: {
      hourly_profile: { key: number; mean: number; median: number }[];
      hourly_profile_weekdays_only: { key: number; mean: number }[];
      weekday_profile: { weekday: string; mean: number; median: number; n_days: number }[];
    };
    missingness_raw_view: {
      raw_zero_count: number;
      raw_zero_pct: number;
      all_zero_timestamps: number;
      outage_blocks: {
        count: number;
        longest_steps: number;
        top5: { start: string; end: string; n_steps: number }[];
      };
      zero_pct_by_month: Record<string, number>;
      flat_nonzero_runs: {
        count: number;
        runs_at_cap: number;
        runs_below_cap: number;
        sensors_with_runs_below_cap: string[];
      };
      per_partition: Record<string, { raw_zero_pct: number; all_zero_timestamps: number }>;
    };
  };
}
