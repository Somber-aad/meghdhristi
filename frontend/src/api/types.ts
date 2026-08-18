/**
 * Types mirroring the ACTUAL FastAPI contract.
 *
 * Source of truth: backend/app/main.py -> digital_twin/state.py
 * (`TwinState.get_full_twin_state`), which returns raw SQLite rows from
 * `spatial_units` and `state_records` (digital_twin/db.py).
 *
 * Two shapes are modelled deliberately:
 *   - `Raw*`    — exactly what the wire delivers, including the columns that
 *                 arrive as JSON *strings* rather than structured values.
 *   - unprefixed — the parsed, camelCase form the UI consumes.
 *
 * No field here is invented. Anything the backend does not send lives in
 * src/api/capabilities.ts as an explicitly-unavailable capability instead.
 */

import type { Geometry } from 'geojson';

/** digital_twin/models.py :: StateType */
export type StateType =
  | 'observed'
  | 'derived'
  | 'predicted'
  | 'hazard'
  | 'risk';

/** digital_twin/models.py :: StateStatus */
export type StateStatus = 'available' | 'pending' | 'unavailable';

/** digital_twin/models.py :: APPROVED_VARIABLES */
export const APPROVED_VARIABLES = [
  'rainfall',
  'temperature',
  'humidity',
  'soil_moisture',
  'elevation_dem',
  'population',
  'flood_events_extent',
] as const;

export type ApprovedVariable = (typeof APPROVED_VARIABLES)[number];

// ---------------------------------------------------------------------------
// Wire shapes
// ---------------------------------------------------------------------------

/** A row of `spatial_units`. Note `geometry_geojson` and `bbox` are strings. */
export interface RawSpatialUnit {
  unit_id: string;
  kind: string;
  /** JSON-encoded GeoJSON *geometry* (not a Feature, not a FeatureCollection). */
  geometry_geojson: string;
  crs: string;
  /** JSON-encoded `[minLon, minLat, maxLon, maxLat]`, or null. */
  bbox: string | null;
  area_km2: number | null;
  created_at: string;
}

/** A row of `state_records`. */
export interface RawStateRecord {
  id: number;
  unit_id: string;
  variable: string;
  state_type: string;
  status: string;
  timestamp: string | null;
  value: number | null;
  unit_of_measure: string | null;
  source: string | null;
  dataset: string | null;
  processing_version: string | null;
  inserted_at: string;
}

/** `GET /twin/state` and `GET /twin/state/{unit_id}` body. */
export interface RawTwinStateResponse {
  spatial_unit: RawSpatialUnit;
  /** Keyed by variable name; latest record per variable. */
  variables: Record<string, RawStateRecord>;
}

/** FastAPI's HTTPException body (`{"detail": "..."}`). */
export interface ApiErrorBody {
  detail?: string;
}

// ---------------------------------------------------------------------------
// Parsed shapes
// ---------------------------------------------------------------------------

export type BBox = [number, number, number, number];

export interface SpatialUnit {
  unitId: string;
  kind: string;
  /** Parsed GeoJSON geometry, ready for Leaflet. */
  geometry: Geometry;
  crs: string;
  bbox: BBox | null;
  areaKm2: number | null;
  createdAt: string;
}

export interface StateRecord {
  id: number;
  unitId: string;
  variable: string;
  stateType: StateType;
  status: StateStatus;
  timestamp: string | null;
  value: number | null;
  unitOfMeasure: string | null;
  /**
   * Free-text provenance string. For `pending` variables the backend uses this
   * to carry the *reason* it is pending, so it is surfaced verbatim in the UI
   * rather than replaced with a generic message.
   */
  source: string | null;
  dataset: string | null;
  processingVersion: string | null;
  insertedAt: string;
}

export interface TwinState {
  spatialUnit: SpatialUnit;
  variables: Record<string, StateRecord>;
  /** Client-side receipt time — the payload carries no server timestamp. */
  retrievedAt: string;
}

// ---------------------------------------------------------------------------
// Rainfall inference — GET /timeseries/{variable}, GET /rainfall/prediction,
// GET /rainfall/metrics, GET /rainfall/feature-importance,
// POST /rainfall/scenario. Source of truth: backend/app/rainfall.py ->
// backend/app/schemas.py -> ml/inference.py.
// ---------------------------------------------------------------------------

export interface RawTimeseriesPoint {
  date: string;
  value: number;
}

export interface RawTimeseriesResponse {
  variable: string;
  unit_of_measure: string | null;
  source_timeseries: string;
  from_date: string;
  to_date: string;
  count: number;
  observations: RawTimeseriesPoint[];
}

export interface RawRainfallPrediction {
  prediction_mm: number;
  unit: string;
  forecast_date: string;
  /** Only present on GET /rainfall/prediction, not on a scenario leg. */
  last_observed_date: string | null;
  is_real_time: boolean | null;
  model_run_id: string;
  model_experiment: string;
  model_type: string;
  wet_probability: number | null;
  decision_threshold: number | null;
  feature_vector: Record<string, number>;
  state_type: string;
}

export interface RawTestMetrics {
  mae: number;
  rmse: number;
  n: number;
}

export interface RawModelMetricsSummary {
  run_id: string;
  experiment: string;
  test_metrics: RawTestMetrics;
  /** Per-regime breakdown (dry/wet/heavy/...); shape varies, passed through. */
  test_segmented_metrics: Record<string, unknown> | null;
  test_date_range: [string, string] | null;
  n_train: number | null;
  n_val: number | null;
  n_test: number | null;
}

export interface RawRainfallMetricsResponse {
  primary: RawModelMetricsSummary;
  /** The nearest prior experiment, for the "not universally better" comparison. */
  compare_to: RawModelMetricsSummary | null;
  note: string;
}

export interface RawFeatureImportanceResponse {
  model_run_id: string;
  model_experiment: string;
  importance_type: string;
  stage1_occurrence: Record<string, number> | null;
  stage2_amount: Record<string, number> | null;
  features: Record<string, number> | null;
}

export interface ScenarioRequestBody {
  forecast_date: string;
  baseline_observations: number[];
  scenario_observations: number[];
}

export interface RawScenarioResponse {
  baseline: RawRainfallPrediction;
  scenario: RawRainfallPrediction;
  absolute_change_mm: number;
  /** null when the baseline prediction is 0mm — % change is undefined there. */
  percent_change: number | null;
  model_run_id: string;
  model_experiment: string;
  is_causal: boolean;
  label: string;
}

// ---- Parsed shapes ----

export interface TimeseriesObservation {
  date: string;
  value: number;
}

export interface ObservedTimeseries {
  variable: string;
  unitOfMeasure: string | null;
  sourceTimeseries: string;
  fromDate: string;
  toDate: string;
  count: number;
  observations: TimeseriesObservation[];
}

export interface RainfallPrediction {
  predictionMm: number;
  unit: string;
  forecastDate: string;
  lastObservedDate: string | null;
  isRealTime: boolean | null;
  modelRunId: string;
  modelExperiment: string;
  modelType: string;
  wetProbability: number | null;
  decisionThreshold: number | null;
  featureVector: Record<string, number>;
  stateType: string;
}

export interface TestMetrics {
  mae: number;
  rmse: number;
  n: number;
}

export interface ModelMetricsSummary {
  runId: string;
  experiment: string;
  testMetrics: TestMetrics;
  testSegmentedMetrics: Record<string, unknown> | null;
  testDateRange: [string, string] | null;
  nTrain: number | null;
  nVal: number | null;
  nTest: number | null;
}

export interface RainfallMetrics {
  primary: ModelMetricsSummary;
  compareTo: ModelMetricsSummary | null;
  note: string;
}

export interface FeatureImportance {
  modelRunId: string;
  modelExperiment: string;
  importanceType: string;
  stage1Occurrence: Record<string, number> | null;
  stage2Amount: Record<string, number> | null;
  features: Record<string, number> | null;
}

export interface ScenarioResult {
  baseline: RainfallPrediction;
  scenario: RainfallPrediction;
  absoluteChangeMm: number;
  percentChange: number | null;
  modelRunId: string;
  modelExperiment: string;
  isCausal: boolean;
  label: string;
}

// ---------------------------------------------------------------------------
// Catalogue — GET /catalog/datasets, GET /catalog/models. Source of truth:
// backend/app/catalog.py -> backend/app/schemas.py. Filesystem/metadata
// driven on the backend; fields a .meta.json sidecar doesn't record arrive
// as null, never guessed — parsers.ts passes that through rather than
// defaulting it to a plausible-looking value.
// ---------------------------------------------------------------------------

export interface RawDatasetCatalogEntry {
  dataset_id: string;
  path: string;
  variable: string | null;
  variable_note: string | null;
  source: string | null;
  status: string;
  start_date: string | null;
  end_date: string | null;
  row_count: number | null;
  unit_of_measure: string | null;
  /** null for an AOI-level multi-source table — it has no native grid of its own. */
  native_resolution_deg: number | null;
  processing_method: string | null;
  provenance_url: string | null;
  provenance_dataset: string | null;
  metadata_path: string | null;
  metadata_available: boolean;
  metadata_error: string | null;
}

export interface RawDatasetCatalogResponse {
  count: number;
  datasets: RawDatasetCatalogEntry[];
}

export interface RawModelCatalogEntry {
  run_id: string;
  variable: string;
  experiment: string | null;
  artifact_status: string;
  model_type: string | null;
  train_date_range: [string, string] | null;
  val_date_range: [string, string] | null;
  test_date_range: [string, string] | null;
  n_train: number | null;
  n_val: number | null;
  n_test: number | null;
  feature_columns: string[] | null;
  test_mae: number | null;
  test_rmse: number | null;
  naive_persistence_mae: number | null;
  naive_persistence_rmse: number | null;
  occurrence_metrics: Record<string, unknown> | null;
  is_serving_model: boolean;
  /** A string for a single-source run, or {variable: path} for a multivariate one. */
  source_timeseries: string | Record<string, string> | null;
  metadata_path: string;
  metadata_error: string | null;
}

export interface RawModelCatalogResponse {
  count: number;
  /** null if no persisted run currently qualifies as the designated serving model. */
  serving_run_id: string | null;
  models: RawModelCatalogEntry[];
}

// ---- Parsed shapes ----

export interface DatasetCatalogEntry {
  datasetId: string;
  path: string;
  variable: string | null;
  variableNote: string | null;
  source: string | null;
  status: string;
  startDate: string | null;
  endDate: string | null;
  rowCount: number | null;
  unitOfMeasure: string | null;
  nativeResolutionDeg: number | null;
  processingMethod: string | null;
  provenanceUrl: string | null;
  provenanceDataset: string | null;
  metadataPath: string | null;
  metadataAvailable: boolean;
  metadataError: string | null;
}

export interface DatasetCatalog {
  count: number;
  datasets: DatasetCatalogEntry[];
}

export interface ModelCatalogEntry {
  runId: string;
  variable: string;
  experiment: string | null;
  artifactStatus: string;
  modelType: string | null;
  trainDateRange: [string, string] | null;
  valDateRange: [string, string] | null;
  testDateRange: [string, string] | null;
  nTrain: number | null;
  nVal: number | null;
  nTest: number | null;
  featureColumns: string[] | null;
  testMae: number | null;
  testRmse: number | null;
  naivePersistenceMae: number | null;
  naivePersistenceRmse: number | null;
  occurrenceMetrics: Record<string, unknown> | null;
  isServingModel: boolean;
  sourceTimeseries: string | Record<string, string> | null;
  metadataPath: string;
  metadataError: string | null;
}

export interface ModelCatalog {
  count: number;
  servingRunId: string | null;
  models: ModelCatalogEntry[];
}

// ---------------------------------------------------------------------------
// Digital Twin prediction read-path — GET /twin/state/{unit_id}/prediction/
// {variable}. Source of truth: backend/app/twin_predictions.py ->
// backend/app/schemas.py. `observed` is the Twin's own real stored state
// (may be null if the variable has no record at all); `predicted` is
// recomputed from the persisted ML model on every request and is NEVER
// written back into the Twin — see digital_twin/predictions.py.
// ---------------------------------------------------------------------------

export interface RawTwinObservedSnapshot {
  state_type: string;
  status: string;
  value: number | null;
  unit_of_measure: string | null;
  timestamp: string | null;
  source: string | null;
}

export interface RawTwinPredictedSnapshot {
  state_type: string;
  status: string;
  value: number;
  unit_of_measure: string;
  timestamp: string;
  source: string;
  dataset: string;
  processing_version: string;
  model_run_id: string;
  model_experiment: string;
  is_real_time: boolean;
  last_observed_date: string;
  source_observation_period: [string, string];
}

export interface RawTwinPredictionResponse {
  unit_id: string;
  variable: string;
  observed: RawTwinObservedSnapshot | null;
  predicted: RawTwinPredictedSnapshot;
  note: string;
}

// ---- Parsed shapes ----

export interface TwinObservedSnapshot {
  stateType: string;
  status: string;
  value: number | null;
  unitOfMeasure: string | null;
  timestamp: string | null;
  source: string | null;
}

export interface TwinPredictedSnapshot {
  stateType: string;
  status: string;
  value: number;
  unitOfMeasure: string;
  timestamp: string;
  source: string;
  dataset: string;
  processingVersion: string;
  modelRunId: string;
  modelExperiment: string;
  isRealTime: boolean;
  lastObservedDate: string;
  sourceObservationPeriod: [string, string];
}

export interface TwinPrediction {
  unitId: string;
  variable: string;
  observed: TwinObservedSnapshot | null;
  predicted: TwinPredictedSnapshot;
  note: string;
}
