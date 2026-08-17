/**
 * Runtime validation + normalisation of API payloads.
 *
 * Written by hand rather than with a schema library: the surface is one
 * endpoint, and doing it explicitly keeps the exact backend quirks visible —
 * in particular that `geometry_geojson` and `bbox` arrive as JSON **strings**
 * because `digital_twin/state.py` returns raw SQLite rows.
 *
 * Anything that does not match throws `ApiError('malformed')`. Nothing is
 * silently defaulted into a plausible-looking value.
 */

import type { Geometry } from 'geojson';
import { ApiError } from './errors';
import type {
  BBox,
  FeatureImportance,
  ModelMetricsSummary,
  ObservedTimeseries,
  RainfallMetrics,
  RainfallPrediction,
  RawFeatureImportanceResponse,
  RawModelMetricsSummary,
  RawRainfallMetricsResponse,
  RawRainfallPrediction,
  RawScenarioResponse,
  RawSpatialUnit,
  RawStateRecord,
  RawTimeseriesResponse,
  RawTwinStateResponse,
  ScenarioResult,
  SpatialUnit,
  StateRecord,
  StateStatus,
  StateType,
  TwinState,
} from './types';

const STATE_TYPES: readonly string[] = [
  'observed',
  'derived',
  'predicted',
  'hazard',
  'risk',
];
const STATE_STATUSES: readonly string[] = ['available', 'pending', 'unavailable'];

const GEOMETRY_TYPES: readonly string[] = [
  'Point',
  'MultiPoint',
  'LineString',
  'MultiLineString',
  'Polygon',
  'MultiPolygon',
  'GeometryCollection',
];

function malformed(message: string, cause?: unknown): never {
  throw new ApiError('malformed', message, { cause });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function requireString(value: unknown, field: string): string {
  if (typeof value !== 'string') {
    malformed(`Expected "${field}" to be a string, got ${typeof value}.`);
  }
  return value;
}

function optionalString(value: unknown, field: string): string | null {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'string') {
    malformed(`Expected "${field}" to be a string or null, got ${typeof value}.`);
  }
  return value;
}

function optionalNumber(value: unknown, field: string): number | null {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    malformed(`Expected "${field}" to be a finite number or null.`);
  }
  return value;
}

function requireNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    malformed(`Expected "${field}" to be a finite number, got ${typeof value}.`);
  }
  return value;
}

function optionalRecordOfNumbers(
  value: unknown,
  field: string,
): Record<string, number> | null {
  if (value === null || value === undefined) return null;
  if (!isRecord(value)) malformed(`Expected "${field}" to be an object or null.`);
  const out: Record<string, number> = {};
  for (const [key, v] of Object.entries(value)) {
    out[key] = requireNumber(v, `${field}.${key}`);
  }
  return out;
}

/**
 * Parse the JSON-string-encoded GeoJSON geometry from `spatial_units`.
 *
 * The backend stores a bare *geometry* (see `digital_twin/study_area.py`,
 * which does `json.dumps(geojson["features"][0]["geometry"])`), so a Feature
 * or FeatureCollection here would be a contract change worth failing on.
 */
export function parseGeometry(raw: string, field = 'geometry_geojson'): Geometry {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (cause) {
    malformed(`"${field}" was not valid JSON.`, cause);
  }
  if (!isRecord(parsed)) {
    malformed(`"${field}" did not decode to a GeoJSON object.`);
  }
  const type = parsed.type;
  if (typeof type !== 'string' || !GEOMETRY_TYPES.includes(type)) {
    malformed(
      `"${field}" decoded to type "${String(type)}", which is not a GeoJSON geometry.`,
    );
  }
  return parsed as unknown as Geometry;
}

/** Parse the JSON-string-encoded `[minLon, minLat, maxLon, maxLat]`. */
export function parseBBox(raw: string | null | undefined): BBox | null {
  if (raw === null || raw === undefined || raw === '') return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (cause) {
    malformed('"bbox" was not valid JSON.', cause);
  }
  if (!Array.isArray(parsed) || parsed.length !== 4) {
    malformed('"bbox" must decode to an array of 4 numbers.');
  }
  if (!parsed.every((n) => typeof n === 'number' && Number.isFinite(n))) {
    malformed('"bbox" must contain only finite numbers.');
  }
  return parsed as BBox;
}

function parseSpatialUnit(raw: unknown): SpatialUnit {
  if (!isRecord(raw)) malformed('"spatial_unit" is missing or not an object.');
  const unit = raw as unknown as RawSpatialUnit;

  return {
    unitId: requireString(unit.unit_id, 'spatial_unit.unit_id'),
    kind: requireString(unit.kind, 'spatial_unit.kind'),
    geometry: parseGeometry(
      requireString(unit.geometry_geojson, 'spatial_unit.geometry_geojson'),
    ),
    crs: requireString(unit.crs, 'spatial_unit.crs'),
    bbox: parseBBox(optionalString(unit.bbox, 'spatial_unit.bbox')),
    areaKm2: optionalNumber(unit.area_km2, 'spatial_unit.area_km2'),
    createdAt: requireString(unit.created_at, 'spatial_unit.created_at'),
  };
}

function parseStateRecord(raw: unknown, key: string): StateRecord {
  if (!isRecord(raw)) malformed(`variables.${key} is not an object.`);
  const record = raw as unknown as RawStateRecord;

  const stateType = requireString(record.state_type, `variables.${key}.state_type`);
  if (!STATE_TYPES.includes(stateType)) {
    malformed(`variables.${key}.state_type "${stateType}" is not a known state type.`);
  }

  const status = requireString(record.status, `variables.${key}.status`);
  if (!STATE_STATUSES.includes(status)) {
    malformed(`variables.${key}.status "${status}" is not a known status.`);
  }

  const value = optionalNumber(record.value, `variables.${key}.value`);

  // The backend enforces this invariant on write (digital_twin/state.py).
  // Re-checking on read means a violated invariant surfaces as an explicit
  // error rather than being rendered as though it were a real measurement.
  if (status === 'available' && value === null) {
    malformed(`variables.${key} is "available" but carries no value.`);
  }
  if (status !== 'available' && value !== null) {
    malformed(
      `variables.${key} is "${status}" but carries a value (${value}) — ` +
        'missing data must stay explicitly missing.',
    );
  }

  return {
    id: typeof record.id === 'number' ? record.id : -1,
    unitId: requireString(record.unit_id, `variables.${key}.unit_id`),
    variable: requireString(record.variable, `variables.${key}.variable`),
    stateType: stateType as StateType,
    status: status as StateStatus,
    timestamp: optionalString(record.timestamp, `variables.${key}.timestamp`),
    value,
    unitOfMeasure: optionalString(
      record.unit_of_measure,
      `variables.${key}.unit_of_measure`,
    ),
    source: optionalString(record.source, `variables.${key}.source`),
    dataset: optionalString(record.dataset, `variables.${key}.dataset`),
    processingVersion: optionalString(
      record.processing_version,
      `variables.${key}.processing_version`,
    ),
    insertedAt: optionalString(record.inserted_at, `variables.${key}.inserted_at`) ?? '',
  };
}

/** Parse a `GET /twin/state` body into the UI-facing `TwinState`. */
export function parseTwinState(payload: unknown): TwinState {
  if (!isRecord(payload)) {
    malformed('Twin state response was not a JSON object.');
  }

  const rawVariables = (payload as unknown as RawTwinStateResponse).variables;
  if (!isRecord(rawVariables)) {
    malformed('"variables" is missing or not an object.');
  }

  const variables: Record<string, StateRecord> = {};
  for (const [key, value] of Object.entries(rawVariables)) {
    variables[key] = parseStateRecord(value, key);
  }

  return {
    spatialUnit: parseSpatialUnit(
      (payload as unknown as RawTwinStateResponse).spatial_unit,
    ),
    variables,
    retrievedAt: new Date().toISOString(),
  };
}

// ---------------------------------------------------------------------------
// Rainfall inference parsers
// ---------------------------------------------------------------------------

export function parseObservedTimeseries(payload: unknown): ObservedTimeseries {
  if (!isRecord(payload)) malformed('Timeseries response was not a JSON object.');
  const raw = payload as unknown as RawTimeseriesResponse;

  if (!Array.isArray(raw.observations)) {
    malformed('"observations" is missing or not an array.');
  }

  return {
    variable: requireString(raw.variable, 'variable'),
    unitOfMeasure: optionalString(raw.unit_of_measure, 'unit_of_measure'),
    sourceTimeseries: requireString(raw.source_timeseries, 'source_timeseries'),
    fromDate: requireString(raw.from_date, 'from_date'),
    toDate: requireString(raw.to_date, 'to_date'),
    count: requireNumber(raw.count, 'count'),
    observations: raw.observations.map((point, i) => ({
      date: requireString(point.date, `observations[${i}].date`),
      value: requireNumber(point.value, `observations[${i}].value`),
    })),
  };
}

export function parseRainfallPrediction(raw: unknown): RainfallPrediction {
  if (!isRecord(raw)) malformed('Rainfall prediction response was not a JSON object.');
  const p = raw as unknown as RawRainfallPrediction;

  if (!isRecord(p.feature_vector)) {
    malformed('"feature_vector" is missing or not an object.');
  }

  return {
    predictionMm: requireNumber(p.prediction_mm, 'prediction_mm'),
    unit: requireString(p.unit, 'unit'),
    forecastDate: requireString(p.forecast_date, 'forecast_date'),
    lastObservedDate: optionalString(p.last_observed_date, 'last_observed_date'),
    isRealTime: p.is_real_time ?? null,
    modelRunId: requireString(p.model_run_id, 'model_run_id'),
    modelExperiment: requireString(p.model_experiment, 'model_experiment'),
    modelType: requireString(p.model_type, 'model_type'),
    wetProbability: optionalNumber(p.wet_probability, 'wet_probability'),
    decisionThreshold: optionalNumber(p.decision_threshold, 'decision_threshold'),
    featureVector: optionalRecordOfNumbers(p.feature_vector, 'feature_vector') ?? {},
    stateType: requireString(p.state_type, 'state_type'),
  };
}

function parseModelMetricsSummary(raw: unknown, field: string): ModelMetricsSummary {
  if (!isRecord(raw)) malformed(`"${field}" is missing or not an object.`);
  const m = raw as unknown as RawModelMetricsSummary;

  if (!isRecord(m.test_metrics)) {
    malformed(`"${field}.test_metrics" is missing or not an object.`);
  }

  return {
    runId: requireString(m.run_id, `${field}.run_id`),
    experiment: requireString(m.experiment, `${field}.experiment`),
    testMetrics: {
      mae: requireNumber(m.test_metrics.mae, `${field}.test_metrics.mae`),
      rmse: requireNumber(m.test_metrics.rmse, `${field}.test_metrics.rmse`),
      n: requireNumber(m.test_metrics.n, `${field}.test_metrics.n`),
    },
    testSegmentedMetrics: m.test_segmented_metrics ?? null,
    testDateRange: m.test_date_range ?? null,
    nTrain: optionalNumber(m.n_train, `${field}.n_train`),
    nVal: optionalNumber(m.n_val, `${field}.n_val`),
    nTest: optionalNumber(m.n_test, `${field}.n_test`),
  };
}

export function parseRainfallMetrics(payload: unknown): RainfallMetrics {
  if (!isRecord(payload)) malformed('Rainfall metrics response was not a JSON object.');
  const raw = payload as unknown as RawRainfallMetricsResponse;

  return {
    primary: parseModelMetricsSummary(raw.primary, 'primary'),
    compareTo: raw.compare_to ? parseModelMetricsSummary(raw.compare_to, 'compare_to') : null,
    note: requireString(raw.note, 'note'),
  };
}

export function parseFeatureImportance(payload: unknown): FeatureImportance {
  if (!isRecord(payload)) malformed('Feature importance response was not a JSON object.');
  const raw = payload as unknown as RawFeatureImportanceResponse;

  return {
    modelRunId: requireString(raw.model_run_id, 'model_run_id'),
    modelExperiment: requireString(raw.model_experiment, 'model_experiment'),
    importanceType: requireString(raw.importance_type, 'importance_type'),
    stage1Occurrence: optionalRecordOfNumbers(raw.stage1_occurrence, 'stage1_occurrence'),
    stage2Amount: optionalRecordOfNumbers(raw.stage2_amount, 'stage2_amount'),
    features: optionalRecordOfNumbers(raw.features, 'features'),
  };
}

export function parseScenarioResult(payload: unknown): ScenarioResult {
  if (!isRecord(payload)) malformed('Scenario response was not a JSON object.');
  const raw = payload as unknown as RawScenarioResponse;

  return {
    baseline: parseRainfallPrediction(raw.baseline),
    scenario: parseRainfallPrediction(raw.scenario),
    absoluteChangeMm: requireNumber(raw.absolute_change_mm, 'absolute_change_mm'),
    percentChange: optionalNumber(raw.percent_change, 'percent_change'),
    modelRunId: requireString(raw.model_run_id, 'model_run_id'),
    modelExperiment: requireString(raw.model_experiment, 'model_experiment'),
    isCausal: Boolean(raw.is_causal),
    label: requireString(raw.label, 'label'),
  };
}
