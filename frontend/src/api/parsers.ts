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
  RawSpatialUnit,
  RawStateRecord,
  RawTwinStateResponse,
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
