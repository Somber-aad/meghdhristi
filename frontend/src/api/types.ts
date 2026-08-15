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
