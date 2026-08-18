/**
 * Digital Twin state resource.
 *
 * These are the only two endpoints the backend actually implements
 * (backend/app/main.py). Every other capability the dashboard needs is
 * declared — unimplemented — in `capabilities.ts`.
 */

import { getJson, type RequestOptions } from './client';
import { parseTwinPrediction, parseTwinState } from './parsers';
import type { TwinPrediction, TwinState } from './types';

/** Default AOI unit id — `digital_twin/study_area.py :: AOI_UNIT_ID`. */
export const AOI_UNIT_ID = 'greater_mumbai_aoi';

/** `GET /twin/state` — the default (AOI) spatial unit. */
export async function fetchTwinState(options?: RequestOptions): Promise<TwinState> {
  return parseTwinState(await getJson('/twin/state', options));
}

/** `GET /twin/state/{unit_id}` — 404s for an unregistered unit. */
export async function fetchTwinStateForUnit(
  unitId: string,
  options?: RequestOptions,
): Promise<TwinState> {
  const encoded = encodeURIComponent(unitId);
  return parseTwinState(await getJson(`/twin/state/${encoded}`, options));
}

/**
 * `GET /twin/state/{unit_id}/prediction/{variable}` — read-only prediction
 * representation (backend/app/twin_predictions.py). Never persists
 * anything; `predicted` is recomputed from the serving ML model on every
 * call and kept structurally separate from `observed`, the Twin's actual
 * stored state. 503s if no qualifying serving model is currently
 * persisted, 404s for an unknown unit or a variable with no trained model.
 */
export async function fetchTwinPrediction(
  unitId: string,
  variable: string,
  options?: RequestOptions,
): Promise<TwinPrediction> {
  const encodedUnit = encodeURIComponent(unitId);
  const encodedVariable = encodeURIComponent(variable);
  return parseTwinPrediction(
    await getJson(`/twin/state/${encodedUnit}/prediction/${encodedVariable}`, options),
  );
}
