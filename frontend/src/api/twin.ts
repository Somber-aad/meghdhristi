/**
 * Digital Twin state resource.
 *
 * These are the only two endpoints the backend actually implements
 * (backend/app/main.py). Every other capability the dashboard needs is
 * declared — unimplemented — in `capabilities.ts`.
 */

import { getJson, type RequestOptions } from './client';
import { parseTwinState } from './parsers';
import type { TwinState } from './types';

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
