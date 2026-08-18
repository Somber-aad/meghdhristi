/**
 * Server-state access to the Digital Twin.
 *
 * Components consume these hooks; they never touch `fetch`, the client, or
 * the parsers directly.
 */

import { useQuery, type UseQueryResult } from '@tanstack/react-query';
import { POLL_INTERVAL_MS, POLLING_ENABLED } from '@/config/env';
import { ApiError } from '@/api/errors';
import { AOI_UNIT_ID, fetchTwinPrediction, fetchTwinState, fetchTwinStateForUnit } from '@/api/twin';
import type { StateRecord, TwinPrediction, TwinState } from '@/api/types';

export const twinKeys = {
  all: ['twin'] as const,
  state: (unitId?: string) => ['twin', 'state', unitId ?? 'default'] as const,
  prediction: (unitId: string, variable: string) => ['twin', 'prediction', unitId, variable] as const,
};

/**
 * Retry only failures a retry could plausibly fix.
 *
 * A 404 or a malformed body is a contract problem — hammering the server
 * changes nothing and just delays the error reaching the user.
 */
function retryPolicy(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiError && !error.isRetryable) return false;
  return failureCount < 2;
}

const sharedOptions = {
  retry: retryPolicy,
  staleTime: 30_000,
  // Polling is opt-in and configured centrally (VITE_POLL_INTERVAL_MS).
  // Off by default — the backend has no real-time update path.
  refetchInterval: POLLING_ENABLED ? POLL_INTERVAL_MS : (false as const),
  refetchOnWindowFocus: false,
} as const;

/** `GET /twin/state` — the default Greater Mumbai AOI. */
export function useTwinState(): UseQueryResult<TwinState, ApiError> {
  return useQuery<TwinState, ApiError>({
    queryKey: twinKeys.state(),
    queryFn: ({ signal }) => fetchTwinState({ signal }),
    ...sharedOptions,
  });
}

/** `GET /twin/state/{unit_id}` — a specific spatial unit. */
export function useTwinStateForUnit(
  unitId: string,
  enabled = true,
): UseQueryResult<TwinState, ApiError> {
  return useQuery<TwinState, ApiError>({
    queryKey: twinKeys.state(unitId),
    queryFn: ({ signal }) => fetchTwinStateForUnit(unitId, { signal }),
    enabled: enabled && unitId.length > 0,
    ...sharedOptions,
  });
}

/**
 * `GET /twin/state/{unit_id}/prediction/{variable}` — read-only ML
 * prediction alongside the Twin's own observed state, structurally
 * separated (see backend/app/twin_predictions.py). 503s until a
 * qualifying serving model is persisted; retried like any other
 * transient/availability gap.
 */
export function useTwinPrediction(
  unitId: string,
  variable: string,
  enabled = true,
): UseQueryResult<TwinPrediction, ApiError> {
  return useQuery<TwinPrediction, ApiError>({
    queryKey: twinKeys.prediction(unitId, variable),
    queryFn: ({ signal }) => fetchTwinPrediction(unitId, variable, { signal }),
    enabled: enabled && unitId.length > 0 && variable.length > 0,
    ...sharedOptions,
  });
}

/**
 * Pull one variable's latest record out of a loaded twin state.
 *
 * Returns `undefined` when the variable is absent from the response —
 * distinct from a variable that is present but `pending`.
 */
export function selectVariable(
  state: TwinState | undefined,
  variable: string,
): StateRecord | undefined {
  return state?.variables[variable];
}

export { AOI_UNIT_ID };
