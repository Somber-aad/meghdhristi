/**
 * Server-state access to the rainfall inference service. Same pattern as
 * `useTwinState.ts`: components never touch `fetch`, the client, or the
 * parsers directly.
 */

import { useMutation, useQuery, type UseMutationResult, type UseQueryResult } from '@tanstack/react-query';
import { ApiError } from '@/api/errors';
import {
  fetchFeatureImportance,
  fetchRainfallMetrics,
  fetchRainfallPrediction,
  fetchTimeseries,
  postRainfallScenario,
} from '@/api/rainfall';
import type {
  FeatureImportance,
  ObservedTimeseries,
  RainfallMetrics,
  RainfallPrediction,
  ScenarioRequestBody,
  ScenarioResult,
} from '@/api/types';

function retryPolicy(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiError && !error.isRetryable) return false;
  return failureCount < 2;
}

const sharedOptions = {
  retry: retryPolicy,
  staleTime: 30_000,
  refetchOnWindowFocus: false,
} as const;

export const rainfallKeys = {
  all: ['rainfall'] as const,
  timeseries: (variable: string, from?: string, to?: string) =>
    ['rainfall', 'timeseries', variable, from ?? null, to ?? null] as const,
  prediction: () => ['rainfall', 'prediction'] as const,
  metrics: () => ['rainfall', 'metrics'] as const,
  featureImportance: (type: string) => ['rainfall', 'feature-importance', type] as const,
};

/** `GET /timeseries/{variable}` */
export function useTimeseries(
  variable: string,
  range?: { from?: string; to?: string },
  enabled = true,
): UseQueryResult<ObservedTimeseries, ApiError> {
  return useQuery<ObservedTimeseries, ApiError>({
    queryKey: rainfallKeys.timeseries(variable, range?.from, range?.to),
    queryFn: ({ signal }) => fetchTimeseries(variable, range, { signal }),
    enabled,
    ...sharedOptions,
  });
}

/** `GET /rainfall/prediction` */
export function useRainfallPrediction(
  enabled = true,
): UseQueryResult<RainfallPrediction, ApiError> {
  return useQuery<RainfallPrediction, ApiError>({
    queryKey: rainfallKeys.prediction(),
    queryFn: ({ signal }) => fetchRainfallPrediction({ signal }),
    enabled,
    ...sharedOptions,
  });
}

/** `GET /rainfall/metrics` */
export function useRainfallMetrics(): UseQueryResult<RainfallMetrics, ApiError> {
  return useQuery<RainfallMetrics, ApiError>({
    queryKey: rainfallKeys.metrics(),
    queryFn: ({ signal }) => fetchRainfallMetrics({ signal }),
    ...sharedOptions,
  });
}

/** `GET /rainfall/feature-importance` */
export function useFeatureImportance(
  importanceType: 'weight' | 'gain' | 'cover' = 'gain',
): UseQueryResult<FeatureImportance, ApiError> {
  return useQuery<FeatureImportance, ApiError>({
    queryKey: rainfallKeys.featureImportance(importanceType),
    queryFn: ({ signal }) => fetchFeatureImportance(importanceType, { signal }),
    ...sharedOptions,
  });
}

/** `POST /rainfall/scenario` — imperative; the form triggers it on submit. */
export function useRainfallScenario(): UseMutationResult<
  ScenarioResult,
  ApiError,
  ScenarioRequestBody
> {
  return useMutation<ScenarioResult, ApiError, ScenarioRequestBody>({
    mutationFn: (body) => postRainfallScenario(body),
  });
}
