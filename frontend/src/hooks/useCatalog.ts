/**
 * Server-state access to the dataset/model catalogue. Same pattern as
 * useRainfall.ts / useTwinState.ts: components never touch `fetch`, the
 * client, or the parsers directly.
 */

import { useQuery, type UseQueryResult } from '@tanstack/react-query';
import { ApiError } from '@/api/errors';
import { fetchDatasetCatalog, fetchModelCatalog } from '@/api/catalog';
import type { DatasetCatalog, ModelCatalog } from '@/api/types';

function retryPolicy(failureCount: number, error: unknown): boolean {
  if (error instanceof ApiError && !error.isRetryable) return false;
  return failureCount < 2;
}

const sharedOptions = {
  retry: retryPolicy,
  staleTime: 30_000,
  refetchOnWindowFocus: false,
} as const;

export const catalogKeys = {
  all: ['catalog'] as const,
  datasets: () => ['catalog', 'datasets'] as const,
  models: () => ['catalog', 'models'] as const,
};

/** `GET /catalog/datasets` */
export function useDatasetCatalog(): UseQueryResult<DatasetCatalog, ApiError> {
  return useQuery<DatasetCatalog, ApiError>({
    queryKey: catalogKeys.datasets(),
    queryFn: ({ signal }) => fetchDatasetCatalog({ signal }),
    ...sharedOptions,
  });
}

/** `GET /catalog/models` */
export function useModelCatalog(): UseQueryResult<ModelCatalog, ApiError> {
  return useQuery<ModelCatalog, ApiError>({
    queryKey: catalogKeys.models(),
    queryFn: ({ signal }) => fetchModelCatalog({ signal }),
    ...sharedOptions,
  });
}
