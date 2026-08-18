/**
 * Dataset/model catalogue resources — backend/app/catalog.py.
 *
 * Same pattern as src/api/twin.ts / src/api/rainfall.ts: thin wrappers
 * around `getJson` plus a runtime parser. Consumed only through
 * src/hooks/useCatalog.ts.
 */

import { getJson, type RequestOptions } from './client';
import { parseDatasetCatalog, parseModelCatalog } from './parsers';
import type { DatasetCatalog, ModelCatalog } from './types';

/** `GET /catalog/datasets` — every discovered processed dataset + its metadata. */
export async function fetchDatasetCatalog(options?: RequestOptions): Promise<DatasetCatalog> {
  return parseDatasetCatalog(await getJson('/catalog/datasets', options));
}

/** `GET /catalog/models` — every discovered persisted model run + which is serving. */
export async function fetchModelCatalog(options?: RequestOptions): Promise<ModelCatalog> {
  return parseModelCatalog(await getJson('/catalog/models', options));
}
