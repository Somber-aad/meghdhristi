/**
 * Rainfall inference resources — the XGBoost prediction service exposed
 * over HTTP by backend/app/rainfall.py.
 *
 * Mirrors src/api/twin.ts's shape: thin wrappers around `getJson`/`postJson`
 * plus a runtime parser. Consumed only through `src/hooks/useRainfall.ts`.
 */

import { getJson, postJson, type RequestOptions } from './client';
import {
  parseFeatureImportance,
  parseObservedTimeseries,
  parseRainfallMetrics,
  parseRainfallPrediction,
  parseScenarioResult,
} from './parsers';
import type {
  FeatureImportance,
  ObservedTimeseries,
  RainfallMetrics,
  RainfallPrediction,
  ScenarioRequestBody,
  ScenarioResult,
} from './types';

/** `GET /timeseries/{variable}` — observed history for a supported variable. */
export async function fetchTimeseries(
  variable: string,
  range?: { from?: string; to?: string },
  options?: RequestOptions,
): Promise<ObservedTimeseries> {
  const params = new URLSearchParams();
  if (range?.from) params.set('from', range.from);
  if (range?.to) params.set('to', range.to);
  const query = params.toString();
  const path = `/timeseries/${encodeURIComponent(variable)}${query ? `?${query}` : ''}`;
  return parseObservedTimeseries(await getJson(path, options));
}

/** `GET /rainfall/prediction` — the current T+1 forecast (historical, not real-time). */
export async function fetchRainfallPrediction(
  options?: RequestOptions,
): Promise<RainfallPrediction> {
  return parseRainfallPrediction(await getJson('/rainfall/prediction', options));
}

/** `GET /rainfall/metrics` — held-out evaluation metrics for the serving model. */
export async function fetchRainfallMetrics(options?: RequestOptions): Promise<RainfallMetrics> {
  return parseRainfallMetrics(await getJson('/rainfall/metrics', options));
}

/** `GET /rainfall/feature-importance` — ranked feature importance for the serving model. */
export async function fetchFeatureImportance(
  importanceType: 'weight' | 'gain' | 'cover' = 'gain',
  options?: RequestOptions,
): Promise<FeatureImportance> {
  const path = `/rainfall/feature-importance?importance_type=${importanceType}`;
  return parseFeatureImportance(await getJson(path, options));
}

/**
 * `POST /rainfall/scenario` — What-If: baseline vs. perturbed lag inputs
 * through the SAME persisted model. Not causal, not a flood-hazard
 * simulation — see `ScenarioResult.label`.
 */
export async function postRainfallScenario(
  body: ScenarioRequestBody,
  options?: RequestOptions,
): Promise<ScenarioResult> {
  return parseScenarioResult(await postJson('/rainfall/scenario', body, options));
}
