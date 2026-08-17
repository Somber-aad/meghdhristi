/**
 * Helpers for building a What-If request from an existing prediction.
 *
 * `ml/inference.py`'s `feature_vector` is keyed `lag_1..lag_7` where
 * `lag_1` is the MOST RECENT observation and `lag_7` the OLDEST (see
 * `RainfallModel.predict_t_plus_1`'s docstring). The scenario endpoint's
 * `*_observations` arrays use the opposite convention — oldest first —
 * matching what a human fills a form in as "day -7 ... day -1". This
 * module is the one place that conversion happens.
 */

import type { RainfallPrediction } from '@/api/types';

const LAG_KEYS_OLDEST_FIRST = [
  'lag_7',
  'lag_6',
  'lag_5',
  'lag_4',
  'lag_3',
  'lag_2',
  'lag_1',
] as const;

/** Day labels matching LAG_KEYS_OLDEST_FIRST, for form field captions. */
export const SCENARIO_DAY_LABELS = ['Day -7', 'Day -6', 'Day -5', 'Day -4', 'Day -3', 'Day -2', 'Day -1'] as const;

/**
 * Reconstructs the oldest-first 7-day observation window from a
 * prediction's `featureVector`. Returns `null` if the prediction doesn't
 * carry all 7 lag features (e.g. an unrecognised/future model shape).
 */
export function observationsFromFeatureVector(
  featureVector: RainfallPrediction['featureVector'],
): number[] | null {
  const values = LAG_KEYS_OLDEST_FIRST.map((key) => featureVector[key]);
  if (values.some((v) => typeof v !== 'number' || !Number.isFinite(v))) return null;
  return values;
}
