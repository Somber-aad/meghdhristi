/**
 * Registry of backend capabilities the dashboard is built to consume.
 *
 * WHY THIS FILE EXISTS
 * --------------------
 * The FastAPI app (backend/app/main.py) currently implements exactly two
 * routes: `GET /twin/state` and `GET /twin/state/{unit_id}`. The dashboard is
 * designed around a larger surface than that.
 *
 * Rather than stub fake endpoints or fabricate values to fill the gap, every
 * not-yet-existing capability is declared here with:
 *   - the endpoint contract we would integrate against,
 *   - the payload the UI is already typed to accept,
 *   - the REAL reason it does not exist yet.
 *
 * A capability marked `not-implemented` is never fetched. `useCapability`
 * resolves it straight to an `unavailable` view state, so no request is made
 * and no placeholder data is invented.
 *
 * When a route ships, flip `status` to `'integrated'` and add the resource
 * function — no component needs to change.
 *
 * STATUS NOTE: the project's own docs/ lag the working tree. The reasons below
 * reflect the authoritative current state: 2023-2024 acquisition is complete,
 * the unified daily dataset (731 rows, 2023-01-01 to 2024-12-31) and the
 * supervised feature matrix (723 rows, 23 features, target_rainfall_t1) are
 * both built and leakage-tested, but XGBoost training has not been run and no
 * model artifacts exist. The blockers below are therefore about *serving* and
 * *training*, not about missing data.
 */

export type CapabilityStatus = 'integrated' | 'not-implemented';

export type CapabilityId =
  | 'twin.state'
  | 'timeseries.observed'
  | 'rainfall.prediction'
  | 'rainfall.modelMetrics'
  | 'rainfall.featureImportance'
  | 'flood.risk'
  | 'flood.events'
  | 'scenario.simulate'
  | 'catalog.datasets'
  | 'catalog.models';

export interface CapabilityDescriptor {
  id: CapabilityId;
  /** Short human label used in UI headings and status tables. */
  label: string;
  status: CapabilityStatus;
  /** The route we integrate against (existing) or propose (missing). */
  endpoint: string;
  /** What the UI is typed to render once this exists. */
  expects: string;
  /**
   * Why it does not exist yet. Sourced from the real project state — never a
   * generic "coming soon".
   */
  blockedBy?: string;
  /** Roadmap phase that would deliver it (docs/ROADMAP.md numbering). */
  phase?: string;
}

export const CAPABILITIES: Record<CapabilityId, CapabilityDescriptor> = {
  'twin.state': {
    id: 'twin.state',
    label: 'Digital Twin state',
    status: 'integrated',
    endpoint: 'GET /twin/state',
    expects:
      'Spatial unit geometry plus the latest state record per variable, each with an explicit available / pending / unavailable status.',
    phase: 'Phase 3',
  },

  'timeseries.observed': {
    id: 'timeseries.observed',
    label: 'Observed climate time series',
    status: 'not-implemented',
    endpoint: 'GET /timeseries/{variable}?from={date}&to={date}',
    expects:
      'An ordered array of { date, value } for one variable, with missing dates either absent or explicitly null.',
    blockedBy:
      'The data exists on disk — the unified Greater Mumbai daily dataset covers 2023-01-01 to 2024-12-31 (731 rows, no missing calendar dates) — but no HTTP route exposes it. The Digital Twin state engine stores only the latest record per variable, not history.',
    phase: 'Phase 10',
  },

  'rainfall.prediction': {
    id: 'rainfall.prediction',
    label: 'Rainfall prediction',
    status: 'not-implemented',
    endpoint: 'GET /predictions/rainfall',
    expects:
      'Next-day (T+1) rainfall prediction for the AOI: predicted value, target date, units, model id, and an uncertainty interval where the model legitimately provides one.',
    blockedBy:
      'The supervised feature matrix is complete and leakage-tested (723 rows, 2023-01-08 to 2024-12-30, 23 features, target_rainfall_t1), but XGBoost training has not yet been run and no model artifact exists. No prediction can be served because none has been produced.',
    phase: 'Phase 4',
  },

  'rainfall.modelMetrics': {
    id: 'rainfall.modelMetrics',
    label: 'Rainfall model metrics',
    status: 'not-implemented',
    endpoint: 'GET /models/rainfall/metrics',
    expects:
      'Held-out MAE and RMSE, the naive-persistence baseline they are compared against, the split boundaries, and the evaluated row count.',
    blockedBy:
      'No model has been trained, so no evaluation metrics exist. ml/evaluate.py implements MAE/RMSE against a persistence baseline, but it has never been run on real data.',
    phase: 'Phase 4',
  },

  'rainfall.featureImportance': {
    id: 'rainfall.featureImportance',
    label: 'Rainfall feature importance',
    status: 'not-implemented',
    endpoint: 'GET /models/rainfall/feature-importance',
    expects:
      'Ranked { feature, importance } pairs for the 23 feature columns, with the importance measure named (gain / weight / cover).',
    blockedBy:
      'Feature importance is a property of a fitted booster. No booster has been fitted yet.',
    phase: 'Phase 4',
  },

  'flood.risk': {
    id: 'flood.risk',
    label: 'Flood risk assessment',
    status: 'not-implemented',
    endpoint: 'GET /risk/flood',
    expects:
      'A validated flood-risk result for the AOI: hazard level, contributing factors, exposed population, and the model that produced it.',
    blockedBy:
      'No flood hazard engine (Phase 6) or risk/exposure model (Phase 7) has been started. Flood risk is NOT derivable in the frontend from a rainfall figure — it requires hazard modelling against elevation and drainage, plus population exposure, none of which exist.',
    phase: 'Phases 6-7',
  },

  'flood.events': {
    id: 'flood.events',
    label: 'Historical flood events',
    status: 'not-implemented',
    endpoint: 'GET /events/flood',
    expects:
      'Recorded historical flood events for the AOI: date, extent geometry, severity, and source dataset.',
    blockedBy:
      'The `flood_events_extent` variable is registered in the Digital Twin but is still pending — its candidate source (Global Flood Database via GEE) has unconfirmed Mumbai coverage. See the live status on the Data & Models page.',
    phase: 'Phase 6',
  },

  'scenario.simulate': {
    id: 'scenario.simulate',
    label: 'What-if scenario simulation',
    status: 'not-implemented',
    endpoint: 'POST /scenarios/simulate',
    expects:
      'Given rainfall intensity, duration and antecedent soil saturation, returns the simulated hazard/risk response for the AOI plus the baseline it is compared against.',
    blockedBy:
      'The what-if simulation engine (Phase 8) has not been started. It depends on the flood hazard engine, which also does not exist. Simulating this in the browser would fabricate a scientific result.',
    phase: 'Phase 8',
  },

  'catalog.datasets': {
    id: 'catalog.datasets',
    label: 'Dataset catalogue',
    status: 'not-implemented',
    endpoint: 'GET /catalog/datasets',
    expects:
      'Per-dataset coverage: source, variable, temporal range, row count, native resolution and processing provenance.',
    blockedBy:
      'Coverage metadata exists as .meta.json sidecars beside each processed file, but no route reads them. Until one does, the only live dataset signal available to this UI is the per-variable status in the Digital Twin state.',
    phase: 'Phase 10',
  },

  'catalog.models': {
    id: 'catalog.models',
    label: 'Model registry',
    status: 'not-implemented',
    endpoint: 'GET /catalog/models',
    expects:
      'Per-model status: trained / blocked / unavailable, training window, artifact id and evaluation summary.',
    blockedBy:
      'No model registry route exists, and no model artifacts have been created to register. `ml/pipeline.py` can report a status, but it is reachable only through the CLI, not over HTTP.',
    phase: 'Phase 10',
  },
};

export function getCapability(id: CapabilityId): CapabilityDescriptor {
  return CAPABILITIES[id];
}

export function listCapabilities(): CapabilityDescriptor[] {
  return Object.values(CAPABILITIES);
}
