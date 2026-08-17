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
 * STATUS NOTE: XGBoost training has since run (Experiments 1-6; the serving
 * model is Experiment 6, a two-stage occurrence+log-amount formulation) and
 * backend/app/rainfall.py now serves prediction/metrics/feature-importance/
 * observed-timeseries/What-If over HTTP. Those five capabilities below are
 * `integrated`. flood.risk, flood.events, scenario.simulate (the
 * *flood-hazard* What-If, not the rainfall-model one), catalog.datasets and
 * catalog.models remain genuinely not-implemented — they depend on the
 * flood hazard/risk engines (Phases 6-7) and the model/dataset registry
 * (Phase 10), none of which exist yet.
 */

export type CapabilityStatus = 'integrated' | 'not-implemented';

export type CapabilityId =
  | 'twin.state'
  | 'timeseries.observed'
  | 'rainfall.prediction'
  | 'rainfall.modelMetrics'
  | 'rainfall.featureImportance'
  | 'rainfall.scenario'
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
    status: 'integrated',
    endpoint: 'GET /timeseries/{variable}?from={date}&to={date}',
    expects:
      'An ordered array of { date, value } for one variable, with missing dates either absent or explicitly null.',
    phase: 'Phase 4',
  },

  'rainfall.prediction': {
    id: 'rainfall.prediction',
    label: 'Rainfall prediction',
    status: 'integrated',
    endpoint: 'GET /rainfall/prediction',
    expects:
      'Next-day (T+1) rainfall prediction for the AOI: predicted value, target date, units, and model id. Served from the persisted Experiment 6 artifact; the prediction targets the day after the historical dataset ends (2025-01-01, since the source series ends 2024-12-31) — explicitly labelled is_real_time: false, not a live forecast.',
    phase: 'Phase 4',
  },

  'rainfall.modelMetrics': {
    id: 'rainfall.modelMetrics',
    label: 'Rainfall model metrics',
    status: 'integrated',
    endpoint: 'GET /rainfall/metrics',
    expects:
      'Held-out MAE/RMSE and per-regime (dry/wet/heavy) metrics for the serving model (Experiment 6), plus the same for the prior formulation (Experiment 5) for comparison — Experiment 6 has lower test MAE but higher test RMSE, so it is explicitly not presented as universally better.',
    phase: 'Phase 4',
  },

  'rainfall.featureImportance': {
    id: 'rainfall.featureImportance',
    label: 'Rainfall feature importance',
    status: 'integrated',
    endpoint: 'GET /rainfall/feature-importance?importance_type={weight|gain|cover}',
    expects:
      'Ranked { feature, importance } pairs per stage (occurrence / amount) of the two-stage model, with the importance measure named.',
    phase: 'Phase 4',
  },

  'rainfall.scenario': {
    id: 'rainfall.scenario',
    label: 'Rainfall model What-If',
    status: 'integrated',
    endpoint: 'POST /rainfall/scenario',
    expects:
      'Given a baseline and a perturbed 7-day rainfall observation window for the same forecast date, returns both predictions from the SAME persisted model plus absolute/percent change. This is inference-time sensitivity analysis, not causal modelling and not a flood-hazard simulation — see the "flood-hazard What-If" section below, which remains genuinely blocked.',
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
