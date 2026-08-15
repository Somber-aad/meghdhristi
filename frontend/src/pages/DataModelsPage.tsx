/**
 * Data & Models page.
 *
 * HONEST STATE: Exposes the real current status of:
 *
 *   A. Datasets — the Digital Twin per-variable live status (real API data)
 *      plus static facts about the unified climate dataset and feature matrix
 *      that are known from the project state but not yet served over HTTP.
 *
 *   B. Models — the real model registry status (no models trained, no
 *      artifacts, ml/pipeline.py reachable only through the CLI).
 *
 *   C. Capability registry — every declared capability with its status,
 *      endpoint, and blocker reason.
 *
 * Nothing in this page is fabricated — catalogue rows, model metrics, and
 * dataset coverage statistics are sourced from the known project state.
 */

import { useTwinState } from '@/hooks/useTwinState';
import { listCapabilities } from '@/api/capabilities';
import { resolveViewState, viewStateFromRecordStatus } from '@/lib/viewState';
import { useCapability } from '@/hooks/useCapability';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { StateBlock } from '@/components/ui/StateBlock';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { DataTable, type Column } from '@/components/ui/DataTable';
import { formatDate, humanizeVariable } from '@/lib/format';
import type { StateRecord } from '@/api/types';
import styles from './DataModelsPage.module.css';

// ---- Static known-fact rows about the unified dataset ----
// Source: authoritative project state. Not fetched — no HTTP route for this.
const KNOWN_DATASETS = [
  {
    id: 'climate_daily',
    name: 'Unified daily climate dataset',
    variables: 'rainfall, temperature, humidity, soil_moisture',
    period: '2023-01-01 → 2024-12-31',
    rows: 731,
    missingDates: 0,
    source: 'ERA5 / CHIRPS / MODIS (blended)',
    status: 'available' as const,
    note: 'On disk. No HTTP route exposes it yet.',
  },
  {
    id: 'feature_matrix',
    name: 'Supervised feature matrix',
    variables: '23 features + target_rainfall_t1',
    period: '2023-01-08 → 2024-12-30',
    rows: 723,
    missingDates: null,
    source: 'Derived from unified dataset',
    status: 'available' as const,
    note: 'Leakage-tested. No HTTP route exposes it yet.',
  },
  {
    id: 'flood_events',
    name: 'Flood events extent',
    variables: 'flood_events_extent',
    period: 'Unconfirmed',
    rows: null,
    missingDates: null,
    source: 'Global Flood Database (GEE) — coverage unconfirmed',
    status: 'pending' as const,
    note: 'Pending source confirmation.',
  },
] as const;

type KnownDataset = (typeof KNOWN_DATASETS)[number];

const DATASET_COLUMNS: Column<KnownDataset>[] = [
  {
    key: 'name',
    header: 'Dataset',
    render: (row) => (
      <div>
        <span className={styles.datasetName}>{row.name}</span>
        <span className={styles.datasetNote}>{row.note}</span>
      </div>
    ),
  },
  {
    key: 'period',
    header: 'Period',
    render: (row) => row.period,
  },
  {
    key: 'rows',
    header: 'Rows',
    numeric: true,
    render: (row) => (row.rows !== null ? row.rows.toLocaleString('en-IN') : '—'),
  },
  {
    key: 'source',
    header: 'Source',
    render: (row) => <span className={styles.small}>{row.source}</span>,
  },
  {
    key: 'status',
    header: 'Status',
    render: (row) => (
      <StatusBadge
        state={row.status === 'available' ? 'success' : 'pending'}
        size="sm"
      />
    ),
  },
];

export function DataModelsPage() {
  const query = useTwinState();
  const twinState = resolveViewState({
    isLoading: query.isPending,
    isError: query.isError,
    error: query.error,
    data: query.data,
  });

  const catalogDatasetsCap = useCapability('catalog.datasets');
  const catalogModelsCap = useCapability('catalog.models');

  const allCapabilities = listCapabilities();

  // Live variable rows from the twin state
  const liveVariables: StateRecord[] = query.data
    ? Object.values(query.data.variables)
    : [];

  const VARIABLE_COLUMNS: Column<StateRecord>[] = [
    {
      key: 'variable',
      header: 'Variable',
      render: (row) => (
        <span className="mono">{row.variable}</span>
      ),
    },
    {
      key: 'label',
      header: 'Label',
      render: (row) => humanizeVariable(row.variable),
    },
    {
      key: 'type',
      header: 'State type',
      render: (row) => row.stateType,
    },
    {
      key: 'status',
      header: 'Status',
      render: (row) => (
        <StatusBadge state={viewStateFromRecordStatus(row.status)} size="sm" />
      ),
    },
    {
      key: 'timestamp',
      header: 'Timestamp',
      render: (row) =>
        row.timestamp ? formatDate(row.timestamp) : '—',
    },
    {
      key: 'dataset',
      header: 'Dataset',
      render: (row) => (
        <span className={styles.small}>{row.dataset ?? row.source ?? '—'}</span>
      ),
    },
  ];

  return (
    <div className={styles.page}>
      <PageHeader
        title="Data & Models"
        description="Current state of all datasets, model artifacts, and declared API capabilities."
      />

      {/* === SECTION: Dataset Catalogue === */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Dataset Catalogue</h2>

        {/* Static known-fact rows */}
        <Card
          title="Known Datasets"
          subtitle="Facts sourced from the authoritative project state. No HTTP catalogue route exists yet."
          action={<StatusBadge state="unavailable" label="Catalogue API unavailable" size="sm" />}
        >
          <DataTable<KnownDataset>
            columns={DATASET_COLUMNS}
            rows={[...KNOWN_DATASETS]}
            rowKey={(row) => row.id}
          />
        </Card>

        {/* Live variable status from the twin */}
        <Card
          title="Live Variable Status (Digital Twin)"
          subtitle="Real-time from GET /twin/state — the only live data source currently served."
          action={
            <StatusBadge
              state={twinState === 'success' ? 'success' : twinState}
              size="sm"
            />
          }
        >
          {twinState === 'loading' && (
            <StateBlock state="loading" title="Loading live variable status…" size="md" />
          )}
          {twinState === 'error' && (
            <StateBlock
              state="error"
              title="Could not load live variable status"
              error={query.error}
              onRetry={() => void query.refetch()}
              size="md"
            />
          )}
          {twinState === 'success' && (
            <DataTable<StateRecord>
              columns={VARIABLE_COLUMNS}
              rows={liveVariables}
              rowKey={(row) => String(row.id)}
              emptyMessage="No variables returned by the Digital Twin state."
            />
          )}
        </Card>

        {/* Catalogue API state */}
        <Card
          title={catalogDatasetsCap.descriptor.label}
          action={<StatusBadge state={catalogDatasetsCap.state} size="sm" />}
        >
          <StateBlock
            state="unavailable"
            title="Dataset catalogue API not available"
            message="Coverage metadata exists as .meta.json sidecars beside each processed file, but no route reads them. Until one does, the only live signal is the per-variable status above."
            capability={catalogDatasetsCap.descriptor}
            size="md"
          />
        </Card>
      </section>

      {/* === SECTION: Model Registry === */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Model Registry</h2>
        <Card
          title={catalogModelsCap.descriptor.label}
          action={<StatusBadge state={catalogModelsCap.state} size="sm" />}
        >
          <StateBlock
            state="unavailable"
            title="No model artifacts exist"
            message={
              <>
                <p>
                  <strong>XGBoost rainfall model:</strong> Feature matrix is complete
                  (723 rows, 23 features, leakage-tested). Training has not run.
                  No booster artifact exists. <code>ml/pipeline.py</code> can report
                  a status but is reachable only through the CLI, not over HTTP.
                </p>
                <p>
                  No model registry API route has been built. This table will be populated
                  once a model is trained and a registry endpoint ships (Phase 10).
                </p>
              </>
            }
            capability={catalogModelsCap.descriptor}
            size="lg"
          />
        </Card>
      </section>

      {/* === SECTION: Capability Registry === */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>API Capability Registry</h2>
        <p className={styles.sectionDesc}>
          Every capability the dashboard is designed to consume, including those not
          yet implemented. When a route ships, the corresponding capability is flipped
          to <em>integrated</em> in <code>src/api/capabilities.ts</code> and the UI
          updates automatically.
        </p>

        <Card title="All Capabilities">
          <div className={styles.capGrid}>
            {allCapabilities.map((cap) => (
              <div key={cap.id} className={styles.capCard}>
                <div className={styles.capHeader}>
                  <span className={styles.capLabel}>{cap.label}</span>
                  <StatusBadge
                    state={cap.status === 'integrated' ? 'success' : 'unavailable'}
                    label={cap.status === 'integrated' ? 'Integrated' : 'Not implemented'}
                    size="sm"
                  />
                </div>
                <code className={styles.capEndpoint}>{cap.endpoint}</code>
                {cap.blockedBy && (
                  <p className={styles.capBlocker}>{cap.blockedBy}</p>
                )}
                {cap.phase && (
                  <span className={styles.capPhase}>{cap.phase}</span>
                )}
              </div>
            ))}
          </div>
        </Card>
      </section>
    </div>
  );
}
