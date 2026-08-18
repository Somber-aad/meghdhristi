/**
 * Data & Models page.
 *
 * HONEST STATE: Exposes the real current status of:
 *
 *   A. Datasets — GET /catalog/datasets, discovered live from
 *      data/processed/timeseries/*.csv + their .meta.json sidecars
 *      (backend/app/catalog.py). Nothing here is hardcoded.
 *
 *   B. Models — GET /catalog/models, discovered live from persisted
 *      run directories under data/processed/models/ + their
 *      model.meta.json sidecars. Distinguishes every experiment found
 *      and marks at most one as the serving model — never guessed from
 *      whichever metric looks best.
 *
 *   C. Digital Twin prediction provenance — GET /twin/state/{unit}/
 *      prediction/{variable}: the Twin's real observed rainfall state
 *      next to a freshly-computed prediction, kept visibly distinct.
 *
 *   D. Capability registry — every declared capability with its status,
 *      endpoint, and blocker reason.
 *
 * Nothing in this page is fabricated — every row comes from a live HTTP
 * response or is honestly shown as loading/pending/unavailable/error.
 */

import { useTwinState, useTwinPrediction } from '@/hooks/useTwinState';
import { useDatasetCatalog, useModelCatalog } from '@/hooks/useCatalog';
import { AOI_UNIT_ID } from '@/api/twin';
import { listCapabilities } from '@/api/capabilities';
import { resolveViewState, viewStateFromRecordStatus } from '@/lib/viewState';
import { useCapability } from '@/hooks/useCapability';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { StateBlock } from '@/components/ui/StateBlock';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { DataTable, type Column } from '@/components/ui/DataTable';
import { formatDate, humanizeVariable } from '@/lib/format';
import type { DatasetCatalogEntry, ModelCatalogEntry, StateRecord, StateStatus } from '@/api/types';
import styles from './DataModelsPage.module.css';

const DATASET_COLUMNS: Column<DatasetCatalogEntry>[] = [
  {
    key: 'dataset',
    header: 'Dataset',
    render: (row) => (
      <div>
        <span className={styles.datasetName}>{row.datasetId}</span>
        <span className={styles.datasetNote}>{row.path}</span>
      </div>
    ),
  },
  {
    key: 'variable',
    header: 'Variable',
    render: (row) => (row.variable ? <span className="mono">{row.variable}</span> : '—'),
  },
  {
    key: 'range',
    header: 'Date range',
    render: (row) =>
      row.startDate && row.endDate ? `${row.startDate} → ${row.endDate}` : '—',
  },
  {
    key: 'rowCount',
    header: 'Rows',
    numeric: true,
    render: (row) => (row.rowCount !== null ? row.rowCount.toLocaleString('en-IN') : '—'),
  },
  {
    key: 'resolution',
    header: 'Native resolution',
    render: (row) =>
      row.nativeResolutionDeg !== null ? `${row.nativeResolutionDeg}°` : '—',
  },
  {
    key: 'source',
    header: 'Source',
    render: (row) => <span className={styles.small}>{row.source ?? '—'}</span>,
  },
  {
    key: 'status',
    header: 'Status',
    render: (row) => (
      <StatusBadge
        state={row.status === 'available' ? 'success' : row.status === 'empty' ? 'pending' : 'error'}
        label={row.status}
        size="sm"
      />
    ),
  },
];

const MODEL_COLUMNS: Column<ModelCatalogEntry>[] = [
  {
    key: 'experiment',
    header: 'Experiment',
    render: (row) => (
      <div>
        <span className={styles.datasetName}>{row.experiment ?? '(untagged run)'}</span>
        <span className={styles.datasetNote}>{row.runId}</span>
      </div>
    ),
  },
  {
    key: 'serving',
    header: 'Serving',
    render: (row) =>
      row.isServingModel ? (
        <StatusBadge state="success" label="Serving" size="sm" />
      ) : (
        <span className={styles.small}>—</span>
      ),
  },
  {
    key: 'test',
    header: 'Test MAE / RMSE',
    numeric: true,
    render: (row) =>
      row.testMae !== null && row.testRmse !== null
        ? `${row.testMae.toFixed(4)} / ${row.testRmse.toFixed(4)}`
        : '—',
  },
  {
    key: 'naive',
    header: 'Naive persistence MAE / RMSE',
    numeric: true,
    render: (row) =>
      row.naivePersistenceMae !== null && row.naivePersistenceRmse !== null
        ? `${row.naivePersistenceMae.toFixed(4)} / ${row.naivePersistenceRmse.toFixed(4)}`
        : '—',
  },
  {
    key: 'testRange',
    header: 'Test window',
    render: (row) => (row.testDateRange ? `${row.testDateRange[0]} → ${row.testDateRange[1]}` : '—'),
  },
  {
    key: 'artifact',
    header: 'Artifact',
    render: (row) => (
      <StatusBadge
        state={row.artifactStatus === 'available' ? 'success' : 'error'}
        label={row.artifactStatus}
        size="sm"
      />
    ),
  },
];

export function DataModelsPage() {
  const twinQuery = useTwinState();
  const twinState = resolveViewState({
    isLoading: twinQuery.isPending,
    isError: twinQuery.isError,
    error: twinQuery.error,
    data: twinQuery.data,
  });

  const datasetQuery = useDatasetCatalog();
  const datasetViewState = resolveViewState({
    isLoading: datasetQuery.isPending,
    isError: datasetQuery.isError,
    error: datasetQuery.error,
    data: datasetQuery.data,
  });

  const modelQuery = useModelCatalog();
  const modelViewState = resolveViewState({
    isLoading: modelQuery.isPending,
    isError: modelQuery.isError,
    error: modelQuery.error,
    data: modelQuery.data,
  });

  const predictionQuery = useTwinPrediction(AOI_UNIT_ID, 'rainfall');
  const predictionViewState = resolveViewState({
    isLoading: predictionQuery.isPending,
    isError: predictionQuery.isError,
    error: predictionQuery.error,
    data: predictionQuery.data,
  });

  const catalogDatasetsCap = useCapability('catalog.datasets');
  const catalogModelsCap = useCapability('catalog.models');
  const twinPredictionCap = useCapability('twin.prediction');

  const allCapabilities = listCapabilities();

  // Live variable rows from the twin state
  const liveVariables: StateRecord[] = twinQuery.data
    ? Object.values(twinQuery.data.variables)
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

        <Card
          title={catalogDatasetsCap.descriptor.label}
          subtitle="GET /catalog/datasets — discovered live from processed CSVs and their .meta.json sidecars. No field is guessed: absent metadata renders as '—'."
          action={<StatusBadge state={datasetViewState} size="sm" />}
        >
          {datasetViewState === 'loading' && (
            <StateBlock state="loading" title="Loading dataset catalogue…" size="md" />
          )}
          {datasetViewState === 'error' && (
            <StateBlock
              state="error"
              title="Could not load the dataset catalogue"
              error={datasetQuery.error}
              onRetry={() => void datasetQuery.refetch()}
              size="md"
            />
          )}
          {datasetViewState === 'success' && datasetQuery.data && (
            <DataTable<DatasetCatalogEntry>
              columns={DATASET_COLUMNS}
              rows={datasetQuery.data.datasets}
              rowKey={(row) => row.path}
              emptyMessage="No processed datasets discovered."
            />
          )}
        </Card>

        {/* Live variable status from the twin */}
        <Card
          title="Live Variable Status (Digital Twin)"
          subtitle="Real-time from GET /twin/state."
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
              error={twinQuery.error}
              onRetry={() => void twinQuery.refetch()}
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
      </section>

      {/* === SECTION: Model Registry === */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Model Registry</h2>
        <Card
          title={catalogModelsCap.descriptor.label}
          subtitle="GET /catalog/models — discovered live from persisted run directories. 'Serving' is resolved the same way backend/app/rainfall.py resolves it: the latest run actually TAGGED as the designated experiment, never whichever run is newest or scores best."
          action={<StatusBadge state={modelViewState} size="sm" />}
        >
          {modelViewState === 'loading' && (
            <StateBlock state="loading" title="Loading model registry…" size="md" />
          )}
          {modelViewState === 'error' && (
            <StateBlock
              state="error"
              title="Could not load the model registry"
              error={modelQuery.error}
              onRetry={() => void modelQuery.refetch()}
              size="md"
            />
          )}
          {modelViewState === 'success' && modelQuery.data && (
            <>
              <p className={styles.sectionDesc}>
                {modelQuery.data.servingRunId
                  ? `Currently serving run: ${modelQuery.data.servingRunId}`
                  : 'No persisted run currently qualifies as the designated serving model.'}
              </p>
              <DataTable<ModelCatalogEntry>
                columns={MODEL_COLUMNS}
                rows={modelQuery.data.models}
                rowKey={(row) => row.runId}
                emptyMessage="No model artifacts discovered."
              />
            </>
          )}
        </Card>
      </section>

      {/* === SECTION: Digital Twin prediction provenance === */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Digital Twin Prediction Provenance</h2>
        <Card
          title={twinPredictionCap.descriptor.label}
          subtitle="GET /twin/state/{unit_id}/prediction/rainfall — the Twin's real observed rainfall state next to a freshly-computed prediction. Never merged, never persisted."
          action={<StatusBadge state={predictionViewState} size="sm" />}
        >
          {predictionViewState === 'loading' && (
            <StateBlock state="loading" title="Loading prediction provenance…" size="md" />
          )}
          {predictionViewState === 'error' && (
            <StateBlock
              state="error"
              title="Could not load prediction provenance"
              error={predictionQuery.error}
              onRetry={() => void predictionQuery.refetch()}
              size="md"
            />
          )}
          {predictionViewState === 'success' && predictionQuery.data && (
            <div className={styles.provenanceGrid}>
              <div className={styles.provenanceColumn}>
                <h3 className={styles.provenanceHeading}>Observed</h3>
                {predictionQuery.data.observed ? (
                  <dl className={styles.provenanceList}>
                    <div><dt>Status</dt><dd><StatusBadge state={viewStateFromRecordStatus(predictionQuery.data.observed.status as StateStatus)} size="sm" /></dd></div>
                    <div><dt>Value</dt><dd>{predictionQuery.data.observed.value ?? '—'} {predictionQuery.data.observed.unitOfMeasure ?? ''}</dd></div>
                    <div><dt>Timestamp</dt><dd>{predictionQuery.data.observed.timestamp ?? '—'}</dd></div>
                    <div><dt>Source</dt><dd className={styles.small}>{predictionQuery.data.observed.source ?? '—'}</dd></div>
                  </dl>
                ) : (
                  <p className={styles.small}>No observed record for this variable.</p>
                )}
              </div>
              <div className={styles.provenanceColumn}>
                <h3 className={styles.provenanceHeading}>Predicted</h3>
                <dl className={styles.provenanceList}>
                  <div><dt>Value</dt><dd>{predictionQuery.data.predicted.value} {predictionQuery.data.predicted.unitOfMeasure}</dd></div>
                  <div><dt>Target date</dt><dd>{predictionQuery.data.predicted.timestamp}</dd></div>
                  <div><dt>Is real-time</dt><dd><StatusBadge state={predictionQuery.data.predicted.isRealTime ? 'success' : 'unavailable'} label={String(predictionQuery.data.predicted.isRealTime)} size="sm" /></dd></div>
                  <div><dt>Model</dt><dd className="mono">{predictionQuery.data.predicted.modelExperiment}</dd></div>
                  <div><dt>Run id</dt><dd className="mono">{predictionQuery.data.predicted.modelRunId}</dd></div>
                  <div><dt>Source observation period</dt><dd>{predictionQuery.data.predicted.sourceObservationPeriod[0]} → {predictionQuery.data.predicted.sourceObservationPeriod[1]}</dd></div>
                </dl>
              </div>
            </div>
          )}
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
