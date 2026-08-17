/**
 * Rainfall page.
 *
 * Combines the Digital Twin's latest-observed rainfall status with the
 * real backend/app/rainfall.py routes: observed time series, the current
 * T+1 prediction, held-out metrics, and feature importance for the
 * persisted Experiment 6 model. Nothing here fabricates a chart or a
 * number — every StateBlock still fires honestly on loading/error.
 */

import { useTwinState, selectVariable } from '@/hooks/useTwinState';
import { useCapability } from '@/hooks/useCapability';
import {
  useFeatureImportance,
  useRainfallMetrics,
  useRainfallPrediction,
  useTimeseries,
} from '@/hooks/useRainfall';
import { resolveViewState, viewStateFromRecordStatus } from '@/lib/viewState';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { MetricCard } from '@/components/ui/MetricCard';
import { StateBlock } from '@/components/ui/StateBlock';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { DataTable, type Column } from '@/components/ui/DataTable';
import { TimeSeriesChart, type ChartSeries } from '@/components/charts/TimeSeriesChart';
import { formatDate, formatValue } from '@/lib/format';
import styles from './RainfallPage.module.css';

export function RainfallPage() {
  const query = useTwinState();
  const twinState = resolveViewState({
    isLoading: query.isPending,
    isError: query.isError,
    error: query.error,
    data: query.data,
  });

  const rainfallRecord = selectVariable(query.data, 'rainfall');
  const rainfallState = rainfallRecord
    ? viewStateFromRecordStatus(rainfallRecord.status)
    : twinState === 'loading'
      ? 'loading'
      : twinState === 'error'
        ? 'error'
        : 'unavailable';

  const tsCap = useCapability('timeseries.observed');
  const predCap = useCapability('rainfall.prediction');
  const metricsCap = useCapability('rainfall.modelMetrics');
  const importanceCap = useCapability('rainfall.featureImportance');

  const timeseriesQuery = useTimeseries('rainfall');
  const predictionQuery = useRainfallPrediction();
  const metricsQuery = useRainfallMetrics();
  const importanceQuery = useFeatureImportance('gain');

  const chartSeries: ChartSeries[] = timeseriesQuery.data
    ? [
        {
          id: 'rainfall-observed',
          name: 'Observed rainfall',
          kind: 'observed',
          points: timeseriesQuery.data.observations.map((o) => ({ date: o.date, value: o.value })),
        },
        ...(predictionQuery.data
          ? [
              {
                id: 'rainfall-predicted',
                name: 'T+1 prediction',
                kind: 'predicted' as const,
                points: [{ date: predictionQuery.data.forecastDate, value: predictionQuery.data.predictionMm }],
              },
            ]
          : []),
      ]
    : [];

  const importanceRows = importanceQuery.data
    ? [
        ...Object.entries(importanceQuery.data.stage1Occurrence ?? {}).map(([feature, importance]) => ({
          stage: 'Stage 1 (occurrence)',
          feature,
          importance,
        })),
        ...Object.entries(importanceQuery.data.stage2Amount ?? {}).map(([feature, importance]) => ({
          stage: 'Stage 2 (amount)',
          feature,
          importance,
        })),
      ].sort((a, b) => b.importance - a.importance)
    : [];

  const IMPORTANCE_COLUMNS: Column<(typeof importanceRows)[number]>[] = [
    { key: 'stage', header: 'Stage', render: (row) => row.stage },
    { key: 'feature', header: 'Feature', render: (row) => <span className="mono">{row.feature}</span> },
    {
      key: 'importance',
      header: 'Importance (gain)',
      numeric: true,
      render: (row) => formatValue(row.importance, { decimals: 2 }),
    },
  ];

  return (
    <div className={styles.page}>
      <PageHeader
        title="Rainfall"
        description={
          <>
            Observed and predicted rainfall for the Greater Mumbai AOI. Historical climate data covers{' '}
            <strong>2023-01-01 → 2024-12-31</strong> (731 daily records). The T+1 prediction below is served from a
            historical dataset ending 2024-12-31 — <strong>not a real-time forecast</strong>.
          </>
        }
        actions={
          predictionQuery.data && (
            <StatusBadge state="success" label={`Prediction: ${predictionQuery.data.forecastDate}`} />
          )
        }
      />

      {/* Latest observed value from the Digital Twin state */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Latest Observation</h2>
        <div className={styles.metricRow}>
          <MetricCard
            label="Rainfall"
            state={rainfallState}
            value={rainfallRecord?.value}
            unit={rainfallRecord?.unitOfMeasure}
            caption={
              rainfallRecord?.timestamp
                ? `Observation date: ${formatDate(rainfallRecord.timestamp)}`
                : null
            }
            reason={rainfallRecord?.source ?? undefined}
            error={twinState === 'error' ? query.error : undefined}
            onRetry={twinState === 'error' ? () => void query.refetch() : undefined}
          />

          <Card title="Data Coverage" className={styles.coverageCard}>
            <dl className={styles.coverageList}>
              <div className={styles.coverageRow}>
                <dt>Dataset period</dt>
                <dd>2023-01-01 → 2024-12-31</dd>
              </div>
              <div className={styles.coverageRow}>
                <dt>Daily rows</dt>
                <dd className="tabular">731</dd>
              </div>
              <div className={styles.coverageRow}>
                <dt>Missing calendar dates</dt>
                <dd className="tabular">0</dd>
              </div>
              <div className={styles.coverageRow}>
                <dt>Feature matrix rows</dt>
                <dd className="tabular">723</dd>
              </div>
              <div className={styles.coverageRow}>
                <dt>Feature matrix columns</dt>
                <dd className="tabular">23 features + target</dd>
              </div>
              <div className={styles.coverageRow}>
                <dt>Target variable</dt>
                <dd className="mono">target_rainfall_t1</dd>
              </div>
              <div className={styles.coverageRow}>
                <dt>Leakage test</dt>
                <dd>Passed</dd>
              </div>
            </dl>
          </Card>
        </div>
      </section>

      {/* Observed time series */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Observed Time Series</h2>
        <Card
          title={tsCap.descriptor.label}
          action={<StatusBadge state={timeseriesQuery.isPending ? 'loading' : timeseriesQuery.isError ? 'error' : 'success'} size="sm" />}
        >
          {timeseriesQuery.isPending && (
            <StateBlock state="loading" title="Loading observed rainfall history…" size="lg" />
          )}
          {timeseriesQuery.isError && (
            <StateBlock
              state="error"
              title="Could not load observed rainfall history"
              error={timeseriesQuery.error}
              onRetry={() => void timeseriesQuery.refetch()}
              size="lg"
            />
          )}
          {timeseriesQuery.data && (
            <TimeSeriesChart series={chartSeries} yTitle="Rainfall (mm)" height={320} />
          )}
        </Card>
      </section>

      {/* Rainfall prediction */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Rainfall Prediction</h2>
        <div className={styles.twoCol}>
          <Card
            title={predCap.descriptor.label}
            action={<StatusBadge state={predictionQuery.isPending ? 'loading' : predictionQuery.isError ? 'error' : 'success'} size="sm" />}
          >
            {predictionQuery.isPending && (
              <StateBlock state="loading" title="Computing current T+1 prediction…" size="lg" />
            )}
            {predictionQuery.isError && (
              <StateBlock
                state="error"
                title="Could not load the prediction"
                error={predictionQuery.error}
                onRetry={() => void predictionQuery.refetch()}
                size="lg"
              />
            )}
            {predictionQuery.data && (
              <div>
                <p className="tabular" style={{ fontSize: 'var(--text-2xl)', fontWeight: 700, margin: '0 0 var(--space-3)' }}>
                  {formatValue(predictionQuery.data.predictionMm)} mm
                </p>
                <dl className={styles.coverageList}>
                  <div className={styles.coverageRow}>
                    <dt>Forecast date (T+1)</dt>
                    <dd>{predictionQuery.data.forecastDate}</dd>
                  </div>
                  <div className={styles.coverageRow}>
                    <dt>Last observed date</dt>
                    <dd>{predictionQuery.data.lastObservedDate ?? '—'}</dd>
                  </div>
                  <div className={styles.coverageRow}>
                    <dt>Real-time?</dt>
                    <dd>No — historical dataset extrapolation</dd>
                  </div>
                  <div className={styles.coverageRow}>
                    <dt>Model</dt>
                    <dd className="mono">{predictionQuery.data.modelExperiment}</dd>
                  </div>
                  <div className={styles.coverageRow}>
                    <dt>Run ID</dt>
                    <dd className="mono">{predictionQuery.data.modelRunId}</dd>
                  </div>
                  {predictionQuery.data.wetProbability !== null && (
                    <div className={styles.coverageRow}>
                      <dt>Wet-day probability</dt>
                      <dd className="tabular">{formatValue(predictionQuery.data.wetProbability, { decimals: 3 })}</dd>
                    </div>
                  )}
                </dl>
              </div>
            )}
          </Card>

          <div className={styles.metricsCol}>
            <Card
              title={metricsCap.descriptor.label}
              action={<StatusBadge state={metricsQuery.isPending ? 'loading' : metricsQuery.isError ? 'error' : 'success'} size="sm" />}
            >
              {metricsQuery.isPending && <StateBlock state="loading" title="Loading model metrics…" size="md" />}
              {metricsQuery.isError && (
                <StateBlock
                  state="error"
                  title="Could not load model metrics"
                  error={metricsQuery.error}
                  onRetry={() => void metricsQuery.refetch()}
                  size="md"
                />
              )}
              {metricsQuery.data && (
                <div>
                  <dl className={styles.coverageList}>
                    <div className={styles.coverageRow}>
                      <dt>MAE (test)</dt>
                      <dd className="tabular">{formatValue(metricsQuery.data.primary.testMetrics.mae)} mm</dd>
                    </div>
                    <div className={styles.coverageRow}>
                      <dt>RMSE (test)</dt>
                      <dd className="tabular">{formatValue(metricsQuery.data.primary.testMetrics.rmse)} mm</dd>
                    </div>
                    <div className={styles.coverageRow}>
                      <dt>Test rows</dt>
                      <dd className="tabular">{metricsQuery.data.primary.testMetrics.n}</dd>
                    </div>
                    {metricsQuery.data.compareTo && (
                      <>
                        <div className={styles.coverageRow}>
                          <dt>{metricsQuery.data.compareTo.experiment} MAE</dt>
                          <dd className="tabular">{formatValue(metricsQuery.data.compareTo.testMetrics.mae)} mm</dd>
                        </div>
                        <div className={styles.coverageRow}>
                          <dt>{metricsQuery.data.compareTo.experiment} RMSE</dt>
                          <dd className="tabular">{formatValue(metricsQuery.data.compareTo.testMetrics.rmse)} mm</dd>
                        </div>
                      </>
                    )}
                  </dl>
                  <p className={styles.sectionDesc}>{metricsQuery.data.note}</p>
                </div>
              )}
            </Card>

            <Card
              title={importanceCap.descriptor.label}
              action={<StatusBadge state={importanceQuery.isPending ? 'loading' : importanceQuery.isError ? 'error' : 'success'} size="sm" />}
            >
              {importanceQuery.isPending && <StateBlock state="loading" title="Loading feature importance…" size="md" />}
              {importanceQuery.isError && (
                <StateBlock
                  state="error"
                  title="Could not load feature importance"
                  error={importanceQuery.error}
                  onRetry={() => void importanceQuery.refetch()}
                  size="md"
                />
              )}
              {importanceQuery.data && (
                <DataTable columns={IMPORTANCE_COLUMNS} rows={importanceRows} rowKey={(row) => `${row.stage}-${row.feature}`} />
              )}
            </Card>
          </div>
        </div>
      </section>
    </div>
  );
}
