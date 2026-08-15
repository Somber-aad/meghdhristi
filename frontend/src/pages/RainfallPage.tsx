/**
 * Rainfall page.
 *
 * HONEST STATE: Three separate capabilities feed this page; all three are
 * `not-implemented`. The page surfaces the real reason each is missing using
 * the capability registry + StateBlock, rather than fabricating a chart.
 *
 * What IS available (from twin.state):
 *   - rainfall variable latest status/value (observed latest from Digital Twin)
 *
 * What is NOT available yet:
 *   - timeseries.observed  — data exists on disk but no HTTP route serves it
 *   - rainfall.prediction  — XGBoost model has not been trained
 *   - rainfall.modelMetrics / featureImportance — no model = no metrics
 */

import { useTwinState, selectVariable } from '@/hooks/useTwinState';
import { useCapability } from '@/hooks/useCapability';
import { resolveViewState, viewStateFromRecordStatus } from '@/lib/viewState';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { MetricCard } from '@/components/ui/MetricCard';
import { StateBlock } from '@/components/ui/StateBlock';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { formatDate } from '@/lib/format';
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

  // Capability descriptors for not-yet-implemented features.
  const tsCap = useCapability('timeseries.observed');
  const predCap = useCapability('rainfall.prediction');
  const metricsCap = useCapability('rainfall.modelMetrics');
  const importanceCap = useCapability('rainfall.featureImportance');

  return (
    <div className={styles.page}>
      <PageHeader
        title="Rainfall"
        description={
          <>
            Observed and predicted rainfall for the Greater Mumbai AOI.
            Historical climate data covers{' '}
            <strong>2023-01-01 → 2024-12-31</strong> (731 daily records).
          </>
        }
        actions={
          <StatusBadge
            state="unavailable"
            label="Prediction unavailable"
          />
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

      {/* Observed time series — not yet served over HTTP */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Observed Time Series</h2>
        <Card
          title={tsCap.descriptor.label}
          action={<StatusBadge state={tsCap.state} size="sm" />}
        >
          <StateBlock
            state="unavailable"
            title="Historical time series not yet served"
            message={
              <>
                <p>
                  The unified Greater Mumbai daily dataset (731 rows, 2023-01-01 to
                  2024-12-31) exists on disk and has no missing calendar dates.
                  However, no HTTP endpoint currently serves the per-day history.
                </p>
                <p>
                  The Digital Twin state engine stores only the <em>latest</em> record
                  per variable, not history. A dedicated{' '}
                  <code>/timeseries/&#123;variable&#125;</code> route is required.
                </p>
              </>
            }
            capability={tsCap.descriptor}
            size="lg"
          />
        </Card>
      </section>

      {/* Rainfall prediction — model not trained */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Rainfall Prediction</h2>
        <div className={styles.twoCol}>
          <Card
            title={predCap.descriptor.label}
            action={<StatusBadge state={predCap.state} size="sm" />}
          >
            <StateBlock
              state="unavailable"
              title="No trained model"
              message={
                <>
                  <p>
                    The supervised feature matrix is complete and leakage-tested
                    (723 rows, 2023-01-08 to 2024-12-30, 23 features,{' '}
                    <code>target_rainfall_t1</code>). However, XGBoost training has not
                    been run and no model artifact exists.
                  </p>
                  <p>
                    No prediction can be served because none has been produced. Once
                    training runs and <code>ml/pipeline.py</code> writes a booster
                    artifact, a serving endpoint can be built.
                  </p>
                </>
              }
              capability={predCap.descriptor}
              size="lg"
            />
          </Card>

          <div className={styles.metricsCol}>
            <Card
              title={metricsCap.descriptor.label}
              action={<StatusBadge state={metricsCap.state} size="sm" />}
            >
              <StateBlock
                state="unavailable"
                title="No model metrics"
                message="ml/evaluate.py implements MAE/RMSE against a persistence baseline but has never been run on real data. No model has been trained."
                capability={metricsCap.descriptor}
                size="md"
              />
            </Card>

            <Card
              title={importanceCap.descriptor.label}
              action={<StatusBadge state={importanceCap.state} size="sm" />}
            >
              <StateBlock
                state="unavailable"
                title="No feature importance"
                message="Feature importance is a property of a fitted XGBoost booster. No booster has been fitted yet."
                capability={importanceCap.descriptor}
                size="md"
              />
            </Card>
          </div>
        </div>
      </section>
    </div>
  );
}
