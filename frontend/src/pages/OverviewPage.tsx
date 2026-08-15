/**
 * Overview page — the MVP surface of the MeghDrishti dashboard.
 *
 * Shows the real Digital Twin state:
 *   - Study area map (AOI geometry from the API)
 *   - Per-variable status grid (real status/value from state records)
 *   - Spatial unit metadata
 *
 * Nothing here is fabricated. If a variable is pending or unavailable,
 * that fact is shown honestly using MetricCard + StateBlock semantics.
 */

import { useTwinState, selectVariable } from '@/hooks/useTwinState';
import { resolveViewState, viewStateFromRecordStatus } from '@/lib/viewState';
import { PageHeader } from '@/components/ui/PageHeader';
import { MetricCard } from '@/components/ui/MetricCard';
import { Card } from '@/components/ui/Card';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { StateBlock } from '@/components/ui/StateBlock';
import { TwinMap } from '@/components/map/TwinMap';
import { formatValue, formatUnit, formatDate, humanizeVariable } from '@/lib/format';

import styles from './OverviewPage.module.css';

/** Fixed display order for the variable grid. */
const VARIABLE_ORDER = [
  'rainfall',
  'temperature',
  'humidity',
  'soil_moisture',
  'elevation_dem',
  'population',
  'flood_events_extent',
] as const;

export function OverviewPage() {
  const query = useTwinState();
  const viewState = resolveViewState({
    isLoading: query.isPending,
    isError: query.isError,
    error: query.error,
    data: query.data,
  });

  const twin = query.data;
  const unit = twin?.spatialUnit;

  return (
    <div className={styles.page}>
      <PageHeader
        title="Overview"
        description="Real-time Digital Twin state for the Greater Mumbai study area."
        actions={
          viewState !== 'loading' && (
            <StatusBadge
              state={viewState}
              label={
                viewState === 'success'
                  ? 'Twin state loaded'
                  : viewState === 'error'
                    ? 'Connection error'
                    : 'Unavailable'
              }
            />
          )
        }
        meta={
          unit && (
            <dl className={styles.unitMeta}>
              <div className={styles.metaItem}>
                <dt>Study area</dt>
                <dd>Greater Mumbai AOI</dd>
              </div>
              <div className={styles.metaItem}>
                <dt>Unit ID</dt>
                <dd className="mono">{unit.unitId}</dd>
              </div>
              {unit.areaKm2 !== null && (
                <div className={styles.metaItem}>
                  <dt>Area</dt>
                  <dd>
                    {formatValue(unit.areaKm2, { decimals: 0 })} km²
                  </dd>
                </div>
              )}
              <div className={styles.metaItem}>
                <dt>CRS</dt>
                <dd className="mono">{unit.crs}</dd>
              </div>
            </dl>
          )
        }
      />

      {/* Two-column layout: map left, variables right */}
      <div className={styles.body}>
        <Card title="Study Area" flush className={styles.mapCard}>
          <TwinMap height="420px" />
        </Card>

        <section className={styles.variablesSection} aria-label="Variable status">
          <h2 className={styles.sectionTitle}>Variable Status</h2>
          <p className={styles.sectionDesc}>
            Latest state record per approved variable. Status reflects the Digital
            Twin engine — not a computed or estimated value.
          </p>

          {viewState === 'loading' && (
            <StateBlock state="loading" title="Loading variables…" size="md" />
          )}
          {viewState === 'error' && (
            <StateBlock
              state="error"
              title="Could not load variable status"
              error={query.error}
              onRetry={() => void query.refetch()}
              size="md"
            />
          )}
          {viewState === 'success' && twin && (
            <div className={styles.variableGrid}>
              {VARIABLE_ORDER.map((variable) => {
                const record = selectVariable(twin, variable);
                const cardState = record
                  ? viewStateFromRecordStatus(record.status)
                  : 'unavailable';
                return (
                  <MetricCard
                    key={variable}
                    label={humanizeVariable(variable)}
                    state={cardState}
                    value={record?.value}
                    unit={record?.unitOfMeasure}
                    caption={
                      record?.timestamp ? `As of ${formatDate(record.timestamp)}` : null
                    }
                    reason={
                      record?.source ??
                      (record === undefined
                        ? 'Variable not present in the Digital Twin state response.'
                        : null)
                    }
                    decimals={variable === 'population' ? 0 : undefined}
                  />
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Dataset coverage summary */}
      {viewState === 'success' && twin && (
        <Card title="Digital Twin State Summary" className={styles.summaryCard}>
          <div className={styles.summaryGrid}>
            <SummaryItem
              label="Variables in response"
              value={String(Object.keys(twin.variables).length)}
            />
            <SummaryItem
              label="Available"
              value={String(
                Object.values(twin.variables).filter((v) => v.status === 'available').length,
              )}
              accent="available"
            />
            <SummaryItem
              label="Pending"
              value={String(
                Object.values(twin.variables).filter((v) => v.status === 'pending').length,
              )}
              accent="pending"
            />
            <SummaryItem
              label="Unavailable"
              value={String(
                Object.values(twin.variables).filter((v) => v.status === 'unavailable').length,
              )}
              accent="unavailable"
            />
          </div>

          {/* Full variable table */}
          <div className={styles.variableTable}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">Variable</th>
                  <th scope="col">Type</th>
                  <th scope="col">Status</th>
                  <th scope="col" className={styles.numericCol}>Value</th>
                  <th scope="col">Unit</th>
                  <th scope="col">Source / Dataset</th>
                </tr>
              </thead>
              <tbody>
                {Object.values(twin.variables).map((record) => (
                  <tr key={record.id}>
                    <td className="mono">{record.variable}</td>
                    <td>{record.stateType}</td>
                    <td>
                      <StatusBadge
                        state={viewStateFromRecordStatus(record.status)}
                        size="sm"
                      />
                    </td>
                    <td className={`${styles.numericCol} tabular`}>
                      {record.value !== null
                        ? `${formatValue(record.value)} ${formatUnit(record.unitOfMeasure ?? '')}`
                        : '—'}
                    </td>
                    <td>{record.unitOfMeasure ?? '—'}</td>
                    <td className={styles.sourceCell}>
                      {record.dataset ?? record.source ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

function SummaryItem({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: 'available' | 'pending' | 'unavailable';
}) {
  return (
    <div className={styles.summaryItem}>
      <span
        className={[styles.summaryValue, accent ? styles[`accent_${accent}`] : '']
          .filter(Boolean)
          .join(' ')}
      >
        {value}
      </span>
      <span className={styles.summaryLabel}>{label}</span>
    </div>
  );
}
