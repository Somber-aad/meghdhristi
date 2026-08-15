/**
 * Flood Risk page.
 *
 * HONEST STATE: All flood risk capabilities are `not-implemented`.
 *
 * Flood risk is NOT derivable from a rainfall observation in the browser — it
 * requires a full hazard modelling pipeline (Phase 6-7) with elevation data,
 * drainage modelling and population exposure, none of which exist yet.
 *
 * This page surfaces the real capability status and the blocking reasons.
 * The Digital Twin variable status for `flood_events_extent` is shown as live
 * context — it is still `pending` because source coverage is unconfirmed.
 */

import { useTwinState, selectVariable } from '@/hooks/useTwinState';
import { useCapability } from '@/hooks/useCapability';
import { resolveViewState, viewStateFromRecordStatus } from '@/lib/viewState';
import { PageHeader } from '@/components/ui/PageHeader';
import { Card } from '@/components/ui/Card';
import { MetricCard } from '@/components/ui/MetricCard';
import { StateBlock } from '@/components/ui/StateBlock';
import { StatusBadge } from '@/components/ui/StatusBadge';
import styles from './FloodRiskPage.module.css';

export function FloodRiskPage() {
  const query = useTwinState();
  const twinState = resolveViewState({
    isLoading: query.isPending,
    isError: query.isError,
    error: query.error,
    data: query.data,
  });

  const floodExtentRecord = selectVariable(query.data, 'flood_events_extent');
  const floodExtentState = floodExtentRecord
    ? viewStateFromRecordStatus(floodExtentRecord.status)
    : twinState === 'loading'
      ? 'loading'
      : twinState === 'error'
        ? 'error'
        : 'unavailable';

  const riskCap = useCapability('flood.risk');
  const eventsCap = useCapability('flood.events');

  return (
    <div className={styles.page}>
      <PageHeader
        title="Flood Risk"
        description="Flood hazard assessment and historical flood event catalogue for Greater Mumbai."
        actions={
          <StatusBadge state="unavailable" label="Not yet implemented" />
        }
      />

      {/* Important notice — not a placeholder, a real statement of status */}
      <div className={styles.notice} role="note">
        <svg
          className={styles.noticeIcon}
          viewBox="0 0 20 20"
          fill="currentColor"
          aria-hidden="true"
          width="16"
          height="16"
        >
          <path
            fillRule="evenodd"
            d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a.75.75 0 000 1.5h.253a.25.25 0 01.244.304l-.459 2.066A1.75 1.75 0 0010.747 15H11a.75.75 0 000-1.5h-.253a.25.25 0 01-.244-.304l.459-2.066A1.75 1.75 0 009.253 9H9z"
            clipRule="evenodd"
          />
        </svg>
        <p>
          <strong>Flood risk is not derivable from rainfall alone.</strong> It requires
          hazard modelling against elevation and drainage geometry, plus population
          exposure analysis — none of which have been built yet (Phases 6–7).
          This page will be updated when the hazard engine ships.
        </p>
      </div>

      {/* Flood Events Extent — live variable status from the twin */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Flood Events Extent Variable</h2>
        <div className={styles.metricRow}>
          <MetricCard
            label="Flood Events Extent"
            state={floodExtentState}
            value={floodExtentRecord?.value}
            unit={floodExtentRecord?.unitOfMeasure}
            reason={floodExtentRecord?.source ?? undefined}
            error={twinState === 'error' ? query.error : undefined}
            onRetry={twinState === 'error' ? () => void query.refetch() : undefined}
          />
          <Card title="Why is this pending?">
            <p className={styles.explainer}>
              The <code>flood_events_extent</code> variable is registered in the Digital
              Twin but its status is <em>pending</em>. The candidate source is the{' '}
              <strong>Global Flood Database via Google Earth Engine</strong>, but coverage
              for the Mumbai area has not yet been confirmed. Until a verified acquisition
              runs and the variable is promoted to <em>available</em>, no historical flood
              footprint data exists in the system.
            </p>
          </Card>
        </div>
      </section>

      {/* Flood risk assessment capability */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Flood Risk Assessment</h2>
        <Card
          title={riskCap.descriptor.label}
          action={<StatusBadge state={riskCap.state} size="sm" />}
        >
          <StateBlock
            state="unavailable"
            title="Flood hazard engine not built"
            message={
              <>
                <p>
                  Flood risk requires a complete hazard modelling pipeline:
                </p>
                <ul className={styles.blockerList}>
                  <li>
                    <strong>Phase 6 — Flood hazard engine:</strong> Inundation modelling
                    against elevation (DEM) and drainage capacity. Not started.
                  </li>
                  <li>
                    <strong>Phase 7 — Risk &amp; exposure model:</strong> Population-weighted
                    exposure analysis over the hazard footprint. Not started.
                  </li>
                </ul>
                <p>
                  It is technically and scientifically incorrect to derive a flood risk
                  figure from a rainfall value alone in the browser.
                </p>
              </>
            }
            capability={riskCap.descriptor}
            size="lg"
          />
        </Card>
      </section>

      {/* Historical flood events */}
      <section className={styles.section}>
        <h2 className={styles.sectionTitle}>Historical Flood Events</h2>
        <Card
          title={eventsCap.descriptor.label}
          action={<StatusBadge state={eventsCap.state} size="sm" />}
        >
          <StateBlock
            state="unavailable"
            title="Historical flood event catalogue not available"
            message={
              <>
                <p>
                  This catalogue would list recorded flood events for Greater Mumbai with
                  spatial extent, severity, and source attribution. It depends on the{' '}
                  <code>flood_events_extent</code> variable reaching{' '}
                  <em>available</em> status, which requires confirmed Global Flood
                  Database coverage for Mumbai.
                </p>
              </>
            }
            capability={eventsCap.descriptor}
            size="lg"
          />
        </Card>
      </section>
    </div>
  );
}
