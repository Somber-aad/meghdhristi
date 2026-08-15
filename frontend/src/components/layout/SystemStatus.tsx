import { useTwinState } from '@/hooks/useTwinState';
import { resolveViewState } from '@/lib/viewState';
import { formatRelative } from '@/lib/format';
import { POLLING_ENABLED, POLL_INTERVAL_MS } from '@/config/env';
import { StatusBadge } from '@/components/ui/StatusBadge';
import { Button } from '@/components/ui/Button';
import styles from './SystemStatus.module.css';

/**
 * Persistent backend connectivity indicator.
 *
 * Reports the real state of the one integrated endpoint. It never claims
 * "live" — polling is off unless explicitly configured, and the label says so.
 */
export function SystemStatus() {
  const query = useTwinState();
  const state = resolveViewState({
    isLoading: query.isPending,
    isError: query.isError,
    error: query.error,
    data: query.data,
  });

  const label =
    state === 'success'
      ? 'Backend connected'
      : state === 'loading'
        ? 'Connecting…'
        : state === 'error'
          ? 'Backend unreachable'
          : 'No data';

  return (
    <div className={styles.container}>
      <div className={styles.headingRow}>
        <span className={styles.heading}>System</span>
        <StatusBadge state={state} size="sm" label={undefined} />
      </div>

      <p className={styles.label}>{label}</p>

      <dl className={styles.meta}>
        <div className={styles.metaRow}>
          <dt>Endpoint</dt>
          <dd className="mono">/twin/state</dd>
        </div>
        <div className={styles.metaRow}>
          <dt>Updated</dt>
          <dd>{query.data ? formatRelative(query.data.retrievedAt) : '—'}</dd>
        </div>
        <div className={styles.metaRow}>
          <dt>Refresh</dt>
          <dd>
            {POLLING_ENABLED ? `every ${Math.round(POLL_INTERVAL_MS / 1000)}s` : 'manual'}
          </dd>
        </div>
      </dl>

      <Button
        variant="secondary"
        size="sm"
        onClick={() => void query.refetch()}
        disabled={query.isFetching}
        className={styles.refresh}
      >
        {query.isFetching ? 'Refreshing…' : 'Refresh'}
      </Button>
    </div>
  );
}
