import { Card } from './Card';
import { StatusBadge } from './StatusBadge';
import { StateBlock } from './StateBlock';
import { formatUnit, formatValue } from '@/lib/format';
import type { ViewState } from '@/lib/viewState';
import type { ApiError } from '@/api/errors';
import type { CapabilityDescriptor } from '@/api/capabilities';
import styles from './MetricCard.module.css';

interface MetricCardProps {
  label: string;
  state: ViewState;
  /** Only ever rendered when `state === 'success'`. */
  value?: number | null;
  unit?: string | null;
  /** Timestamp / provenance line shown beneath the value. */
  caption?: string | null;
  /** Explanation shown for pending/unavailable — typically the backend's own
   *  `source` string, which carries the reason it is pending. */
  reason?: string | null;
  capability?: CapabilityDescriptor;
  error?: ApiError | null;
  onRetry?: () => void;
  decimals?: number;
}

/**
 * A single headline measurement.
 *
 * The value slot renders a number ONLY in the success state. Every other state
 * shows why there is no number — it never falls back to a zero, a dash styled
 * as a reading, or a sample figure.
 */
export function MetricCard({
  label,
  state,
  value,
  unit,
  caption,
  reason,
  capability,
  error,
  onRetry,
  decimals,
}: MetricCardProps) {
  return (
    <Card
      title={label}
      action={<StatusBadge state={state} size="sm" />}
      className={styles.card}
    >
      {state === 'success' ? (
        <div>
          <p className={`${styles.value} tabular`}>
            {formatValue(value, decimals !== undefined ? { decimals } : {})}
            {unit && <span className={styles.unit}>{formatUnit(unit)}</span>}
          </p>
          {caption && <p className={styles.caption}>{caption}</p>}
        </div>
      ) : (
        <StateBlock
          state={state}
          size="sm"
          title={stateTitle(state, label)}
          message={reason ?? undefined}
          capability={capability}
          error={error}
          onRetry={onRetry}
        />
      )}
    </Card>
  );
}

function stateTitle(state: ViewState, label: string): string {
  switch (state) {
    case 'loading':
      return 'Loading…';
    case 'error':
      return 'Could not load';
    case 'pending':
      return `${label} not yet supplied`;
    case 'unavailable':
      return `${label} not available`;
    default:
      return label;
  }
}
