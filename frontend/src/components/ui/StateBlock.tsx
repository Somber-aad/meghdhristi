import type { ReactNode } from 'react';
import type { ApiError } from '@/api/errors';
import type { CapabilityDescriptor } from '@/api/capabilities';
import type { ViewState } from '@/lib/viewState';
import { Button } from './Button';
import { StatusBadge } from './StatusBadge';
import styles from './StateBlock.module.css';

interface StateBlockProps {
  state: Exclude<ViewState, 'success'>;
  title?: string;
  message?: ReactNode;
  error?: ApiError | null;
  /** Shown for `unavailable` capabilities: the missing contract, verbatim. */
  capability?: CapabilityDescriptor;
  onRetry?: () => void;
  /** Vertical breathing room; `lg` suits a whole-panel placeholder. */
  size?: 'sm' | 'md' | 'lg';
}

const DEFAULT_TITLE: Record<Exclude<ViewState, 'success'>, string> = {
  loading: 'Loading',
  error: 'Request failed',
  pending: 'Not yet supplied',
  unavailable: 'Not yet available',
};

/**
 * Renders loading / error / pending / unavailable uniformly.
 *
 * Deliberately never renders a plausible-looking number. When a capability
 * descriptor is supplied, the missing endpoint contract and the real blocking
 * reason are shown instead — that is genuinely useful information, unlike a
 * placeholder value.
 */
export function StateBlock({
  state,
  title,
  message,
  error,
  capability,
  onRetry,
  size = 'md',
}: StateBlockProps) {
  const heading = title ?? DEFAULT_TITLE[state];
  const showRetry = onRetry && (state === 'error' ? (error?.isRetryable ?? true) : false);

  return (
    <div
      className={`${styles.block} ${styles[size]}`}
      role={state === 'error' ? 'alert' : 'status'}
      aria-live={state === 'loading' ? 'polite' : 'off'}
    >
      {state === 'loading' ? (
        <div className={styles.spinner} aria-hidden="true" />
      ) : (
        <StatusBadge state={state} />
      )}

      <p className={styles.heading}>{heading}</p>

      {message && <div className={styles.message}>{message}</div>}

      {state === 'error' && error && (
        <p className={styles.errorDetail}>{error.detail ?? error.message}</p>
      )}

      {capability && (
        <dl className={styles.contract}>
          <div className={styles.contractRow}>
            <dt>Expected endpoint</dt>
            <dd className="mono">{capability.endpoint}</dd>
          </div>
          <div className={styles.contractRow}>
            <dt>Expected payload</dt>
            <dd>{capability.expects}</dd>
          </div>
          {capability.blockedBy && (
            <div className={styles.contractRow}>
              <dt>Blocked by</dt>
              <dd>{capability.blockedBy}</dd>
            </div>
          )}
          {capability.phase && (
            <div className={styles.contractRow}>
              <dt>Roadmap</dt>
              <dd>{capability.phase}</dd>
            </div>
          )}
        </dl>
      )}

      {showRetry && (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          Retry
        </Button>
      )}
    </div>
  );
}
