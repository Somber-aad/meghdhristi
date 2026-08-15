import type { ViewState } from '@/lib/viewState';
import { VIEW_STATE_LABEL } from '@/lib/viewState';
import styles from './StatusBadge.module.css';

interface StatusBadgeProps {
  state: ViewState;
  /** Overrides the default label for the state. */
  label?: string;
  size?: 'sm' | 'md';
}

/**
 * The single visual vocabulary for state across the whole application.
 * Colour + dot + text, so state is never conveyed by colour alone.
 */
export function StatusBadge({ state, label, size = 'md' }: StatusBadgeProps) {
  return (
    <span className={`${styles.badge} ${styles[state]} ${styles[size]}`}>
      <span className={styles.dot} aria-hidden="true" />
      {label ?? VIEW_STATE_LABEL[state]}
    </span>
  );
}
