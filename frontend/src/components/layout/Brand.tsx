import styles from './Brand.module.css';

/** Wordmark + scope line. The scope line matters: this twin is Mumbai-only. */
export function Brand() {
  return (
    <div className={styles.brand}>
      <div className={styles.mark} aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
          {/* Cloud over a rain band — the rainfall -> flood pathway. */}
          <path
            d="M7.5 14.5a3.5 3.5 0 0 1 .43-6.97 5 5 0 0 1 9.32 1.2A3.15 3.15 0 0 1 16.8 14.5H7.5Z"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
          <path
            d="M8.5 17.5v2M12 17.5v3M15.5 17.5v2"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        </svg>
      </div>
      <div className={styles.text}>
        <span className={styles.name}>MeghDrishti</span>
        <span className={styles.scope}>Greater Mumbai</span>
      </div>
    </div>
  );
}
