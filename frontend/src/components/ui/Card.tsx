import type { ReactNode } from 'react';
import styles from './Card.module.css';

interface CardProps {
  title?: ReactNode;
  subtitle?: ReactNode;
  /** Rendered top-right — typically a StatusBadge or a control. */
  action?: ReactNode;
  children: ReactNode;
  /** Removes body padding, for flush content such as maps and tables. */
  flush?: boolean;
  className?: string;
}

export function Card({
  title,
  subtitle,
  action,
  children,
  flush = false,
  className,
}: CardProps) {
  return (
    <section className={[styles.card, className].filter(Boolean).join(' ')}>
      {(title || action) && (
        <header className={styles.header}>
          <div className={styles.headings}>
            {title && <h2 className={styles.title}>{title}</h2>}
            {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
          </div>
          {action && <div className={styles.action}>{action}</div>}
        </header>
      )}
      <div className={flush ? styles.bodyFlush : styles.body}>{children}</div>
    </section>
  );
}
