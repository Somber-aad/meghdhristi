import { NavLink } from 'react-router-dom';
import styles from './Navigation.module.css';

/**
 * Five sections, driven by what an operator needs to look at — deliberately
 * NOT one entry per roadmap phase. The 16 phases describe how the system gets
 * built, not how it is navigated.
 */
export const NAV_ITEMS = [
  { to: '/', label: 'Overview', end: true },
  { to: '/rainfall', label: 'Rainfall', end: false },
  { to: '/flood-risk', label: 'Flood Risk', end: false },
  { to: '/scenarios', label: 'Scenarios', end: false },
  { to: '/data-models', label: 'Data & Models', end: false },
] as const;

export function Navigation() {
  return (
    <nav className={styles.nav} aria-label="Primary">
      <ul className={styles.list}>
        {NAV_ITEMS.map((item) => (
          <li key={item.to}>
            <NavLink
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                isActive ? `${styles.link} ${styles.active}` : styles.link
              }
            >
              {item.label}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}
