import { Brand } from './Brand';
import { Navigation } from './Navigation';
import { SystemStatus } from './SystemStatus';
import styles from './Sidebar.module.css';

interface SidebarProps {
  /** Mobile drawer visibility. Ignored at desktop widths. */
  open: boolean;
  onNavigate: () => void;
}

export function Sidebar({ open, onNavigate }: SidebarProps) {
  return (
    <aside
      className={[styles.sidebar, open ? styles.open : ''].filter(Boolean).join(' ')}
      onClick={onNavigate}
    >
      <Brand />
      <Navigation />
      <SystemStatus />
    </aside>
  );
}
