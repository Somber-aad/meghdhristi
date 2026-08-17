import { useState } from 'react';
import { MAP_LAYERS, type MapLayerId } from './layers';
import { useCapability } from '@/hooks/useCapability';
import styles from './MapControls.module.css';

const PANEL_OPEN_KEY = 'meghdrishti:mapLayersPanelOpen';

function readInitialOpen(): boolean {
  if (typeof window === 'undefined') return true;
  const stored = window.sessionStorage.getItem(PANEL_OPEN_KEY);
  return stored === null ? true : stored === '1';
}

interface MapControlsProps {
  activeLayers: Set<MapLayerId>;
  onToggle: (id: MapLayerId) => void;
  /** Real value summary shown under a layer's row once it has data, keyed by layer id. */
  valueLabels?: Partial<Record<MapLayerId, string | null>>;
}

function LayerRow({
  layer,
  active,
  onToggle,
  valueLabel,
}: {
  layer: (typeof MAP_LAYERS)[number];
  active: boolean;
  onToggle: (id: MapLayerId) => void;
  valueLabel?: string | null;
}) {
  const capability = useCapability(layer.capability ?? 'twin.state');
  // A layer with no declared capability (the AOI) is always available.
  const isAvailable = layer.capability === null || capability.isImplemented;

  return (
    <li className={styles.row}>
      <div className={styles.rowHead}>
        <label className={isAvailable ? styles.label : styles.labelDisabled}>
          <input
            type="checkbox"
            checked={active && isAvailable}
            disabled={!isAvailable}
            onChange={() => onToggle(layer.id)}
          />
          <span>{layer.label}</span>
        </label>
        {!isAvailable && (
          <span className={styles.reason} title={capability.descriptor.blockedBy}>
            not yet available
          </span>
        )}
      </div>
      {isAvailable && active && valueLabel && (
        <p className={styles.value}>{valueLabel}</p>
      )}
    </li>
  );
}

/**
 * Layer toggle panel. Layers backed by an unimplemented capability render
 * disabled with a reason instead of a checkbox that would do nothing.
 *
 * Collapsible: state persists in sessionStorage so it survives re-renders
 * and navigation within the tab but resets on a fresh session, matching the
 * rest of the app's "no fake persistence" stance.
 */
export function MapControls({ activeLayers, onToggle, valueLabels }: MapControlsProps) {
  const [open, setOpen] = useState(readInitialOpen);

  function toggleOpen() {
    setOpen((prev) => {
      const next = !prev;
      window.sessionStorage.setItem(PANEL_OPEN_KEY, next ? '1' : '0');
      return next;
    });
  }

  if (!open) {
    return (
      <button
        type="button"
        className={styles.reopenButton}
        onClick={toggleOpen}
        aria-label="Show map layers"
      >
        Layers
      </button>
    );
  }

  return (
    <div className={styles.panel}>
      <div className={styles.header}>
        <p className={styles.heading}>Layers</p>
        <button
          type="button"
          className={styles.closeButton}
          onClick={toggleOpen}
          aria-label="Hide map layers panel"
        >
          ×
        </button>
      </div>
      <ul className={styles.list}>
        {MAP_LAYERS.map((layer) => (
          <LayerRow
            key={layer.id}
            layer={layer}
            active={activeLayers.has(layer.id)}
            onToggle={onToggle}
            valueLabel={valueLabels?.[layer.id]}
          />
        ))}
      </ul>
    </div>
  );
}
