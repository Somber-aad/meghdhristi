import { MAP_LAYERS, type MapLayerId } from './layers';
import { useCapability } from '@/hooks/useCapability';
import styles from './MapControls.module.css';

interface MapControlsProps {
  activeLayers: Set<MapLayerId>;
  onToggle: (id: MapLayerId) => void;
}

function LayerRow({
  layer,
  active,
  onToggle,
}: {
  layer: (typeof MAP_LAYERS)[number];
  active: boolean;
  onToggle: (id: MapLayerId) => void;
}) {
  const capability = useCapability(layer.capability ?? 'twin.state');
  // A layer with no declared capability (the AOI) is always available.
  const isAvailable = layer.capability === null || capability.isImplemented;

  return (
    <li className={styles.row}>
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
    </li>
  );
}

/**
 * Layer toggle panel. Layers backed by an unimplemented capability render
 * disabled with a reason instead of a checkbox that would do nothing.
 */
export function MapControls({ activeLayers, onToggle }: MapControlsProps) {
  return (
    <div className={styles.panel}>
      <p className={styles.heading}>Layers</p>
      <ul className={styles.list}>
        {MAP_LAYERS.map((layer) => (
          <LayerRow
            key={layer.id}
            layer={layer}
            active={activeLayers.has(layer.id)}
            onToggle={onToggle}
          />
        ))}
      </ul>
    </div>
  );
}
