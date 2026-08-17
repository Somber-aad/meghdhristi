import { useMemo } from 'react';
import { GeoJSON } from 'react-leaflet';
import type { Geometry } from 'geojson';
import type { Layer } from 'leaflet';

interface ClimateAOILayerProps {
  geometry: Geometry;
  /** The real value this shading represents. */
  value: number;
  /** Upper bound used only to normalise fill opacity — never changes the value shown. */
  scaleMax: number;
  /** Stroke/fill colour — pass one of the `--viz-*` tokens' literal hex. */
  color: string;
  /** Plain-text tooltip. State explicitly that this is an AOI aggregate, not a grid. */
  tooltip: string;
}

/**
 * Shades the whole AOI polygon by a single scalar value.
 *
 * The backend has no spatial climate grid — `/twin/state` and
 * `/rainfall/prediction` each return one number for the whole AOI. Rather
 * than invent a fake grid to make the map look more detailed than the data
 * actually is, this renders the real value as a uniform fill over the real
 * boundary: intensity (fill opacity) scales with the value, but the shape is
 * always the true AOI, never a fabricated cell pattern.
 */
export function ClimateAOILayer({ geometry, value, scaleMax, color, tooltip }: ClimateAOILayerProps) {
  const intensity = scaleMax > 0 ? Math.max(0, Math.min(1, value / scaleMax)) : 0;
  const fillOpacity = 0.14 + intensity * 0.5;

  // GeoJSON does not diff its `data` prop, so remount whenever the rendered
  // value changes (not just the geometry) to pick up the new fill.
  const layerKey = useMemo(
    () => `${JSON.stringify(geometry).length}:${value}:${color}`,
    [geometry, value, color],
  );

  function bindTooltip(_feature: unknown, layer: Layer) {
    layer.bindTooltip(tooltip, { sticky: true });
  }

  return (
    <GeoJSON
      key={layerKey}
      data={geometry}
      onEachFeature={bindTooltip}
      style={{
        color,
        weight: 1,
        opacity: 0.7,
        fillColor: color,
        fillOpacity,
      }}
    />
  );
}
