/**
 * Geometry helpers for the map layer.
 *
 * Coordinate-order conversion only — no spatial analysis. Anything
 * scientific (areas, overlaps, weighting, clipping) is computed in the Python
 * preparation pipelines and arrives already reduced.
 */

import type { BBox } from '@/api/types';

/** Leaflet's `[[southLat, westLon], [northLat, eastLon]]`. */
export type LeafletBounds = [[number, number], [number, number]];

/**
 * Convert a GeoJSON bbox to Leaflet bounds.
 *
 * GeoJSON is `[minLon, minLat, maxLon, maxLat]` (RFC 7946, lon first);
 * Leaflet is lat first. Getting this backwards silently puts Mumbai in the
 * Indian Ocean, so it is isolated here and unit-tested.
 */
export function bboxToLeafletBounds(bbox: BBox | null): LeafletBounds | null {
  if (!bbox) return null;
  const [minLon, minLat, maxLon, maxLat] = bbox;
  return [
    [minLat, minLon],
    [maxLat, maxLon],
  ];
}

/** Centre of a bbox as Leaflet `[lat, lon]`. */
export function bboxCenter(bbox: BBox | null): [number, number] | null {
  if (!bbox) return null;
  const [minLon, minLat, maxLon, maxLat] = bbox;
  return [(minLat + maxLat) / 2, (minLon + maxLon) / 2];
}
