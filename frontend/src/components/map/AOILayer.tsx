import { useEffect, useMemo } from 'react';
import { GeoJSON, useMap } from 'react-leaflet';
import type { Geometry } from 'geojson';
import { bboxToLeafletBounds } from '@/lib/geo';
import type { BBox } from '@/api/types';

// Matches --viz-aoi in tokens.css. Duplicated as a literal — see the style
// prop below for why.
const AOI_STROKE = '#38bdf8';

interface AOILayerProps {
  /** Authoritative AOI geometry, straight from `GET /twin/state`. */
  geometry: Geometry;
  bbox: BBox | null;
  /** Fit the viewport to the AOI on first render. */
  fitBounds?: boolean;
}

/**
 * Renders the canonical Greater Mumbai AOI.
 *
 * The geometry is the project's authoritative boundary
 * (`data/processed/study_area/greater_mumbai_boundary.geojson`, dissolved in
 * Phase 2), delivered by the API rather than duplicated into the frontend —
 * so there is exactly one source of truth and no approximate coordinates.
 */
export function AOILayer({ geometry, bbox, fitBounds = true }: AOILayerProps) {
  const map = useMap();

  // Re-mount the GeoJSON layer when the geometry actually changes: Leaflet's
  // GeoJSON layer does not diff its `data` prop.
  const geometryKey = useMemo(() => JSON.stringify(geometry).length.toString(), [geometry]);

  useEffect(() => {
    if (!fitBounds) return;
    const bounds = bboxToLeafletBounds(bbox);
    if (bounds) {
      map.fitBounds(bounds, { padding: [24, 24] });
    }
  }, [map, bbox, fitBounds]);

  return (
    <GeoJSON
      key={geometryKey}
      data={geometry}
      // Literal colours, not CSS variables: Leaflet writes these into SVG
      // presentation attributes, where var() support is inconsistent.
      style={{
        color: AOI_STROKE,
        weight: 2,
        opacity: 0.9,
        fillColor: AOI_STROKE,
        fillOpacity: 0.08,
      }}
    />
  );
}
