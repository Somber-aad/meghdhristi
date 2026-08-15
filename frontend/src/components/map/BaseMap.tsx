import type { ReactNode } from 'react';
import { MapContainer, TileLayer } from 'react-leaflet';
import { MAP_INITIAL_VIEW, TILE_LAYER } from '@/config/env';
import styles from './BaseMap.module.css';

interface BaseMapProps {
  children?: ReactNode;
  /** CSS height. Defaults to filling its container. */
  height?: string;
}

/**
 * Leaflet container + basemap tiles.
 *
 * Kept free of any project data so overlay layers compose on top of it. If
 * tiles fail to load (offline, CDN blocked) the container still renders and
 * data layers remain visible against the background colour.
 */
export function BaseMap({ children, height }: BaseMapProps) {
  return (
    <div className={styles.wrapper} style={height ? { height } : undefined}>
      <MapContainer
        center={MAP_INITIAL_VIEW.center}
        zoom={MAP_INITIAL_VIEW.zoom}
        className={styles.map}
        scrollWheelZoom
        zoomControl
      >
        <TileLayer
          url={TILE_LAYER.url}
          attribution={TILE_LAYER.attribution}
          maxZoom={TILE_LAYER.maxZoom}
        />
        {children}
      </MapContainer>
    </div>
  );
}
