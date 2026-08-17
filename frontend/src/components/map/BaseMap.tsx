import { useEffect, type ReactNode } from 'react';
import { MapContainer, TileLayer, useMap } from 'react-leaflet';
// Leaflet's own stylesheet was never imported anywhere in this project. Without
// it, `.leaflet-container` has no `overflow: hidden` and the tile/marker panes
// have no `position: absolute`, so tiles are laid out with plain document flow
// instead of being clipped and stacked at the pane's origin — the tile pane
// measured ~1300px tall inside a 420px-tall card, with tiles scattered outside
// the visible area. That was the actual cause of the map looking broken/dark
// (mostly background colour showing through) and "pixelated" (tiles landing in
// the wrong place, not a resolution problem) — not the tile provider or zoom
// level, which are separate, smaller issues fixed below.
import 'leaflet/dist/leaflet.css';
import { MAP_INITIAL_VIEW, TILE_LAYER } from '@/config/env';
import styles from './BaseMap.module.css';

interface BaseMapProps {
  children?: ReactNode;
  /** CSS height. Defaults to filling its container. */
  height?: string;
}

/**
 * Keeps Leaflet's internal viewport in sync with its actual rendered size.
 *
 * Leaflet measures its container once, synchronously, when the map
 * initialises. This map sits inside a CSS Grid `1fr` column (see
 * OverviewPage.module.css `.body`), and the browser does not always finish
 * assigning that column's final width before React mounts the map — Leaflet
 * then caches a viewport smaller than the element ends up being. The
 * symptom is a map that renders tiles correctly only in a small region while
 * the rest of the card shows the plain (near-black) background, and — once
 * the user pans/zooms — tiles that appear to jump to the wrong place or
 * render as oversized blocks, because Leaflet is positioning them against a
 * coordinate space narrower than what's actually on screen.
 *
 * A `ResizeObserver` on Leaflet's own container re-syncs the viewport
 * whenever its real size changes, which also covers the sidebar
 * collapsing/expanding and any other layout-driven resize that doesn't fire
 * a `window resize` event.
 */
function MapResizeSync() {
  const map = useMap();

  useEffect(() => {
    const container = map.getContainer();
    // Correct any size Leaflet cached before layout finished settling.
    map.invalidateSize();

    const observer = new ResizeObserver(() => map.invalidateSize());
    observer.observe(container);
    return () => observer.disconnect();
  }, [map]);

  return null;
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
        <MapResizeSync />
        <TileLayer
          url={TILE_LAYER.url}
          attribution={TILE_LAYER.attribution}
          maxZoom={TILE_LAYER.maxZoom}
          maxNativeZoom={TILE_LAYER.maxZoom}
          // The URL template's `{r}` placeholder only resolves to `@2x` when
          // this is set — without it, Leaflet always requests standard-res
          // tiles and the browser upscales them on high-DPI screens, which is
          // a second, independent source of visible blockiness besides the
          // resize-sync fix above.
          detectRetina
        />
        {children}
      </MapContainer>
    </div>
  );
}
