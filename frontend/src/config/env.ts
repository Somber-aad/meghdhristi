/**
 * Runtime configuration, read once from Vite env vars.
 *
 * Everything here has a safe default so the app boots without a .env file.
 * See frontend/.env.example for the documented set.
 */

function readInt(raw: string | undefined, fallback: number): number {
  if (raw === undefined || raw.trim() === '') return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

/**
 * Base path prefixed onto every API request.
 *
 * Defaults to `/api`, which the Vite dev server proxies to the FastAPI origin
 * (vite.config.ts). The backend registers no CORS middleware, so same-origin
 * requests through the proxy are the only workable browser path in dev.
 */
export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL ?? '/api';

export const API_TIMEOUT_MS: number = readInt(
  import.meta.env.VITE_API_TIMEOUT_MS,
  10_000,
);

/**
 * Background refetch interval for server state, in milliseconds.
 *
 * `0` disables polling, which is the default: the backend exposes no
 * real-time or streaming update mechanism, so polling it aggressively would
 * imply a liveness the system does not actually have. Configured centrally
 * rather than hardcoded per component.
 */
export const POLL_INTERVAL_MS: number = readInt(
  import.meta.env.VITE_POLL_INTERVAL_MS,
  0,
);

export const POLLING_ENABLED: boolean = POLL_INTERVAL_MS > 0;

/** Greater Mumbai. Used only as an initial map view before the real AOI
 *  geometry arrives from the API — never as a substitute for it. */
export const MAP_INITIAL_VIEW = {
  center: [19.08, 72.88] as [number, number],
  zoom: 10,
};

/**
 * CARTO Voyager, not Dark Matter: measured, the `dark_all` tileset averages
 * RGB(9,9,9) — effectively black, which is why the map read as unreadably
 * dark. Voyager keeps the app's dark chrome around it while giving the map
 * itself real contrast (roads/labels/land use legible, AOI overlay stands
 * out against it). `maxZoom` is capped at 18: sampled tiles confirm CARTO's
 * real detail thins out sharply past that (z18 ≈ 78 distinct colours per
 * tile, z20 ≈ 20, ~78% one flat colour) — zooming further was producing the
 * "large pixelated blocks" because Leaflet was stretching near-blank tiles,
 * not because the underlying climate data has that resolution.
 */
export const TILE_LAYER = {
  url: 'https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png',
  attribution:
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>',
  maxZoom: 18,
};
