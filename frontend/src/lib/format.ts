/**
 * Presentation-only formatting.
 *
 * Nothing here computes a scientific quantity. Unit conversion, aggregation
 * and derivation belong to the Python pipelines — this module only decides how
 * an already-computed number is written down.
 */

/** Format a numeric measurement for display. Returns an em dash for null. */
export function formatValue(
  value: number | null | undefined,
  options: { decimals?: number } = {},
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const decimals = options.decimals ?? inferDecimals(value);
  return value.toLocaleString('en-IN', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function inferDecimals(value: number): number {
  const magnitude = Math.abs(value);
  if (magnitude >= 1000) return 0;
  if (magnitude >= 10) return 1;
  return 2;
}

/** Human-readable unit suffix. The backend supplies these verbatim. */
export function formatUnit(unit: string | null | undefined): string {
  if (!unit) return '';
  switch (unit) {
    case 'km2':
      return 'km²';
    case 'mm':
      return 'mm';
    case 'c':
    case 'C':
    case 'celsius':
      return '°C';
    case 'pct':
    case 'percent':
      return '%';
    default:
      return unit;
  }
}

/** ISO timestamp -> readable local datetime. */
export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString('en-IN', {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** ISO date -> readable date (no time component). */
export function formatDate(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleDateString('en-IN', {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
  });
}

/** Compact relative age, e.g. "just now", "4 min ago". */
export function formatRelative(iso: string | null | undefined): string {
  if (!iso) return '—';
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return '—';

  const seconds = Math.floor((Date.now() - then) / 1000);
  if (seconds < 10) return 'just now';
  if (seconds < 60) return `${seconds}s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return `${Math.floor(hours / 24)} d ago`;
}

/** `snake_case` / `kebab-case` variable id -> Title Case label. */
export function humanizeVariable(name: string): string {
  const overrides: Record<string, string> = {
    area_km2: 'Area',
    elevation_dem: 'Elevation (DEM)',
    flood_events_extent: 'Flood Events Extent',
    soil_moisture: 'Soil Moisture',
  };
  if (overrides[name]) return overrides[name];

  return name
    .split(/[_-]/)
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}
