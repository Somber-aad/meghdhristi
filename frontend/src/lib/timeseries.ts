/**
 * Time-series preparation for charting.
 *
 * THE PROBLEM THIS SOLVES
 * -----------------------
 * Plotly breaks a line only where it encounters an explicit `null` y-value.
 * If observations simply *skip* dates:
 *
 *     [Jan-01, Jan-02, Jan-03, Jul-01, Jul-02]
 *
 * Plotly draws a continuous segment from Jan-03 straight to Jul-01, which
 * visually asserts six months of data that does not exist. `connectgaps:
 * false` does NOT prevent this — it only governs points that are already
 * null.
 *
 * So the gap must be materialised: we insert an explicit null-valued point
 * inside every interval longer than the expected cadence. That, combined with
 * `connectgaps: false`, produces a genuine break in the line.
 *
 * This is presentation logic, not science. It never interpolates, resamples,
 * fills, or otherwise manufactures a value — the inserted points are null by
 * construction.
 */

export interface TimePoint {
  /** ISO date or datetime string. */
  date: string;
  /** `null` means "observed to be missing". */
  value: number | null;
}

export interface PlotlySeries {
  x: string[];
  y: (number | null)[];
}

export type Cadence = 'daily' | 'hourly' | 'monthly';

const CADENCE_MS: Record<Exclude<Cadence, 'monthly'>, number> = {
  daily: 24 * 60 * 60 * 1000,
  hourly: 60 * 60 * 1000,
};

/** Tolerance for cadence comparison — absorbs DST shifts and leap seconds. */
const GAP_TOLERANCE = 1.5;

function toTime(date: string): number {
  const parsed = new Date(date).getTime();
  if (Number.isNaN(parsed)) {
    throw new Error(`Invalid date in time series: "${date}"`);
  }
  return parsed;
}

/** Sort ascending by date. Does not mutate the input. */
export function sortByDate(points: readonly TimePoint[]): TimePoint[] {
  return [...points].sort((a, b) => toTime(a.date) - toTime(b.date));
}

/**
 * Months are irregular in length, so cadence is compared in calendar months
 * rather than milliseconds.
 */
function monthIndex(date: string): number {
  const d = new Date(date);
  return d.getUTCFullYear() * 12 + d.getUTCMonth();
}

function isGap(previous: string, current: string, cadence: Cadence): boolean {
  if (cadence === 'monthly') {
    return monthIndex(current) - monthIndex(previous) > 1;
  }
  const step = CADENCE_MS[cadence];
  return toTime(current) - toTime(previous) > step * GAP_TOLERANCE;
}

/** Midpoint timestamp of a gap — where the explicit null marker is placed. */
function gapMarkerDate(previous: string, current: string): string {
  const midpoint = (toTime(previous) + toTime(current)) / 2;
  return new Date(midpoint).toISOString();
}

/**
 * Insert an explicit null-valued point into every interval wider than the
 * expected cadence, so the renderer breaks the line there.
 *
 * @param points  Observations, in any order. Sorted internally.
 * @param cadence Expected spacing between consecutive observations.
 */
export function insertGapMarkers(
  points: readonly TimePoint[],
  cadence: Cadence = 'daily',
): TimePoint[] {
  const sorted = sortByDate(points);
  if (sorted.length < 2) return sorted;

  const result: TimePoint[] = [sorted[0]];

  for (let i = 1; i < sorted.length; i += 1) {
    const previous = sorted[i - 1];
    const current = sorted[i];

    if (isGap(previous.date, current.date, cadence)) {
      result.push({ date: gapMarkerDate(previous.date, current.date), value: null });
    }
    result.push(current);
  }

  return result;
}

/**
 * Convert observations into Plotly `x` / `y` arrays with gaps materialised.
 *
 * Always pair the result with `connectgaps: false` on the trace.
 */
export function toPlotlySeries(
  points: readonly TimePoint[],
  cadence: Cadence = 'daily',
): PlotlySeries {
  const withGaps = insertGapMarkers(points, cadence);
  return {
    x: withGaps.map((p) => p.date),
    y: withGaps.map((p) => p.value),
  };
}

/**
 * Collapse observations into contiguous coverage ranges.
 *
 * Mirrors `preparation/temporal.contiguous_periods()` in intent: report
 * coverage as ranges rather than as an unreadable list of dates. Used to state
 * what a series actually covers, rather than implying it is continuous.
 */
export function contiguousRanges(
  points: readonly TimePoint[],
  cadence: Cadence = 'daily',
): Array<{ start: string; end: string }> {
  const observed = sortByDate(points).filter((p) => p.value !== null);
  if (observed.length === 0) return [];

  const ranges: Array<{ start: string; end: string }> = [];
  let start = observed[0].date;
  let previous = observed[0].date;

  for (let i = 1; i < observed.length; i += 1) {
    const current = observed[i].date;
    if (isGap(previous, current, cadence)) {
      ranges.push({ start, end: previous });
      start = current;
    }
    previous = current;
  }
  ranges.push({ start, end: previous });

  return ranges;
}
