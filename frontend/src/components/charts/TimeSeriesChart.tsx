import { useMemo } from 'react';
import Plot from './PlotlyLazy';
import type { Cadence, TimePoint } from '@/lib/timeseries';
import { toPlotlySeries } from '@/lib/timeseries';
import styles from './TimeSeriesChart.module.css';

export interface ChartSeries {
  id: string;
  name: string;
  points: TimePoint[];
  kind: 'observed' | 'predicted' | 'baseline';
  /** Optional [{date, low, high}] band; only drawn if legitimately supplied. */
  uncertainty?: Array<{ date: string; low: number; high: number }>;
}

interface TimeSeriesChartProps {
  series: ChartSeries[];
  cadence?: Cadence;
  yTitle?: string;
  height?: number;
}

const SERIES_COLOR: Record<ChartSeries['kind'], string> = {
  observed: '#38bdf8',
  predicted: '#c084fc',
  baseline: '#94a3b8',
};

const SERIES_DASH: Record<ChartSeries['kind'], 'solid' | 'dash'> = {
  observed: 'solid',
  predicted: 'dash',
  baseline: 'dash',
};

/**
 * Plotly time-series abstraction shared by the Rainfall page's charts.
 *
 * Gap handling is the load-bearing behaviour here: every series is run
 * through `toPlotlySeries`, which materialises an explicit null at any
 * interval wider than `cadence` (see src/lib/timeseries.ts), and every trace
 * sets `connectgaps: false`. Together these guarantee missing periods render
 * as a visible break, never as an interpolated line.
 */
export function TimeSeriesChart({
  series,
  cadence = 'daily',
  yTitle,
  height = 340,
}: TimeSeriesChartProps) {
  const traces = useMemo(
    () =>
      series.map((s) => {
        const { x, y } = toPlotlySeries(s.points, cadence);
        return {
          type: 'scatter' as const,
          mode: 'lines+markers' as const,
          name: s.name,
          x,
          y,
          connectgaps: false,
          line: { color: SERIES_COLOR[s.kind], width: 2, dash: SERIES_DASH[s.kind] },
          marker: { color: SERIES_COLOR[s.kind], size: 4 },
          hovertemplate: `%{x|%d %b %Y}<br>${s.name}: %{y}<extra></extra>`,
        };
      }),
    [series, cadence],
  );

  const uncertaintyTraces = useMemo(
    () =>
      series
        .filter((s) => s.uncertainty && s.uncertainty.length > 0)
        .flatMap((s) => {
          const band = s.uncertainty!;
          return [
            {
              type: 'scatter' as const,
              mode: 'lines' as const,
              name: `${s.name} (upper)`,
              x: band.map((p) => p.date),
              y: band.map((p) => p.high),
              line: { width: 0 },
              showlegend: false,
              hoverinfo: 'skip' as const,
            },
            {
              type: 'scatter' as const,
              mode: 'lines' as const,
              name: `${s.name} uncertainty`,
              x: band.map((p) => p.date),
              y: band.map((p) => p.low),
              fill: 'tonexty' as const,
              fillcolor: 'rgba(192, 132, 252, 0.15)',
              line: { width: 0 },
              showlegend: true,
              hoverinfo: 'skip' as const,
            },
          ];
        }),
    [series],
  );

  return (
    <div className={styles.wrapper} style={{ height }}>
      <Plot
        data={[...uncertaintyTraces, ...traces]}
        layout={{
          autosize: true,
          margin: { l: 52, r: 16, t: 8, b: 40 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { family: 'Inter, sans-serif', size: 12, color: '#9db0c6' },
          xaxis: {
            type: 'date',
            gridcolor: '#1e2a38',
            linecolor: '#27364a',
            tickfont: { color: '#6b7f96' },
          },
          yaxis: {
            title: yTitle ? { text: yTitle } : undefined,
            gridcolor: '#1e2a38',
            linecolor: '#27364a',
            tickfont: { color: '#6b7f96' },
            zeroline: false,
          },
          legend: {
            orientation: 'h',
            y: -0.22,
            font: { color: '#9db0c6', size: 11 },
          },
          hovermode: 'x unified',
        }}
        config={{ responsive: true, displaylogo: false, displayModeBar: false }}
        style={{ width: '100%', height: '100%' }}
        useResizeHandler
      />
    </div>
  );
}
