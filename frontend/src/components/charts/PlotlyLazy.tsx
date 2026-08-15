/**
 * Lazy-loading wrapper around react-plotly.js.
 *
 * Plotly is large. Code-splitting it into its own chunk keeps the initial
 * bundle fast. The vite.config.ts `manualChunks.plotly` entry ensures plotly.js
 * and react-plotly.js land in a separate chunk that is only fetched when the
 * first chart component mounts.
 *
 * This file exports the Suspense-compatible lazy component.
 * Callers must render it inside a <Suspense> boundary (TimeSeriesChart handles
 * that through the page-level Suspense in App.tsx).
 */

import { lazy } from 'react';

const Plot = lazy(() => import('react-plotly.js'));

export default Plot;
