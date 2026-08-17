/**
 * Top-level route definition.
 *
 * Five routes — one per navigation item — wrapped in the AppShell layout.
 * Pages are lazy-loaded so the initial bundle stays small; the AppShell and
 * its shared components (Sidebar, Navigation, SystemStatus) are always eager.
 *
 * The `Navigate` fallback sends any unknown path to `/` rather than showing
 * a blank shell.
 */

import { lazy, Suspense } from 'react';
import { Routes, Route, Navigate } from 'react-router-dom';
import { AppShell } from '@/components/layout/AppShell';
import { StateBlock } from '@/components/ui/StateBlock';

const OverviewPage = lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage })),
);
const RainfallPage = lazy(() =>
  import('./pages/RainfallPage').then((m) => ({ default: m.RainfallPage })),
);
const FloodRiskPage = lazy(() =>
  import('./pages/FloodRiskPage').then((m) => ({ default: m.FloodRiskPage })),
);
const ScenariosPage = lazy(() =>
  import('./pages/ScenariosPage').then((m) => ({ default: m.ScenariosPage })),
);
const DataModelsPage = lazy(() =>
  import('./pages/DataModelsPage').then((m) => ({ default: m.DataModelsPage })),
);

function PageFallback() {
  return <StateBlock state="loading" size="lg" title="Loading page…" />;
}

export function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route
          path="/"
          element={
            <Suspense fallback={<PageFallback />}>
              <OverviewPage />
            </Suspense>
          }
        />
        <Route
          path="/rainfall"
          element={
            <Suspense fallback={<PageFallback />}>
              <RainfallPage />
            </Suspense>
          }
        />
        <Route
          path="/flood-risk"
          element={
            <Suspense fallback={<PageFallback />}>
              <FloodRiskPage />
            </Suspense>
          }
        />
        <Route
          path="/scenarios"
          element={
            <Suspense fallback={<PageFallback />}>
              <ScenariosPage />
            </Suspense>
          }
        />
        <Route
          path="/data-models"
          element={
            <Suspense fallback={<PageFallback />}>
              <DataModelsPage />
            </Suspense>
          }
        />
        {/* Catch-all: redirect to Overview */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}
