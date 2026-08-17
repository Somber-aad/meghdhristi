# Frontend

React 19 + TypeScript + Vite dashboard (Leaflet for mapping, Plotly for
charts, TanStack Query for server state). Run:

    npm install
    npm run dev

The dev server proxies `/api/*` to the FastAPI backend (see
`vite.config.ts` / `.env.example` — `VITE_BACKEND_ORIGIN`, default
`http://127.0.0.1:8000`). The backend registers no CORS middleware, so
this proxy is the only workable browser path in dev.

Pages: Overview (Digital Twin state + AOI map), Rainfall (observed
history, T+1 prediction, model metrics, feature importance), Scenarios
(rainfall-model What-If — real; flood-hazard What-If — honestly
not-implemented), Flood Risk, Data & Models.

Every backend capability the UI is designed to consume — implemented or
not — is declared in `src/api/capabilities.ts`, which `useCapability`
resolves to an explicit `unavailable` state (no request, no placeholder
data) for anything not yet `integrated`. `npm run typecheck` / `npm run
build` / `npm test` (vitest; no test files exist yet on this branch).
