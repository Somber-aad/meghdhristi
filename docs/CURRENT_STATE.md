# Current State

**Phase: 3 — Digital Twin State Engine (PARTIAL)**

Marked partial, not complete: the state engine itself is real and
working, but most approved variables are still explicitly `pending` —
Phase 2's data availability hasn't changed.

## Established

- `digital_twin/` package: `models.py` (StateType/StateStatus/
  SpatialUnit/StateRecord), `db.py` (SQLite schema), `study_area.py`
  (loads the real Phase 2 AOI), `state.py` (`TwinState`: register/
  upsert/get), `bootstrap.py`, `cli.py`, `testing.py` (synthetic-grid
  fixture, test-only).
- **Real state, bootstrapped and verified live**: spatial unit
  `greater_mumbai_aoi` (475.23 km², EPSG:4326, from Phase 2) + 1 real
  `derived` value (`area_km2`) + 7 explicit `observed`/`pending`
  variables (rainfall, temperature, humidity, soil_moisture,
  elevation_dem, population, flood_events_extent) — each with a
  specific pending reason, no fabricated values (`value=NULL` enforced
  by `TwinState.upsert_state`).
- **Minimal FastAPI demo** (`backend/app/main.py`): `GET /twin/state`,
  `GET /twin/state/{unit_id}` — run live and curl-tested against the
  real bootstrapped state (200 for known unit, 404 for unknown).
- 15 new tests (digital_twin) on top of the existing 32 (ingestion +
  preparation) — **47 total, all passing**.
- New dependencies: `fastapi`, `uvicorn` (already the planned backend
  framework, just not previously installed).
- Storage decision: SQLite for now, schema shaped for a later
  PostgreSQL/PostGIS migration — see docs/DECISIONS.md.

## NOT Implemented / Pending

- Same 7 pending variables as Phase 2 (see
  [DATA_SOURCES.md](DATA_SOURCES.md)) — nothing new unblocked.
- No ML grid finalized (intentionally — Phase 2 left it open).
- No ML models, flood hazard, risk/exposure calculations, or dashboard.
- No `predicted`/`hazard`/`risk` state values exist yet (schema supports
  them; proven only with synthetic values in tests).

## Next Phase

**Phase 4 — Baseline ML.** Will still be constrained by the same
pending-data blockers unless the project owner supplies API keys (see
[DATA_SOURCES.md](DATA_SOURCES.md)).
