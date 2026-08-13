# Development Log

Concise chronological record. No source code or diary entries here.

## 2026-08-13 — Phase 0: Project Bootstrap & Persistent Context

- Created repository structure: `backend/`, `frontend/`, `ml/`, `data/`
  (raw/processed/external), `config/`, `tests/`, `docs/`.
- Created persistent documentation system in `docs/` (PROJECT_CONTEXT,
  CURRENT_STATE, ARCHITECTURE, DECISIONS, DATA_SOURCES, ML_NOTES,
  ROADMAP, this log).
- Established data-source configuration pattern:
  `config/data_sources/TEMPLATE.yaml`.
- Added `.gitignore` (env files, venvs, node_modules, data artifacts,
  model artifacts, OS/editor junk) and `.env.example` (placeholders only).
- Initialized git repository, made initial commit.
- Created Python 3.11 virtual environment (`.venv`) at project root;
  verified interpreter version.
- No datasets downloaded, no models trained, no application code
  implemented — out of scope for this phase.
- **Next phase:** Phase 1 — Data Ingestion.

## 2026-08-13 — Phase 1: Data Source Verification & Ingestion Pipeline

- Researched and live-verified 9 data sources across all 7 approved
  variable categories + study-area boundary — see docs/DATA_SOURCES.md.
  No dataset names/URLs/resolutions were guessed; unreachable/unconfirmed
  sources are documented as such (IMD server unreachable from this dev
  sandbox; exact IMD download URL unconfirmed; GEE flood-database Mumbai
  coverage unconfirmed).
- Built `ingestion/` package: `config.py` (YAML loader), `base.py`
  (orchestrator), `validation.py`, `metadata.py`, `cli.py`, and
  `providers/` with 5 adapters (osm_boundary, opentopography_dem,
  worldpop_population — fully working; mosdac_soil_moisture,
  era5_land_humidity — AUTH_REQUIRED stubs pending credentials).
- Added `config/data_sources/*.yaml` for all 9 sources (one per source,
  per the Phase 0 template pattern).
- Ran the pipeline live: `mumbai_boundary_osm` acquired for real (GeoJSON
  saved to `data/raw/`, gitignored); `worldpop_population` verified
  reachable/valid-format via range request (full 531MB-1.8GB download
  deferred to Phase 2 per the no-blind-downloads rule);
  `opentopography_dem`/`mosdac_soil_moisture`/`era5_land_humidity`
  correctly report AUTH_REQUIRED; IMD sources and flood-events correctly
  report disabled/not_implemented with reasons.
- Added 12 `unittest` tests (network mocked) — all passing.
- Only new dependency: `PyYAML` (installed into the Phase 0 `.venv`).
- **Blocker:** IMD gridded rainfall/temperature — the project's likely
  best free rainfall/temperature source — is unreachable from this dev
  environment and its exact download URL isn't confirmed. Needs retry
  from an unrestricted network or manual follow-up.
- **Next phase:** Phase 2 — Data Preparation.

## 2026-08-13 — Phase 2: Data Preparation & Spatial-Temporal Alignment (PARTIAL)

- Inspected actual Phase 1 outputs before writing any code: only the
  Mumbai boundary GeoJSON has real content; WorldPop population was only
  "verified reachable" (no bytes downloaded); everything else has no
  local raw data at all.
- Built `preparation/` package (`boundary.py`, `raster_clip.py`,
  `quality.py`, `units.py`, `temporal.py`, `metadata.py`, `cli.py`,
  `pipelines/prepare_boundary.py`) and installed `geopandas`, `rasterio`,
  `shapely` into the venv.
- Ran the boundary pipeline live: validated 2 district geometries (0
  invalid), dissolved into one AOI polygon, computed area (475.23 km²)
  and bbox — output + metadata sidecar in `data/processed/study_area/`.
- Tested rasterio's `/vsicurl/` windowed remote read against the real
  WorldPop URL for the Mumbai bbox; GDAL refused ("Range downloading not
  supported by this server"). Verified independently with curl: the
  server returns HTTP 200 (full body) even with an explicit Range
  header, despite advertising `Accept-Ranges: bytes`. Corrected the
  Phase 1 record (worldpop_population.yaml, DATA_SOURCES.md,
  ingestion/providers/worldpop_population.py) — population status
  demoted from "verified" to "access-pending"; full download needed but
  not performed.
- Per explicit project direction, clarified soil moisture's satellite
  source as an open decision — MOSDAC SWI is a candidate only, not final
  (docs/DATA_SOURCES.md, docs/DECISIONS.md).
- Documented provisional (not yet data-confirmed) decisions: daily
  target temporal resolution, ~0.25° candidate target grid resolution —
  see docs/ML_NOTES.md and docs/DECISIONS.md.
- Added `docs/DATA_QUALITY_REPORT.md` — 1 of 8 tracked datasets actually
  prepared; the other 7 documented as pending with specific reasons.
- Added 20 tests (preparation) on top of the existing 12 (ingestion); all
  32 passing.
- **Status: PARTIAL, not complete** — most approved variables still have
  no raw data to prepare. The pipeline architecture and generic
  transformations (spatial clip, quality checks, unit conversion,
  temporal alignment) are built and tested; only the boundary dataset
  had real data to run them against.
- **Next phase:** Phase 3 — Digital Twin State Engine (will also be
  constrained by the same pending-data blockers).

## 2026-08-13 — Phase 3: Digital Twin State Engine (PARTIAL)

- Built `digital_twin/` package: `models.py` (StateType: observed/
  derived/predicted/hazard/risk; StateStatus: available/pending/
  unavailable), `db.py` (SQLite schema: `spatial_units` +
  `state_records`, normalized for an eventual PostgreSQL/PostGIS
  migration), `study_area.py`, `state.py` (`TwinState` update/retrieval
  interface), `bootstrap.py`, `cli.py`, `testing.py` (synthetic grid,
  test-only, never wired into production paths).
- Ran `python -m digital_twin.cli bootstrap` live against the real Phase
  2 AOI: registered spatial unit `greater_mumbai_aoi` (475.23 km²,
  EPSG:4326), inserted 1 real `derived` value (`area_km2`) and 7
  explicit `pending` `observed` variables (rainfall, temperature,
  humidity, soil_moisture, elevation_dem, population,
  flood_events_extent) — each with a specific documented reason, no
  fabricated values.
- Added a minimal FastAPI app (`backend/app/main.py`,
  `GET /twin/state[/​{unit_id}]`) — started it live, curled both routes
  against the real bootstrapped state (200/404 as expected), stopped it.
  New deps: `fastapi`, `uvicorn` (the already-planned backend
  framework).
- `TwinState.upsert_state` enforces the missing-data contract at the
  interface level: `status=available` requires a value,
  `pending`/`unavailable` must not carry one — tested directly.
- Added 15 tests (digital_twin) — 47 total across ingestion/preparation/
  digital_twin, all passing. Fixed a floating-point step-drift bug found
  while testing the synthetic grid generator (`testing.py`) — switched
  from repeated float addition to index-based cell computation.
- **Status: PARTIAL** — the state engine itself works end-to-end on real
  data; most approved variables are still `pending` because Phase 1/2
  blockers are unchanged (no new credentials obtained, IMD still
  unreachable).
- **Next phase:** Phase 4 — Baseline ML (still constrained by the same
  pending-data blockers).
