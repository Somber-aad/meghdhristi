# Architecture

## Status

Built so far: `ingestion/` (Phase 1), `preparation/` (Phase 2), and
`digital_twin/` (Phase 3, real). Everything from ML Models onward in the
flow below is still just the intended direction.

## Digital Twin State (Phase 3, implemented)

`digital_twin/` — a lightweight state engine, not a live simulation yet:

- **Storage**: SQLite (`data/processed/digital_twin.sqlite`, stdlib
  `sqlite3`, zero new dependency). Schema is deliberately normalized
  (`spatial_units` + `state_records`) so a later move to PostgreSQL/
  PostGIS — via the project's existing Docker setup, once real scale or
  spatial-query needs justify it — is a storage-layer swap, not a
  redesign (`geometry_geojson TEXT` -> `geometry(Polygon,4326)`).
- **Spatial unit**: currently one real unit, the Phase 2 Greater Mumbai
  AOI (`greater_mumbai_aoi`, 475.23 km², EPSG:4326). No ML grid is
  finalized (see docs/DECISIONS.md) — `digital_twin/testing.py` has a
  synthetic multi-cell grid generator used only in tests, clearly
  labeled `TEST_FIXTURE_*`, never used by the real bootstrap/API.
- **State types**: `observed` / `derived` / `predicted` / `hazard` /
  `risk`, kept conceptually separate in `state_records.state_type`. Only
  `observed` (pending, per variable) and `derived` (`area_km2`, real)
  are populated so far — no ML/hazard/risk exists yet.
- **Missing data**: represented explicitly (`status=pending`,
  `value=NULL`) — the interface (`TwinState.upsert_state`) rejects any
  record that mixes `available` status with a null value, or a
  non-available status with a non-null value.
- **Access**: `python -m digital_twin.cli bootstrap|show`, or
  `GET /twin/state`, `GET /twin/state/{unit_id}` via
  `backend/app/main.py` (minimal FastAPI demo, not the final API).

## Intended High-Level Flow

```
Data Sources (INSAT/MOSDAC, DEM, soil moisture, flood records, population)
        │
        ▼
Data Processing  (cleaning, regridding, alignment to Greater Mumbai AOI)
        │
        ▼
Digital Twin State  (unified spatiotemporal state representation)
        │
        ▼
ML Models  (baseline: XGBoost → advanced: evaluated later)
        │
        ▼
Flood Hazard Engine  (rainfall → flood risk pathway)
        │
        ▼
Risk + Population Exposure
        │
        ▼
What-If Simulation
        │
        ▼
Dashboard (React + Leaflet + Plotly, served via FastAPI backend)
```

## Planned Major Technologies

| Layer | Technology |
|---|---|
| Backend API | FastAPI (Python 3.11) |
| Database | PostgreSQL + PostGIS |
| Data science | Pandas, NumPy, Xarray |
| ML baseline | XGBoost |
| ML advanced | PyTorch (model choice TBD in Phase 5) |
| Frontend | React + TypeScript |
| Mapping | Leaflet |
| Charting | Plotly |
| Packaging | Docker / Docker Compose |

## Explicit Non-Goals (current stage)

Kubernetes, Kafka, Flink, Airflow, MinIO, and microservice decomposition
are not part of this architecture unless a later phase demonstrates a
genuine need.
