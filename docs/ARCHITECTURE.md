# Architecture

## Status

This describes the *intended* architecture direction, not a built system.
As of Phase 0, no components beyond project scaffolding exist.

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
