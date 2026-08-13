# Architectural Decisions

Record of significant, durable decisions. Trivial choices are omitted.

- Greater Mumbai is the MVP study area.
- Extreme rainfall → flood risk is the initial disaster pathway.
- Only INSAT/MOSDAC satellite data is used, limited to the variables
  already selected in Phase 0 (rainfall, temperature, humidity, elevation,
  soil moisture).
- No new climate/satellite parameters are added without explicit approval.
- Exact grid resolution will be determined after inspecting actual data
  resolution (Phase 1/2), not assumed up front.
- Python 3.11 is the project interpreter (not 3.14, which is also present
  on the dev machine).
- Every external data source has its own configuration entry
  (`config/data_sources/`) rather than hardcoded URLs/paths/credentials in
  application code.
- Continuous ingestion is not part of the MVP; ingestion is on-demand/batch.
- Automatic periodic (e.g. six-month) model retraining is a future
  feature, not implemented in the MVP.
- Baseline ML model is XGBoost; advanced architectures are evaluated in
  Phase 5, not chosen up front.
- Infrastructure is kept minimal: Docker/Docker Compose only. No
  Kubernetes, Kafka, Flink, Airflow, or MinIO unless a later phase proves
  the need.
- Project repository lives on the D: drive due to limited C: drive space.
- `docs/` is the persistent project memory; conversation history is not
  relied upon across sessions.
