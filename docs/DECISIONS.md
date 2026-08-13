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
- Never guess a dataset's real download URL/API shape when it can't be
  confirmed live — mark the source access-pending and document the gap
  instead (applied to IMD in Phase 1, whose server was unreachable from
  the dev sandbox and whose exact file-download endpoint wasn't visible
  from its product page).
- No blind full-size downloads of large datasets (WorldPop's India raster
  is 531MB-1.8GB) — verify reachability/format via a small request (e.g.
  HTTP range read) first; full acquisition happens only when a later
  phase actually needs the data, with clipping to Greater Mumbai done on
  read rather than downloading the whole country.
- Ingestion providers use Python's stdlib (`urllib`) for HTTP, not
  `requests` — avoids an unneeded dependency for simple GET/range
  requests. `PyYAML` was added as the only new Phase 1 dependency, since
  the config-loading requirement genuinely needs a YAML parser.
- MOSDAC's soil moisture product ("Soil Wetness Index") is SMAP-derived
  (NASA L-band radiometer), not an INSAT-3D/3DR sensor product, despite
  being hosted on the MOSDAC/INSAT portal — flagged for project-owner
  awareness against the INSAT/MOSDAC-only mandate rather than silently
  treated as compliant. Soil moisture/wetness stays an approved MVP
  variable; the satellite source that supplies it remains an open,
  unfinalized decision (Phase 2) — MOSDAC SWI is a candidate, not the
  selection.
- A source advertising `Accept-Ranges: bytes` does not guarantee it
  actually serves partial content — verify with a real Range request
  (check for HTTP 206, not just 200) before designing a windowed/clip-
  on-read pipeline around it. Discovered in Phase 2: WorldPop's server
  claims range support but always returns the full body; rasterio/GDAL's
  vsicurl probe correctly refused the connection. The Phase 1 record was
  corrected accordingly.
- MVP target temporal resolution: **daily**, matching IMD's daily
  gridded rainfall/temperature products (the primary intended sources).
  Provisional — to be confirmed once real IMD/ERA5-Land files can
  actually be inspected.
- Digital Twin storage (Phase 3): SQLite, not PostgreSQL/PostGIS, for
  now — stdlib-only, zero new dependency, sufficient for a single-AOI
  state engine with no concurrent writers. Schema is normalized
  (spatial_units + state_records) so migrating to the project's existing
  Postgres/PostGIS Docker setup later is a storage-layer swap, not a
  redesign. Revisit once a real multi-cell grid or concurrent access
  needs it.
- MVP target grid resolution: **~0.25° (~25km), candidate only** —
  matches the rainfall driver's documented resolution (the coarsest of
  the primary approved variables once IMD 1° temperature is deprioritized
  in favor of ERA5-Land's ~9km). Finer sources (DEM 30m, population
  100m) would be spatially aggregated down to this grid, not the reverse.
  Provisional pending actual inspection of a real rainfall/DEM raster —
  no source data has been downloaded to confirm this yet.
