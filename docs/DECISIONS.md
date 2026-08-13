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
- Baseline ML dataset contract (Phase 4): a prepared daily time series
  per variable at `data/processed/timeseries/<variable>.csv` (columns
  `date`, `value`, standard unit per `preparation/units.py`) is the one
  input shape `ml/` accepts. Only rainfall, temperature, humidity, and
  soil_moisture are valid baseline forecasting targets — elevation_dem
  and population are static rasters (not time series), and
  flood_events_extent is a sparse event label reserved for the future
  hazard-labeling phase, not this regression baseline. See
  docs/ML_BASELINE.md.
- Baseline ML validation (Phase 4): chronological (time-ordered)
  train/val/test splitting only, never random — climate time series are
  autocorrelated, so a random split would leak adjacent-day information
  across the split boundary. Model metrics (MAE/RMSE) are always
  reported alongside a naive-persistence baseline (predict t = value at
  t-1) computed on the same test split, so accuracy claims have an
  honest reference point rather than standing alone.
- Baseline ML model implementation (Phase 4): XGBoost's native Booster
  API (`xgb.DMatrix`/`xgb.train`), not the scikit-learn wrapper —
  `xgboost.XGBRegressor` requires scikit-learn to be installed, and
  scikit-learn is not an approved project dependency (see
  docs/ARCHITECTURE.md's technology table). `xgboost` was added as the
  only new Phase 4 dependency.
- Phase 4 does not write into the Digital Twin state engine
  (`predicted` state type) — no real model has been trained (no real
  data exists to train on), and writing a synthetic/test prediction into
  the real `greater_mumbai_aoi` state would violate the same
  no-fabricated-values rule `TwinState.upsert_state` already enforces
  for `observed` data. Deferred until a real trained model exists.
- NetCDF/reanalysis AOI clipping (Phase 4): for a coarse regular
  lat/lon grid (e.g. ERA5-Land's ~0.1°/~11km) that's large relative to
  the Greater Mumbai AOI, "clipping" means selecting the native grid
  cells whose footprint overlaps the AOI polygon and reducing them to a
  single AOI value via overlap-area-weighted mean
  (`preparation/netcdf_clip.py`) — not inventing a finer grid or
  regridding. Cells missing at a given timestep (e.g. a reanalysis
  product's static land-sea mask marking an ocean point) are excluded
  from that timestep's mean with the remaining weights renormalized,
  rather than treated as zero or interpolated. This is the reusable
  pattern for any future NetCDF source (rainfall reanalysis, etc.),
  distinct from `preparation/raster_clip.py`'s rasterio-based
  crop-to-boundary approach for single/multi-band GeoTIFF rasters
  (DEM, population).
- ERA5-Land's t2m, originally requested only as a cross-check input for
  deriving humidity, is also published as the real `temperature` daily
  time series (Phase 4) — this is not a new dataset acquisition (no
  additional external request was made) and docs/DATA_SOURCES.md
  already named ERA5-Land as a viable fallback source for temperature,
  independent of the humidity work. Both `temperature.csv` and
  `humidity.csv` are produced from the same raw file by
  `preparation/pipelines/prepare_era5_land_humidity.py`.
- Real data acquired outside the automated `ingestion/` pipeline (e.g.
  a source manually downloaded via a provider's web form, as with
  ERA5-Land/CDS in Phase 4) is recorded honestly in that source's raw
  `_status.meta.json` sidecar and `config/data_sources/*.yaml`
  (`status: in-use`, `details` noting manual acquisition) rather than
  left showing a stale `blocked`/`access-pending` status once a real
  file exists next to it. The automated provider module
  (`ingestion/providers/era5_land_humidity.py`) is left unchanged as a
  still-genuine gap — having real data and having automated
  re-acquisition are tracked as separate facts, neither overstated by
  the other.
- **Rainfall training requires a wet-day-validated chronological split,
  not just `MIN_OBSERVATIONS`.** Rainfall in Greater Mumbai is a
  zero-inflated, monsoon-driven process: 63.4% of real 2024 days were
  dry, the median is 0.0mm, and the wet-day mean is 23.4mm. Two
  consequences make a row-count threshold insufficient on its own.
  (1) A window dominated by dry days makes MAE/RMSE meaningless — a
  constant "0.0mm" predictor scores near-perfectly and any model ties
  it, so the metric measures the ability to emit zero rather than
  forecasting skill. (2) Chronological splitting (required, see
  ml/split.py) places the test window at the END of the record, and
  Mumbai's year ends dry — a calendar-aligned split of a single year
  puts the test window in November–December, which had **zero** wet
  days in real 2024. `ml/rainfall_profile.py` therefore gates rainfall
  training on each split containing real rain events, and
  `ml.pipeline.run()` blocks rather than training. `MIN_OBSERVATIONS`
  was NOT changed — this is an additional, stricter gate, not a
  replacement, and it applies only to rainfall (temperature/humidity
  have no wet-day concept).
- **A rainfall baseline needs at least two years of common data**, not
  one. Verified empirically rather than assumed: no train/val split
  fraction of 2024 alone satisfies both windows — pushing the test
  window early enough to capture monsoon strips monsoon out of training
  (train wet-days fall 101 → 30), while keeping training rich leaves
  the test window with 0 wet days. The single monsoon cycle cannot be
  in both. Two years is the minimum depth where training contains one
  complete monsoon and the test window contains a genuinely rainy
  period. Independently, with one year each calendar date occurs
  exactly once, so the `month`/`day_of_year` features are perfectly
  confounded with that single realization — the model cannot separate
  "what July looks like" from "what July 2024 happened to do."
