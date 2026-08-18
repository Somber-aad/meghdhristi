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

## 2026-08-13 — Phase 4: Baseline ML (PARTIAL / BLOCKED ON DATA)

- Inspected Phase 1–3 outputs directly (`data/raw/`, `data/processed/`)
  before writing any code: confirmed the only real prepared data is the
  static Mumbai boundary + digital-twin SQLite state — zero time-series
  files exist for any of the 7 approved variables. Matches
  docs/DATA_SOURCES.md and docs/DATA_QUALITY_REPORT.md exactly; no new
  data was acquired (out of scope for this phase per project
  instructions).
- Built `ml/` package: `dataset.py` (dataset contract — one prepared
  daily-CSV shape per variable, validated via
  `preparation/quality.py`'s existing missing-value/duplicate-timestamp
  checks, reused rather than duplicated), `features.py` (lag + calendar
  feature framing, explicit T+1 target), `split.py` (chronological
  train/val/test split, rejects unsorted input), `train.py` (XGBoost
  native Booster API — deliberately not the scikit-learn wrapper, to
  avoid a new scikit-learn dependency), `evaluate.py` (MAE/RMSE +
  mandatory naive-persistence-baseline comparison), `persistence.py`
  (model + metadata artifact saving, reusing
  `ingestion.metadata.write_metadata`), `pipeline.py` (orchestrator:
  returns `unsupported`/`blocked`/`trained` status, never fabricates a
  `trained` result), `cli.py`. Full reference: docs/ML_BASELINE.md.
- Restricted baseline forecasting targets to the 4 genuinely
  time-varying approved variables (rainfall, temperature, humidity,
  soil_moisture) — excluded elevation_dem/population (static rasters)
  and flood_events_extent (sparse event label, reserved for the future
  hazard-labeling phase).
- Ran `python -m ml.cli status` live: confirmed all 4 candidate
  variables report `blocked` with the specific missing-file reason —
  the honest current state, not forced into "trained."
- Proved the full pipeline mechanics end-to-end (load -> feature framing
  -> chronological split -> XGBoost train -> evaluate -> persist)
  against synthetic fixtures only (`ml/tests/synthetic_fixtures.py`,
  clearly labeled, mirrors `digital_twin/testing.py`'s convention) —
  produces a real model artifact + metadata sidecar in a temp directory,
  never touching `data/processed/timeseries/` or `data/processed/
  models/`.
- Added 33 new tests (ml) on top of the existing 47 — **80 total, all
  passing**. Ran the complete suite via `python -m unittest discover`;
  no regressions in Phase 1–3 tests.
- New dependency: `xgboost` (already the planned baseline model, just
  not previously installed; installs cleanly, no scikit-learn needed
  since the native Booster API was used).
- Did not write into the Digital Twin state engine (`predicted` state
  type) — no real model exists to write a real prediction from; doing
  so with synthetic output would violate the same no-fabricated-values
  rule already enforced for `observed` data.
- **Status: PARTIAL / BLOCKED ON DATA** — the baseline pipeline itself
  is complete and tested; actual training is blocked purely by data
  availability, unchanged since Phase 1.
- **Next phase:** Phase 5 — Advanced ML is, per docs/ML_NOTES.md,
  intended to start only after baseline results exist — so it is
  equally blocked until Phase 4's data blocker clears.

## 2026-08-13 — Phase 4 (continued): first real ERA5-Land data integrated

- Inspected the real raw file directly before assuming anything about
  it (`data/raw/era5_land_humidity/69d49922e7c7f54182b2a5362a2edf12.nc`,
  manually acquired via the CDS web form): 744 hourly timestamps (Jan
  2024, 31 days, no gaps/duplicates), native 0.1° (~11km) regular
  lat/lon grid (5 lat x 4 lon, matching the requested N19.3/S18.9/
  W72.7/E73.0 bbox exactly), variables `t2m`/`d2m` in Kelvin, genuine
  ECMWF/CF-1.7 provenance attrs. Found exactly half the 20 grid cells
  permanently NaN — ERA5-Land's static land-sea mask (ocean points),
  not a data-quality defect; confirmed static across all 744 timesteps
  before deciding how to handle it.
- Installed `xarray` + `netCDF4` (genuinely required to read the file;
  no scikit-learn or other unneeded stack added).
- Built `preparation/netcdf_clip.py` (new, reusable for future NetCDF
  sources): clips a NetCDF cube to the canonical Greater Mumbai AOI by
  identifying which native grid cells geometrically overlap the AOI
  polygon and reducing them via overlap-area-weighted mean — preserves
  the source grid, invents no new ML grid (per docs/DECISIONS.md).
  Cells missing at a timestep are excluded and remaining weights
  renormalized, not treated as zero. Of 12 cells geometrically
  overlapping the AOI, 4 are ERA5-Land's ocean-masked cells (correctly
  excluded); the remaining 8 land cells give real coverage of the AOI.
- Built `preparation/pipelines/prepare_era5_land_humidity.py` (new,
  registered in `preparation/cli.py`): validates (variables present,
  units, no duplicate/gapped timestamps, valid coordinates) and returns
  `blocked`/`pending` status on any failure — mirrors
  `prepare_boundary.py`'s convention, never raises for a data-quality
  issue. Clips, converts K→degC, aggregates hourly→daily (mean, reusing
  `preparation/temporal.align_to_daily`), and derives daily RH via the
  already-Phase-2-tested Magnus-Tetens formula
  (`preparation/units.relative_humidity_from_dewpoint`).
- Ran it against the real file: produced
  `data/processed/timeseries/temperature.csv` (22.4–27.6°C) and
  `.../humidity.csv` (40.3–74.4% RH), 31 days each — physically
  plausible for Mumbai's January dry season. Full provenance metadata
  sidecars via the existing `ingestion.metadata.write_metadata`
  convention.
- Verified against the real `ml/` dataset contract, not assumed:
  `python -m ml.cli status` now reports `temperature`/`humidity` as
  `blocked` with a *new*, more precise reason — "only 31 observations,
  need 60" — rather than the old "file not found." `python -m ml.cli
  train temperature` correctly reports `blocked`, confirming the
  pipeline still refuses to fabricate a `trained` result. Did not train
  a real model, per this task's explicit scope boundary.
- Also published `temperature.csv` as a real dataset (not just an
  intermediate for humidity) — ERA5-Land t2m was already fetched for
  the humidity request, and docs/DATA_SOURCES.md already named
  ERA5-Land as a viable temperature fallback independent of this work;
  no new acquisition was made to get it. See docs/DECISIONS.md.
- Corrected the stale raw-data status records that predated this real
  acquisition: `data/raw/era5_land_humidity/_status.meta.json` and
  `config/data_sources/era5_land_humidity.yaml` now say `in-use` with
  the real file's actual properties, explicitly noting the automated
  `ingestion/providers/era5_land_humidity.py` acquisition path is
  unchanged (still an unimplemented stub) — having real data and having
  automation are tracked as separate, independently honest facts.
- Added 19 new tests (`preparation/tests/test_netcdf_clip.py`: cell
  overlap/weighting/missing-cell-exclusion math on synthetic grids;
  `test_prepare_era5_land_humidity.py`: pipeline validation-failure
  paths and an end-to-end run against a small synthetic NetCDF fixture
  with hand-verifiable expected output) — **99 total, all passing**, no
  regressions. Real data was never copied into tests.
- **Status: PARTIAL / BLOCKED ON DATA VOLUME** — temperature/humidity
  moved from "no data" to "real data, not enough of it yet" (31 vs. 60
  days); rainfall/soil_moisture unchanged. No real model trained yet,
  per this task's scope.
- **Next:** more ERA5-Land months (temperature/humidity) or a real
  rainfall dataset, then the first genuinely trainable ML dataset and
  first real XGBoost training run.

## 2026-08-14 — Phase 4 (continued): three-month ERA5-Land dataset, ML observation requirement satisfied

- User manually acquired real February and March 2024 ERA5-Land raw
  files. Per-file project-side metadata JSON (`era5_land_2024_0{1,2,3}.json`,
  split into `source_file_metadata` read directly from each NetCDF vs.
  `project_metadata` drawn from existing docs, no invented CDS request
  IDs) was created for all three raw files. Inspection found the Feb/Mar
  files' actual verified content (via `valid_time`) didn't match their
  filenames — flagged explicitly in the JSON rather than silently
  assumed or corrected. The user later renamed the files so filenames
  match content; the two affected JSONs were updated to match (their
  `filename_content_match` flipped from `false` to `true`), with the
  original mismatch kept in each `provenance_notes` as history rather
  than deleted.
- Verified all three real files directly (not assumed): Jan
  744h/31d, Feb 696h/29d (2024 leap year), Mar 744h/31d — zero gaps or
  duplicate timestamps within any month, and the three months
  concatenate with exactly a 1-hour step at each boundary (no gap, no
  overlap) — 2184 combined hourly observations, 91 combined days.
- Extended `preparation/pipelines/prepare_era5_land_humidity.py` with
  `run_multi_month()` (single-month `run()` untouched, refactored to
  share `_load_and_clip()`/`_finalize_and_write()` internals with zero
  behavior change — all 8 pre-existing tests still pass unmodified):
  validates each file independently, orders them by each file's own
  verified first timestamp (never trusting filename or argument order),
  and blocks the whole run on any per-file validation failure, duplicate
  timestamp, or hourly gap across month boundaries — never silently
  splices a broken series. Also fixed `RAW_PATH`, which still pointed at
  the pre-rename hash filename despite the user believing it had been
  updated — now correctly `era5_land_2024_01.nc`.
- Extended `preparation/cli.py`'s pipeline registry to accept an
  optional `(module, function)` tuple (previously always called
  `.run()`), so `era5_land_humidity_combined` cleanly reuses the same
  module's `run_multi_month()` without a redesign.
- Ran the real combined pipeline: `data/processed/timeseries/
  temperature.csv` and `.../humidity.csv` now hold **91 real daily
  rows** (2024-01-01 to 2024-03-31), temperature 22.4–29.1°C, humidity
  36.7–78.8% RH — both physically plausible for Mumbai's Jan–Mar dry
  season.
- Checked the real `ml/` dataset contract, not assumed: `python -m
  ml.cli status` now reports `temperature`/`humidity` as **`ready`**
  (91 ≥ `MIN_OBSERVATIONS`=60, not lowered). Did not train a model —
  explicitly out of scope for this task. `rainfall`/`soil_moisture`
  unchanged, still `blocked` on file existence.
- Updated 2 pre-existing `ml/tests` that had hardcoded the old "all 4
  variables blocked" state as a state-tracking assertion — that state
  genuinely changed, so the assertions were wrong, not the code. Caught
  a real side effect while doing this: the *old* version of one test
  called `ml.pipeline.run("temperature")` against the real default
  path, which — now that real data satisfies the threshold — actually
  trained and persisted a real model artifact into `data/processed/
  models/temperature/` as an unintended side effect of running the test
  suite. Rewrote both tests to check `ml.pipeline.report_status()`
  instead (read-only, no training triggered), and deleted the two
  accidental artifact directories so the project's real state stays
  exactly what this task intentionally did (validate + process, not
  train).
- Added 15 new tests for `run_multi_month()` (out-of-order file
  ordering, gap detection, overlap/duplicate detection, per-file
  validation failure reporting with filename, missing-boundary
  handling, end-to-end value correctness) on top of the existing 19 —
  **107 total across the whole project, all passing**.
- **Status: PARTIAL** — temperature/humidity are now genuinely
  trainable on real data; rainfall/soil_moisture remain blocked on data
  existence, and rainfall specifically is what the project's actual
  flood-risk pathway needs.
- **Next:** either train the first real (non-flood) XGBoost baseline on
  temperature/humidity, or acquire real rainfall data — both explicitly
  deferred, not started this task.

## 2026-08-14 — IMD `.GRD` format inspection and confirmation

- Manually acquired real IMD file `Maxtemp_MaxT_2024.GRD` (Yearly
  Gridded Maximum Temperature 1.0x1.0deg) inspected read-only, no
  processing/renaming/moving. Determined format from file evidence
  alone before touching any documentation: exact byte-count arithmetic
  (1,406,904 bytes / 4 = 351,726 floats / 366 days = exactly 961 =
  31x31, zero remainder) plus little-endian float32 decoding producing
  a physically sane repeated sentinel (99.9) and Mumbai-area values
  matching real climatology (monthly-mean seasonal cycle: ~30°C Jan,
  peak ~35.7°C Apr/May, dip ~29.6°C Jul monsoon) — big-endian decoding
  of the same bytes is physically nonsensical, ruling out ambiguity.
  Verified latitude/longitude axis identity and direction via
  geographic gradient checks (missing-fraction and temperature pattern
  by row/column) rather than assuming from the task description.
- Confirmed all remaining points against IMD's official product page
  (imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html) via WebSearch/WebFetch,
  matching the independent file-based findings exactly: unit Celsius,
  UNDEF=99.9, FORM='UNFORMATTED'/ACCESS='DIRECT' (direct-access, no
  Fortran record markers — consistent with the exact size match found),
  366 days for leap years, and "record 1 = January 1st" stated
  explicitly.
- No processing, parsing pipeline, or documentation changes were made
  in this inspection step — deliberately separate from the integration
  step below.

## 2026-08-14 — Phase 4 (continued): real IMD maximum-temperature integration

- Added `config/data_sources/imd_max_temperature.yaml` (`status:
  in-use`) — distinct source_id from Phase 1's generic, still-pending
  `imd_temperature.yaml`, since MaxT specifically is now verified and
  real. Notes explicitly warn never to describe this as mean/average
  temperature.
- Built `preparation/imd_grd.py` (new, generic): reads any verified
  `(n_days, n_lat, n_lon)` little-endian-float32 `.GRD` layout with no
  header/record markers, raises (never silently reshapes) on a file
  size mismatch, converts the missing sentinel to NaN. Deliberately
  generic — reusable for other IMD `.GRD` products (MinT, rainfall)
  once their own dimensions are independently verified the same way,
  not just assumed from this file's numbers.
- Built `preparation/pipelines/prepare_imd_max_temperature.py` (new,
  registered in `preparation/cli.py` as `imd_max_temperature`):
  validates file size against the verified 366×31×31 layout, selects
  the single native 1° grid cell with greatest overlap with the
  Greater Mumbai AOI by reusing `preparation.netcdf_clip.
  cell_overlap_weights` (no blending across cells, no interpolation to
  a finer grid — verified programmatically that this resolves to
  19.5N/72.5E, matching the task's stated verification, rather than
  hardcoding that coordinate), and blocks the run (writes nothing) if
  the selected cell has any missing day.
- Ran the real pipeline: `data/processed/timeseries/
  maximum_temperature.csv` — **366 real daily rows**, 2024-01-01 to
  2024-12-31, no gaps/duplicates, 27.2–37.6°C (physically plausible
  year-round for Mumbai), zero remaining 99.9 sentinels. Metadata
  sidecar explicitly labels the variable `maximum_temperature`, states
  it is NOT mean temperature and NOT ERA5-Land's series, and records
  that the AOI covers only ~3.7% of the selected cell's area (an
  honest limitation of the native 1° resolution, not hidden).
- Confirmed ERA5-Land's `temperature.csv`/`humidity.csv` were not
  touched — still 91 rows, Jan–Mar 2024, unchanged.
- Added 11 new tests (`preparation/tests/test_imd_grd.py`,
  `test_prepare_imd_max_temperature.py`), synthetic binary fixtures
  only (never the real .GRD file) — covering binary parsing, explicit
  little-endian byte decoding, missing-value conversion, wrong-size
  rejection, AOI cell selection/indexing, 366-day leap-year handling,
  and end-to-end output correctness. **118 total across the whole
  project, all passing.**
- Deliberately did NOT add `maximum_temperature` to `ml.dataset.
  FORECASTABLE_VARIABLES` or otherwise touch `ml/` — the file is ready
  at the canonical `data/processed/timeseries/` path, but deciding how
  it should relate to the existing `temperature` ML target (replace,
  supplement, or stay separate) is a deliberate future decision, out of
  scope for this task.
- **Status:** IMD MaxT is now the MVP's primary temperature source
  (real, full year, 366 days); ERA5-Land 2m temperature remains the
  secondary/reanalysis reference (real, 91 days, untouched). Neither
  is yet consumed by `ml/`. Rainfall/soil_moisture unchanged, still
  fully blocked.
- **Next:** decide how `maximum_temperature` relates to the `ml/`
  dataset contract, or continue toward real rainfall acquisition —
  both explicitly deferred, not started this task.

## 2026-08-14 — IMD RF25 rainfall NetCDF inspection

- Manually acquired real IMD file `RF25_ind2024_rfp25.nc` ("High
  Spatial Resolution (0.25x0.25 degree) ... Daily Gridded Rainfall Data
  Set over India," Pai et al. 2014) inspected read-only — no
  processing, no `rainfall.csv`, no pipeline/ML changes, per an
  explicit "STOP after inspection" instruction.
- Confirmed from the file's own attributes (no external lookup needed,
  unlike MaxT's headerless `.GRD`): CF-1.0 NetCDF-3 Classic, RAINFALL
  variable, `units="mm"`, `missing_value`/`_FillValue=-999.0` both
  present, 135x129 grid, 366 daily records 2024-01-01 to 2024-12-31, no
  gaps/duplicates. Cross-checked grid dimensions/bounds/units/record
  count independently against IMD's official product page
  (imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html) — full
  agreement.
- Computed Greater Mumbai's 4 native-0.25deg overlapping cells via the
  existing `preparation.netcdf_clip.cell_overlap_weights` (reused,
  unmodified) — no single cell dominates (weights 0.14-0.19), unlike
  MaxT's 1deg grid; all 4 cells verified to have zero missing days.
- Noted as a genuine, unresolved (not invented) uncertainty: the exact
  daily-accumulation window (e.g. IST 08:30-08:30) isn't stated in
  either the file or the official page — supported as genuine daily
  totals only by indirect evidence (366 distinct days, physically
  sane monsoon-season totals, the Pai et al. 2014 citation).
- No files created/modified; report delivered as a conversational
  summary only, per the task's explicit inspection-only scope.

## 2026-08-14 — Phase 4 (continued): real IMD rainfall integration + common multi-source daily dataset

- Built `preparation/pipelines/prepare_imd_rainfall.py` (new,
  registered in `preparation/cli.py` as `imd_rainfall`): unlike MaxT's
  single-cell selection, blends the AOI-overlapping native 0.25deg
  cells via `preparation.netcdf_clip.aoi_weighted_mean` (the same
  overlap-weighted approach already used for ERA5-Land) since a
  0.25deg cell is comparable in scale to the AOI rather than far
  coarser. Explicitly verifies (via `cell_validity`) that every
  AOI-overlapping cell has zero missing days before aggregating, and
  blocks the run rather than renormalizing around any gap. The
  -999.0 sentinel needs no manual conversion — the source file's own
  `missing_value`/`_FillValue` attributes make xarray decode it to NaN
  automatically on open.
- Ran the real pipeline: `data/processed/timeseries/rainfall.csv` —
  **366 real daily rows**, 2024-01-01 to 2024-12-31, no gaps/
  duplicates/missing, 4 AOI cells used, values physically plausible
  (near-zero across Mumbai's real Jan-Mar dry season, consistent with
  known monsoon seasonality later in the year). Updated
  `config/data_sources/imd_rainfall.yaml` from `access-pending` to
  `in-use` (the original automated-acquisition blockers are preserved
  in the notes, not erased — only the manually-acquired file's status
  changed).
- Built `preparation/pipelines/build_mumbai_climate_daily.py` (new,
  registered as `mumbai_climate_daily_q1`): inner-joins the three
  already AOI-collapsed daily series (rainfall/maximum_temperature/
  humidity) on their real common dates — no shared spatial grid
  invented, no forward-fill/interpolation to manufacture overlap. Ran
  it: `data/processed/timeseries/mumbai_climate_daily_2024_q1.csv` —
  **91 rows**, 2024-01-01 to 2024-03-31 (the genuine date intersection,
  currently equal to humidity's Jan-Mar-only coverage since rainfall
  and maximum_temperature each already have the full real year), zero
  NaNs, rainfall/humidity/temperature all pass their physical-range
  checks.
- **Caught and fixed a real accidental-training near-miss**: adding
  rainfall's real 366-day series made `ml.dataset.load_variable_
  timeseries("rainfall")` newly succeed (≥ `MIN_OBSERVATIONS=60`),
  which meant the pre-existing test `test_rainfall_and_soil_moisture_
  report_blocked_not_trained` (which called `ml.pipeline.run("rainfall")`
  expecting a `blocked` result) instead **actually trained and
  persisted a real XGBoost model** to `data/processed/models/rainfall/`
  as a side effect of running `python -m unittest discover` — exactly
  the same class of bug caught once before for temperature/humidity.
  Deleted the accidental artifact immediately and rewrote the affected
  `ml/tests` (`test_dataset.py`, `test_pipeline.py`) to check rainfall's
  new `ready` status via the read-only `ml.pipeline.report_status()`
  instead of `run()`, matching the precedent already established for
  temperature/humidity. No model was trained/kept as part of this task.
- Added 17 new tests (`preparation/tests/test_prepare_imd_rainfall.py`,
  `test_build_mumbai_climate_daily.py`), synthetic fixtures only —
  covering NetCDF loading, -999 sentinel decoding, AOI-weighted
  two-cell aggregation math, missing-value/negative-value/duplicate/gap
  rejection, and multi-source date-alignment (differing coverage,
  gaps, out-of-range values). **135 total across the whole project, all
  passing.**
- Verified via `python -m ml.cli status` (read-only): `rainfall`,
  `temperature`, and `humidity` all report `ready`; `soil_moisture`
  remains `blocked`. No training was performed.
- **Status:** rainfall — the MVP's primary flood-pathway variable — is
  now real and ML-contract-ready alongside temperature/humidity. A
  common Q1-2024 multi-source feature table exists but isn't yet wired
  into `ml/`. soil_moisture remains the only fully-blocked forecastable
  variable.
- **Next:** train the first real baseline (rainfall, temperature, or
  humidity), decide how `maximum_temperature`/the common dataset relate
  to the `ml/` contract, or extend humidity's coverage beyond Q1 to
  widen the common dataset — all explicitly deferred, not started this
  task.

## 2026-08-14 — ML training safety fix + historical expansion architecture

**Training safety (the real bug).** Root cause: `ml.pipeline.run()`
defaulted `path` to the real prepared time series and `models_dir` to
the real artifact directory, so an under-specified call was
indistinguishable from a deliberate production run. A test asserting
`run("rainfall")` returned `blocked` therefore *trained and persisted a
real XGBoost model* as soon as real rainfall data existed at the default
path — the second occurrence of the same failure (temperature/humidity
was the first). The earlier fix had only patched the two known call
sites; the defaults that made it possible were left in place, so the
next real dataset re-armed it. This time the defaults themselves went:

- `run()` now requires explicit `path` + `models_dir`, or an explicit
  `allow_real_data=True`. Anything else returns `{"status": "refused"}`
  and trains nothing. Verified: `run("rainfall")` bare now refuses.
- `python -m ml.cli train` is the **only** caller passing
  `allow_real_data=True`. Status checks, tests, and `preparation/`
  commands cannot train a production model even by mistake. The real
  pipeline is unchanged for its intended use — `ml.cli train` still
  works exactly as before, and `MIN_OBSERVATIONS` was not touched.
- `report_status()` gained an overridable `base_dir`; still read-only.
- Removed the tests that asserted *which real files currently exist*,
  replacing them with synthetic-directory equivalents testing the same
  logic. Those tests required a hand-edit every time real data landed,
  and such an edit is precisely what armed the bug both times. ML tests
  now read no real project data at all.
- Added an automatic backstop: `test_pipeline.py` snapshots the real
  artifact directory in `setUp` and asserts in `tearDown` that no test
  added to it — covering every test in the class including future ones.
  Would have caught the original bug unprompted.
- Removed the leftover empty `data/processed/models/` directory (residue
  of the accidental run). Confirmed `.gitignore:25` (`data/processed/*`)
  covers model artifacts via `git check-ignore`. After a full suite run
  the directory does not exist.

**Historical expansion architecture.** Audited existing components
before writing anything. Already present and reused unchanged:
chronological concatenation ordered by verified timestamps, duplicate
detection, hourly gap detection, per-file AOI clipping, common-date
intersection, and three independent native-resolution pipelines. Two
genuine gaps closed:

- `discover_raw_files()` replaces the hardcoded 3-file
  `DEFAULT_RAW_PATHS` (which needed a code edit per acquired month).
  Globs `era5_land_*.nc`, correctly ignoring `.json` sidecars and the
  IMD products sharing the raw directory. Filenames locate candidates
  only — period and ordering still come from each file's own verified
  timestamps, per the earlier real filename/content mismatch.
- `missing_months()` names absent calendar months explicitly
  (`["2024-02"]`) instead of surfacing an opaque hour-count mismatch
  that would be undiagnosable at ~120 months. Reports gaps within the
  observed span only — inventing an expected start would fabricate a
  requirement the data can't support. Absence is reported, never filled.
- `preparation/temporal.contiguous_periods()` (new, generic): collapses
  dates into ranges so the common builder reports discarded coverage as
  `[["2024-04-01","2024-12-31"]]` rather than 275 rows. Every blocked
  result now carries the per-variable coverage report, and the limiting
  variable is computed (`relative_humidity_pct`) rather than assumed.
- Also recorded each raw file's metadata sidecar association by exact
  stem, and which raw files lack one.
- **Verified behavior-preserving**: re-running the real combined
  pipeline produced byte-identical `temperature.csv`/`humidity.csv`
  (md5-verified). AOI weighting, daily aggregation, and RH-as-final-
  variable unchanged; dewpoint remains an intermediate only.

**Acquisition plan (documented, nothing downloaded).** Confirmed the
project has **no documented historical target period** — `PS_REFERENCE.md`
says only "historical and real-time national datasets" — so the ~10-year
figure is recorded as an open proposal, not assumed as decided. Key
honest finding: expanding humidity alone cannot lengthen the common
table beyond what rainfall/MaxT also cover, so ~120 months of *common*
data needs 117 more ERA5-Land months **plus** 9 more years each of RF25
and MaxT. Source availability is not the constraint (all three reach
back decades); acquisition effort is, and ERA5-Land dominates it because
CDS is per-month and its `cdsapi` provider is still a stub —
implementing it needs no new service or key (`CDS_API_KEY` already
configured). Fixed stale `era5_land_humidity.yaml` notes that still
claimed "one month / 31 observations".

- 17 new tests (discovery incl. sibling-file exclusion, sidecar
  association, missing-month detection across year boundaries and leap
  February, absent-month blocking, leap-day preservation across the
  Feb→Mar boundary, contiguous-period collapsing, coverage reporting on
  both success and blocked paths, and the refusal guards) — **152 total,
  all passing.**
- **Status:** no model trained, no data acquired, `MIN_OBSERVATIONS`
  unchanged, no spatial downscaling, no architecture redesign.
- **Next:** decide the historical target period, implement the `cdsapi`
  provider, or train the first real baseline — all deferred.

## 2026-08-14 — First rainfall baseline: DATA BLOCKED (measured, enforced, not trained)

Objective was the first legitimate real XGBoost rainfall experiment.
The honest outcome is that the data cannot support one yet — established
by measurement before any training was attempted.

**Rainfall distribution (real, `rainfall.csv`).** Full 2024: 366 days,
**63.4% dry**, median 0.0mm, mean 8.57mm, wet-day mean 23.4mm, max
134.1mm, total 3135mm; q90=24.6, q99=108.0. Strongly zero-inflated and
right-skewed. Monthly totals confirm a textbook monsoon: Jan–May ≈16mm
combined, Jun 479, **Jul 1534**, Aug 459, Sep 529, Oct 118, Nov–Dec 0.0.

**Why the 91-day common window is unusable.** It holds **2 wet days out
of 91**, 0.7mm for the quarter, max 0.36mm (a trace). Its chronological
val and test windows contain **zero** wet days. A constant 0.0mm
predictor would score near-perfect MAE — the metric would measure
nothing.

**Why a full year is also insufficient** (the less obvious finding).
Rainfall already has all 366 real 2024 days and the year is wet. But
chronological splitting places test at the END of the record, and
Mumbai's year ends dry: the default 70/15/15 split gives test =
2024-11-06 → 12-31 with **0 wet days**. Swept the split fractions
rather than assuming — none work: moving test earlier to catch monsoon
strips it from training (train wet-days 101 → 30); keeping training rich
leaves test dry. Closest candidate (train_frac=0.6) still fails at 18
test wet-days. **One monsoon cycle cannot be in both train and test.**

**Minimum determined: 24 months (2023-01-01 → 2024-12-31)** — first
depth where training holds a complete monsoon (2023) and the test window
holds real rain (2024-09-12 → 12-31: 34 wet days, 517mm). Independently,
one year makes `month`/`day_of_year` perfectly confounded with a single
realization. Recorded in DECISIONS.md as durable.

**Built (read-only analysis + enforcement):**
- `ml/rainfall_profile.py` — `rainfall_distribution()` (reports zero
  mass and positive tail separately, since a combined mean/median hides
  both), `monthly_rainfall_summary()`, and
  `assess_training_readiness()`, which applies the same split
  proportions `ml/split.py` would and checks each window for real rain.
  Thresholds documented with reasoning, not arbitrary: wet day >0.1mm
  (trace cutoff), ≥20 wet days in test, ≥60 in train.
- `ml.pipeline.run()` gates rainfall on that assessment — **enforced,
  not advisory**. Verified live: `python -m ml.cli train rainfall` (the
  explicit real-training command) returned `blocked` with the measured
  reason and created **zero** artifacts. `MIN_OBSERVATIONS` unchanged;
  the gate is additional, rainfall-only.
- `python -m ml.cli rainfall-profile` — read-only, trains/writes nothing.
- Baseline **specified in advance** in ML_BASELINE.md: target
  `rainfall(t+1)` in raw mm (log1p documented as the first thing to try
  if residuals are dominated by extremes — not a silent default, and raw
  mm keeps metrics comparable with the naive baseline in a physical
  unit); features = rainfall `lag_1..lag_7` plus `day_of_year`/`month`
  derived from the known forecast date; naive persistence baseline
  `ŷ(t+1)=rainfall(t)`; chronological split. Humidity/MaxT deliberately
  excluded as features for now — they overlap rainfall for only 91 days,
  so adding them would shrink the record to exactly the unusable window.

**Acquisition required (nothing downloaded):** ERA5-Land humidity ×21
months (2023-01…12, 2024-04…12), IMD RF25 ×1 year (2023), IMD MaxT ×1
year (2023) = **23 files**. Materially less than the ~120 months
previously floated, which this analysis does not support as a
prerequisite.

- 17 new tests: distribution (zero/positive separation, trace handling,
  all-dry, empty), monthly summary, readiness (dry-test-window rejection
  with a rich training window, two-monsoon acceptance, all-dry, too
  short, split ordering/coverage), the pipeline gate (blocks a seasonal
  year, does NOT block a well-distributed series, does not leak into
  non-rainfall variables), and an explicit **future-leakage** test —
  perturbing a value at date D leaves every feature row dated ≤ D
  byte-identical, with a sanity check that later rows *do* change so the
  assertion isn't vacuous. **169 total, all passing; zero real model
  artifacts created by the suite** (`data/processed/models/` does not
  exist).
- **Status:** no model trained, no data acquired, no thresholds lowered,
  no architecture redesigned. A justified DATA BLOCKED was preferred to
  a misleading model.
- **Next:** acquire the 23 files (manual, per the established process),
  then re-run `rainfall-profile` to confirm readiness before training.

## 2026-08-14 — Phase 4: historical acquisition layer (23 files acquired)

- Built `ingestion/historical.py`: a date-range-driven, resumable
  acquisition engine (`--start YYYY-MM --end YYYY-MM`), bounded
  concurrency (`CDS_CONCURRENCY`, default 3), bounded retries with
  backoff, atomic temp→final installs, and VALID/MISSING/INVALID
  discovery that opens and validates every candidate file rather than
  trusting its name. Widening to 2015–2026 is a date-range change.
- **ERA5-Land/CDS automation implemented** (`build_request`,
  `validate_month_file`, `source_file_metadata`). Dataset id
  `reanalysis-era5-land` and the request field names were read from the
  live CDS catalogue/process schema, not guessed. Credentials read from
  `%USERPROFILE%\.cdsapirc`; a test asserts no key reaches any report or
  sidecar.
- **IMD automation implemented, reversing a documented blocker.** The
  Phase 1 "server unreachable / per-year URL unconfirmed" finding was
  true of the old dev sandbox but not this machine. Inspecting the
  official product pages' raw HTML (not their rendered text) revealed
  plain unauthenticated forms — `RF25.php`/`RF25` and
  `maxtemp.php`/`maxtemp`, each taking a year — confirmed live via
  response headers. Implemented with stdlib `urllib` per DECISIONS.md.
  The original blockers were preserved in the YAML notes as history
  rather than erased.
- **Acquired: 20 ERA5-Land months + 1 demo month + 2 IMD years = the
  full 23-file requirement.** Zero download failures, zero validation
  failures. The 3 pre-existing 2024 months were detected as VALID and
  skipped byte-untouched.
- 59 new tests (ERA5 request/validation, IMD validation, orchestration
  incl. retries, concurrency isolation, resumability, credential
  non-leakage, target-collision) — **228 total, all passing**, none
  contacting the network.

## 2026-08-14 — Phase 4: 2023–2024 ML dataset + leakage-safe feature matrix

- **Verified 2023-04 independently before use** (it had been downloaded
  as a single-month demonstration, not by deliberate request):
  re-derived every check directly from the NetCDF rather than reusing
  the validator that admitted it, then cross-compared against all 23
  other months — identical grid, variables, CF-1.7 conventions and
  10-cell ocean mask, 720 hourly steps with no gaps/duplicates, and
  contiguous to exactly 1 hour with both 2023-03 and 2023-05. VERIFIED.
- **Multi-year preparation** added to both IMD pipelines
  (`run_multi_year()`), mirroring ERA5-Land's existing
  `run_multi_month()`. Both share one `_load_year_series()` with the
  single-year path, so the spatial methodology is provably unchanged —
  all 16 pre-existing IMD tests pass unmodified and MaxT still resolves
  to cell 19.5N/72.5E. Recorded an honest asymmetry: a `.GRD` has no
  embedded dates, so its year comes from the filename, cross-checked
  against file size (365 vs 366 days) — which catches a leap/non-leap
  mislabel but not two same-length years.
- All three variables reprocessed to **731 real daily rows**
  (2023-01-01 → 2024-12-31).
- **`mumbai_climate_daily_2023_2024.csv`** (new builder): reindexes onto
  an explicitly constructed expected calendar instead of inner-joining,
  so a missing source date would remain a visible NaN rather than a
  silently dropped row. Measured: 731 rows, 0 missing values, 0
  duplicates, 0 missing calendar dates, 731/731 complete.
- **`ml/feature_matrix.py`** (new; `ml/features.py` untouched, since that
  is what the training path uses): 23 features — current-day
  observations, lags 1/2/3/7 for all three variables, rainfall trailing
  rolling sum/mean over 3 and 7 days, and calendar features including
  cyclical encoding. Target `target_rainfall_t1(T) = rainfall(T+1)`.
  731 → **723 rows**, 2023-01-08 → 2024-12-30; all 8 removed rows are
  structural (7 warm-up + 1 final target), **0 genuine source gaps**.
- Two conventions established and documented (neither existed before):
  rolling windows are trailing/right-aligned ending at and including T
  with `min_periods == window`; the cyclical annual period is the row's
  own year length (365/366), since a fixed 365 would map 2024-12-31 onto
  day 1's phase.
- **Leakage enforced by test**: perturbing a future value leaves every
  earlier feature row byte-identical, and — more strictly — each `lag_k`
  changes at exactly one row (k days later) and each rolling window at
  exactly `window` rows, with a non-vacuity check. Verified again on the
  final supervised matrix. Gapped or shuffled input calendars are
  refused rather than silently shifted across.
- Independently re-verified from the written CSVs (not the builders'
  return values): target == next-day rainfall for all 723 rows, every
  `rainfall_lag_k(T)` == `rainfall(T-k)`, trailing 3-day sum correct —
  0 mismatches each.
- 49 new tests — **277 total, all passing**. No model trained, no
  `data/processed/models/` created, `MIN_OBSERVATIONS`/readiness gate/
  split policy/hyperparameters/persistence all unmodified.
- **Next:** inspect the feature matrix and decide whether the dataset is
  scientifically suitable for training — explicitly deferred.

## 2026-08-18 — Historical IMD acquisition: rainfall audit (complete, no action) + MaxT 2001–2024 expansion

- **Audited rainfall before touching anything**, per explicit instruction.
  Found the full 2001–2024 RF25 corpus already real and complete: 24
  yearly raw `.nc` files (`data/raw/era5_land_humidity/RF25_ind<year>_rfp25.nc`),
  all validated sizes (leap years correctly larger), and the combined
  `data/processed/timeseries/rainfall_historical/rainfall.csv` at exactly
  8766 rows (2001-01-01 → 2024-12-31, the correct day count for 24 years
  incl. 6 leap years), 0 duplicates/gaps/missing values. **No rainfall
  acquisition was performed** — the existing 2026-08-15 expansion already
  satisfied the full target period. Only gap found: the 2024 raw file's
  metadata sidecar is missing (pre-existing, not created this session);
  left untouched rather than fabricated.
- **IMD MaxT expanded from 2 years (2023–2024) to the full 2001–2024
  corpus** using the existing automated acquisition mechanism
  (`ingestion.historical.run_imd_historical`, the same form-POST download
  already proven for rainfall) — no new source, API, or mechanism
  invented. Sanity-tested on 2001 alone first, then ran the remaining 21
  years (2002–2022) as one batch. Zero download or validation failures;
  rainfall years were correctly skipped as already-valid by the same call
  (both IMD sources share one orchestration path).
- Ran `prepare_imd_max_temperature.run_multi_year()` (already existed,
  unmodified, mirrors the rainfall multi-year pattern): combined all 24
  years into `data/processed/timeseries/maximum_temperature.csv` —
  **8766 rows, 2001-01-01 → 2024-12-31, 0 duplicates**, same single
  native 1° cell (19.5N/72.5E) as before. Unlike rainfall's historical
  expansion (written to a separate `rainfall_historical/` path to protect
  Experiments 1–3's exact input), this overwrote the canonical
  `maximum_temperature.csv` in place — deliberately verified safe first:
  the 2023–2024 subset of the new 8766-row file (731 rows) has the exact
  same value range (26.93–38.57°C) previously documented for the old
  731-row file, confirming the extension only adds history backward and
  altered nothing already in use.
- **Validation performed on every file**: byte-size vs. expected
  leap/non-leap day count (365×31×31 vs 366×31×31), all-NaN rejection,
  and (for the combined output) duplicate/gap/AOI-cell-consistency checks
  — the same `_load_year_series()` path already used for the 2023–2024
  integration, unmodified.
- Full project test suite re-run after both operations: **508 tests, all
  passing**, including `ml/tests` (confirmed read-only — no new files
  under `data/processed/models/`; the existing artifacts there all
  pre-date this session). `python -m ml.cli status` unchanged
  (`maximum_temperature` still not wired into `ml.dataset
  .FORECASTABLE_VARIABLES`, per existing deliberate scope boundary — this
  session did not touch `ml/`).
- **ERA5-Land 8-variable historical acquisition (a separate, concurrently
  running process) was not touched**: no ERA5 provider/acquisition
  function was called, and its batch directories
  (`era5_land_2001_2006/`, `_2006_2010/`, `_2012_2016/`, `_2017_2022/`)
  were independently confirmed unmodified by this session's operations.
- No model training, no backend/frontend/digital_twin changes.
- **Next:** decide whether the 2001–2024 MaxT/rainfall expansion should
  feed a new multi-year common dataset (mirroring
  `mumbai_climate_daily_2023_2024.csv`) or a rainfall-only historical
  baseline (`docs/ML_BASELINE.md` Experiment 4) — not started this
  session.
