# Current State

**Phase: 4 — Baseline ML (PARTIAL / rainfall+temperature+humidity trainable, soil_moisture blocked)**

Marked partial, not complete: the baseline ML pipeline is real, built,
and tested. Three real ERA5-Land months (January–March 2024) have been
acquired, validated, combined chronologically, clipped to Greater
Mumbai, and processed into one continuous 91-day daily temperature/
humidity series — long enough to genuinely satisfy `ml/`'s
`MIN_OBSERVATIONS=60` (91 ≥ 60). A second, distinct real temperature
source — IMD's daily **maximum** temperature (MaxT), the MVP's intended
primary temperature source — has also been acquired, parsed, and
processed into a full real 366-day 2024 series
(`maximum_temperature.csv`), kept fully separate from ERA5-Land's
`temperature.csv`. A real **rainfall** dataset — IMD's RF25 0.25°
gridded daily rainfall, the MVP's primary rainfall source and the
variable the flood-risk pathway actually depends on — has now also been
acquired, inspected, and processed into a full real 366-day 2024 series
(`rainfall.csv`). `python -m ml.cli status` reports `rainfall`,
`temperature`, and `humidity` all as `ready`. A common multi-source
daily feature table aligning all three on their real overlapping dates
(`mumbai_climate_daily_2024_q1.csv`, 91 rows, 2024-01-01 to 2024-03-31 —
currently bounded by humidity's Jan–Mar coverage) has also been
assembled. No model has actually been trained yet — that remains a
deliberate next step, not performed in this phase. soil_moisture is
still fully blocked (no real data at all).

## Established (Phase 4 — ML pipeline)

- `ml/` package: `dataset.py` (dataset contract + validated loader for
  a prepared daily time series per variable), `features.py` (lag +
  calendar feature framing, T+1 target), `split.py` (chronological
  train/val/test split), `train.py` (XGBoost native-Booster trainer),
  `evaluate.py` (MAE/RMSE + naive-persistence-baseline comparison),
  `persistence.py` (model + metadata artifact saving), `pipeline.py`
  (orchestration, returns `blocked`/`unsupported`/`trained` status —
  never fabricates a `trained` result), `cli.py`. Full reference:
  [ML_BASELINE.md](ML_BASELINE.md).
- **Proven against synthetic fixtures** (`ml/tests/`, never real
  project data): the full load -> feature framing -> chronological
  split -> XGBoost train -> evaluate -> persist chain runs end-to-end
  and produces a real model artifact + metadata sidecar.
- New dependency: `xgboost` (already the planned baseline model,
  just not previously installed). No scikit-learn — the native XGBoost
  Booster API was used instead, since scikit-learn isn't an approved
  project dependency.

## Established (Phase 4 — real ERA5-Land integration)

- Three real climate months acquired: ERA5-Land hourly 2m temperature +
  2m dewpoint, January–March 2024, bbox N19.3/S18.9/W72.7/E73.0,
  manually downloaded via the CDS web form into
  `data/raw/era5_land_humidity/` as `era5_land_2024_0{1,2,3}.nc` (native
  0.1° / ~11km grid, CF-1.7 NetCDF). Each verified independently: Jan
  744h/31d, Feb 696h/29d (2024 is a leap year), Mar 744h/31d — no
  gaps/duplicates within any month, and the three months concatenate
  with exactly a 1-hour step at each boundary (no gap, no overlap).
  Sibling `era5_land_2024_0{1,2,3}.json` files record per-file
  source-vs-project-generated provenance (no invented CDS request IDs).
  An earlier filename/content mismatch on the Feb/Mar files (caught and
  documented, not silently fixed) has since been corrected by renaming;
  the JSON metadata was updated to match. Automated `cdsapi` acquisition
  (`ingestion/providers/era5_land_humidity.py`) remains an unimplemented
  stub — all three files were acquired manually, a separate, still-open
  gap.
- `preparation/netcdf_clip.py` (reusable): clips a NetCDF climate cube
  to the canonical Greater Mumbai AOI by overlap-area-weighted mean of
  the native grid cells that intersect the AOI polygon — preserves the
  source grid, invents no new ML grid. Correctly excludes ERA5-Land's
  ocean-masked (NaN) cells per timestep and renormalizes (4 of 12
  geometrically-overlapping cells are sea, per ERA5-Land's static
  land-sea mask, identical across all three months; the remaining 8
  land cells cover the AOI).
- `preparation/pipelines/prepare_era5_land_humidity.py`: `run()`
  processes one month (unchanged behavior); `run_multi_month()` (new)
  combines several months into one continuous hourly AOI series —
  ordering files by each one's own verified first timestamp (never
  trusting filename/argument order), rejecting the whole run if any
  file fails validation or if the combined series has a duplicate
  timestamp or an hourly gap at a month boundary. Both write the same
  canonical `temperature.csv`/`humidity.csv` the `ml/` contract reads.
  `preparation/cli.py` now supports a `(module, function)` registry
  entry so both are reachable: `era5_land_humidity` (single month) and
  `era5_land_humidity_combined` (all three, real behavior used here).
- Real combined output, physically plausible for Mumbai's Jan–Mar dry
  season: `data/processed/timeseries/temperature.csv` (22.4–29.1°C) and
  `.../humidity.csv` (36.7–78.8% RH), **91 rows each** (2024-01-01 to
  2024-03-31, no gaps/duplicates), with provenance metadata listing all
  3 source files and the combination check performed.
- **Verified against the real ml/ dataset contract**: `python -m ml.cli
  status` now reports `temperature`/`humidity` as **`ready`** (91 ≥ the
  60-observation minimum — not lowered to force this). No model was
  trained this phase; that remains a deliberate next step. (Rainfall
  subsequently also reached `ready` — see the rainfall integration
  section below.)
- New dependencies: `xarray`, `netCDF4` (genuinely required to read
  NetCDF files; added to `preparation/requirements.txt`).
- 34 new/updated tests (`preparation/tests/test_netcdf_clip.py`,
  `test_prepare_era5_land_humidity.py` incl. `run_multi_month` coverage;
  2 `ml/tests` updated to reflect the real state change from `blocked`
  to `ready` for temperature/humidity, checked read-only via
  `report_status()` so running the test suite never triggers a real
  training run) — **107 total, all passing**.

## Established (Phase 4 — real IMD maximum-temperature integration)

- Real IMD file: `Maxtemp_MaxT_2024.GRD` (binary, .GRD, manually
  acquired — "Yearly Gridded Maximum Temperature (1.0 x 1.0) data
  Binary File"), independently inspected in a prior step (byte-level
  arithmetic + geographic cross-checks) and confirmed against IMD's
  official product page: little-endian float32, 31×31 grid (7.5–37.5N
  × 67.5–97.5E, ascending, longitude fastest-varying), 366 daily
  records for leap-year 2024 starting January 1, missing sentinel 99.9,
  units °C. This is explicitly **daily maximum temperature** — never
  described as mean/average, and never merged with ERA5-Land's 2m
  temperature.
- `preparation/imd_grd.py` (new, generic): reads any verified
  `(n_days, n_lat, n_lon)` `.GRD` layout, raising rather than guessing
  if the file size doesn't match exactly; converts the missing sentinel
  to NaN. Reusable for other IMD `.GRD` products (MinT, rainfall) once
  their own real files and dimensions are verified the same way.
- `preparation/pipelines/prepare_imd_max_temperature.py` (new):
  validates file size against the verified layout, selects the
  *single* native 1° grid cell with greatest overlap with the Greater
  Mumbai AOI (reusing `preparation.netcdf_clip.cell_overlap_weights` —
  no blending across cells, no interpolation/downscaling to fabricate
  finer spatial detail than the native 1° grid actually has), and
  blocks the run (nothing written) if that cell has any missing day.
  Registered in `preparation/cli.py` as `imd_max_temperature`.
- Real output: `data/processed/timeseries/maximum_temperature.csv` —
  **366 days**, 2024-01-01 to 2024-12-31, no gaps/duplicates, 27.2–37.6°C
  (physically plausible year-round for Mumbai), selected cell 19.5N/
  72.5E (verified via overlap computation, not hardcoded from the task
  description — independently reproduces the same cell). Metadata
  sidecar explicitly labels the variable `maximum_temperature`, notes
  it is NOT mean temperature and NOT ERA5-Land's series, and records
  that the AOI covers only ~3.7% of the selected 1° cell's area (the
  value represents a much broader region than Mumbai city itself).
- New config: `config/data_sources/imd_max_temperature.yaml`
  (`status: in-use`), distinct from Phase 1's generic, still-pending
  `imd_temperature.yaml`.
- ERA5-Land's `temperature.csv`/`humidity.csv` were **not** touched —
  confirmed unchanged (still 91 rows, Jan–Mar 2024).
- 11 new tests (`preparation/tests/test_imd_grd.py`,
  `test_prepare_imd_max_temperature.py`), synthetic binary fixtures
  only — **118 total, all passing**.
- Not yet wired into `ml/`: `ml.dataset.FORECASTABLE_VARIABLES` still
  only lists `rainfall`/`temperature`/`humidity`/`soil_moisture` —
  `maximum_temperature` is a new variable name, deliberately not added
  there this phase (no ML architecture change requested). The file
  exists in the correct canonical location/shape for a future,
  deliberate wiring decision.

## Established (Phase 4 — real IMD rainfall integration)

- Real IMD file: `RF25_ind2024_rfp25.nc` (NetCDF, CF-1.0, NetCDF-3
  Classic, manually acquired — "High Spatial Resolution (0.25x0.25
  degree) Long Period (1901-2024) Daily Gridded Rainfall Data Set over
  India," Pai et al. 2014). Independently inspected (dimensions, units,
  missing-value convention read directly from the file's own
  attributes) and cross-checked against IMD's official product page:
  135x129 grid (6.5-38.5N x 66.5-100.0E), 366 daily records for leap-
  year 2024 starting January 1, `units="mm"`, missing sentinel -999.0
  (both `missing_value` and `_FillValue` attributes present in the file
  itself — a stronger, first-party-verified fact than IMD MaxT's `.GRD`,
  which had no in-file attributes at all). This is explicitly **daily
  accumulated rainfall** — the MVP's primary rainfall source and the
  variable the flood-risk pathway actually depends on; never conflated
  with humidity or temperature.
- `preparation/pipelines/prepare_imd_rainfall.py` (new): unlike IMD
  MaxT's single-cell selection, this pipeline blends the native 0.25deg
  grid cells that overlap the Greater Mumbai AOI via an overlap-area-
  weighted mean (reusing `preparation.netcdf_clip.aoi_weighted_mean`,
  the same approach used for ERA5-Land) — appropriate because a 0.25deg
  cell (~27km) is comparable in scale to the AOI (~22km across) rather
  than far coarser. Blocks the run (nothing written) if any AOI-
  overlapping cell has any missing day, rather than silently
  renormalizing around it. Registered in `preparation/cli.py` as
  `imd_rainfall`.
- Real output: `data/processed/timeseries/rainfall.csv` — **366 days**,
  2024-01-01 to 2024-12-31, no gaps/duplicates/missing values, 4
  AOI-overlapping grid cells used (19.25/72.75, 19.0/73.0, 19.0/72.75,
  19.25/73.0 — no single cell dominates, unlike MaxT), 0-~173mm/day per
  cell, physically plausible dry-season-then-monsoon pattern for
  Mumbai's Jan-Mar dry season (near-zero) through the real 2024
  monsoon. Metadata sidecar records the aggregation method, all 4 cells'
  overlap fractions/completeness, and the official source URL used for
  cross-validation (not embedded file metadata).
- New config: `config/data_sources/imd_rainfall.yaml` updated from
  `access-pending` to `in-use` (original automated-acquisition blockers
  — IMD's server unreachable from the dev sandbox, per-year URL pattern
  unconfirmed — remain true and are preserved in the notes; only the
  manually-acquired file's status changed).
- **Verified against the real ml/ dataset contract**: `python -m ml.cli
  status` now reports `rainfall` as **`ready`** too (366 ≥ 60). No model
  was trained this phase — see the "accidental training" note in
  docs/DEVELOPMENT_LOG.md for a real near-miss this integration
  surfaced (caught and fixed, not shipped).
- 17 new tests (`preparation/tests/test_prepare_imd_rainfall.py`,
  `test_build_mumbai_climate_daily.py`), synthetic fixtures only. 2
  `ml/tests` updated (same read-only `report_status()` pattern already
  used for temperature/humidity) to reflect rainfall's real state
  change from `blocked` to `ready` — **135 total, all passing**.

## Established (Phase 4 — common multi-source daily dataset)

- `preparation/pipelines/build_mumbai_climate_daily.py` (new): aligns
  the three already-processed, already AOI-collapsed daily series
  (rainfall 0.25deg native, maximum_temperature 1.0deg native, humidity
  0.1deg native) on their common calendar dates via an inner join — no
  further spatial processing, no shared spatial grid invented. Verifies
  no duplicate/missing dates, no gaps in the common range, rainfall
  >= 0, humidity within [0, 100]%. Registered in `preparation/cli.py` as
  `mumbai_climate_daily_q1`.
- Real output: `data/processed/timeseries/mumbai_climate_daily_2024_q1.csv`
  — **91 rows**, 2024-01-01 to 2024-03-31 (columns `date`, `rainfall_mm`,
  `maximum_temperature_c`, `relative_humidity_pct`), no NaNs. The
  91-row/Q1-2024 range emerged from the genuine date intersection of all
  three sources (not hardcoded) — currently bounded by humidity's
  Jan-Mar-only coverage, since rainfall and maximum_temperature each
  independently already cover the full real 2024 year. Metadata sidecar
  states explicitly: "The common ML dataset is an AOI-level daily time
  series assembled from independently processed source grids. Native
  source resolutions are preserved and no artificial spatial downscaling
  is performed."
- This is a feature table for a future ML step, not itself wired into
  `ml/` — `ml.dataset.FORECASTABLE_VARIABLES` and the single-variable
  dataset contract are unchanged.

## Established (Phase 4 — real-data training safety)

- **Root cause fixed.** `ml.pipeline.run()` used to default `path` to the
  real prepared time series and `models_dir` to the real artifact
  directory. That made "forgot to override" indistinguishable from
  "meant production": a test asserting `run("rainfall")` was `blocked`
  silently **trained and persisted a real XGBoost model** the moment
  real rainfall data landed at the default path. It happened twice
  (temperature/humidity, then rainfall).
- **The defaults are gone.** `run()` now requires either explicit
  `path` + `models_dir`, or an explicit `allow_real_data=True`.
  Under-specified calls return `{"status": "refused"}` and train
  nothing. `python -m ml.cli train` is the *only* caller in the project
  that passes `allow_real_data=True` — so status checks, the test
  suite, and every `preparation/` pipeline cannot train a production
  model even by mistake. The real pipeline is not weakened: `ml.cli
  train` behaves exactly as before.
- `report_status()` gained an overridable `base_dir` and remains
  read-only by construction (it only ever calls the loader, never the
  training path).
- **Tests no longer read real project data at all.** The tests that
  asserted "which real files currently exist" were replaced with
  synthetic-directory equivalents that assert the same *logic*. Such
  tests had to be hand-edited every time real data landed — and one
  such edit is what armed the training bug.
- **Automatic backstop**: `ml/tests/test_pipeline.py` snapshots the real
  artifact directory in `setUp` and asserts in `tearDown` that no test
  added a file to it. This covers every test in the class, including
  ones written later, and would have caught the original bug
  unprompted. Verified: after a full suite run, `data/processed/models/`
  does not exist. `.gitignore` also covers it (`data/processed/*`).

## Established (Phase 4 — historical expansion architecture)

- **Audited before building anything.** Most of what multi-year
  expansion needs already existed from the 3-month ERA5-Land work and
  was reused unchanged: chronological concatenation ordered by verified
  timestamps, duplicate-timestamp detection, hourly gap detection,
  per-file AOI clipping, common-date intersection, and three
  independent native-resolution pipelines. No working component was
  redesigned.
- Two genuine gaps were closed, both small and reusable:
  1. **File discovery** — `DEFAULT_RAW_PATHS` was a hardcoded 3-file
     list requiring a code edit per acquired month. Replaced by
     `discover_raw_files()` (glob), which correctly ignores `.json`
     sidecars and the unrelated IMD products sharing the raw directory.
     Filenames are used *only* to find candidates — never to determine
     a file's period or ordering, which still come from its own verified
     timestamps (an earlier real filename/content mismatch is why).
  2. **Absent-month reporting** — a missing month previously surfaced
     only as an opaque hour-count mismatch, undiagnosable at ~120
     months. `missing_months()` now names the specific absent months
     (`["2024-02"]`) and blocks. Absence is reported, never filled.
     Gaps *within* the observed span only — inventing an expected start
     date would fabricate a requirement the data can't support.
- `preparation/temporal.contiguous_periods()` (new, generic): collapses
  dates into contiguous ranges, so the common-dataset builder reports
  discarded coverage as `[["2024-04-01", "2024-12-31"]]` rather than 275
  unreadable rows. Every blocked result now carries the per-variable
  coverage report too.
- The builder derives its **limiting variable** from the data rather than
  assuming it — currently `relative_humidity_pct` (91 days vs. 366).
- Verified the discovery refactor is behavior-preserving: re-running the
  real combined pipeline produced **byte-identical** `temperature.csv`
  and `humidity.csv` (md5-verified). AOI weighting, daily aggregation,
  and relative humidity as the final variable are all unchanged;
  dewpoint remains an intermediate, never a project/ML variable.

## Established (Phase 4 — first rainfall baseline: DATA BLOCKED, deliberately not trained)

**Verdict: the real data cannot yet support a meaningful next-day
rainfall experiment.** This is a measured result, not a caution — and
it is now enforced in code, not just documented.

- **The common 91-day Q1 window is scientifically unusable for
  rainfall**: it contains **2 wet days out of 91**, totalling **0.7mm**
  for the entire quarter (97.8% dry, max 0.36mm — a trace). A
  chronological split of it gives a validation and test window with
  **zero** wet days each. Any model emitting 0.0mm would score
  near-perfect MAE; the number would measure nothing.
- **A full year is also insufficient** — the more surprising finding.
  Rainfall itself already has all 366 real 2024 days, and the year is
  wet overall (3135mm, 134 wet days). But chronological splitting puts
  the test window at the end of the record, and Mumbai's year ends dry:
  the default 70/15/15 split yields a test window of 2024-11-06 →
  12-31 with **0 wet days, 0.0mm**.
- **No split fraction rescues a single year.** Verified by sweeping
  them rather than assuming: pushing the test window earlier to capture
  monsoon strips monsoon out of training (train wet-days 101 → 30),
  while keeping training rich leaves the test window dry. The closest
  candidate (train_frac=0.6) still fails at 18 test wet-days. One
  monsoon cycle cannot be in both training and test.
- **Minimum determined: 24 months, 2023-01-01 → 2024-12-31.** The first
  depth where training contains a complete monsoon (2023) and the test
  window contains a genuinely rainy period (2024-09-12 → 12-31: 34 wet
  days, 517mm in real data). Also the first depth where each calendar
  date occurs more than once, so `month`/`day_of_year` are not
  perfectly confounded with a single realization.
- `ml/rainfall_profile.py` (new, read-only): distribution profiling
  (zero mass and positive tail reported separately — a combined mean
  hides both) plus `assess_training_readiness()`, which applies the
  same split proportions `ml/split.py` would and checks each window for
  real rain. Exposed as `python -m ml.cli rainfall-profile` (read-only;
  trains and writes nothing).
- **Enforced, not advisory**: `ml.pipeline.run()` now gates rainfall on
  this assessment. Verified live — `python -m ml.cli train rainfall`
  (the explicit real-training command) returns `blocked` with the
  measured reason and created **zero** artifacts. `MIN_OBSERVATIONS`
  was not changed; this is an additional gate, applied only to
  rainfall.
- The baseline experiment is **specified in advance** (target, feature
  table with each feature's time relation to the target, naive
  persistence baseline, split rule) in
  [ML_BASELINE.md](ML_BASELINE.md), so the experiment is defined before
  data arrives to fit it.
- Humidity/maximum_temperature are deliberately **not** yet rainfall
  features: they overlap rainfall for only 91 days, so adding them
  would shrink the record to exactly the window shown to be unusable.

### Required acquisition to unblock (nothing downloaded)

| Source | Files needed | Period |
|---|---|---|
| ERA5-Land humidity (monthly) | **21** | 2023-01 … 2023-12, and 2024-04 … 2024-12 |
| IMD RF25 rainfall (yearly) | **1** | 2023 |
| IMD MaxT (yearly) | **1** | 2023 |

23 files total — far short of the ~120-month figure previously floated,
which this analysis does **not** support as a prerequisite for a first
baseline. Whether more depth materially improves the model is the
question the first baseline exists to answer.

## Established (Phase 3, unchanged — preserved, not touched this phase)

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
- Storage decision: SQLite for now, schema shaped for a later
  PostgreSQL/PostGIS migration — see docs/DECISIONS.md.

## NOT Implemented / Pending

- soil_moisture: still no prepared file at all, same blocker as Phase
  1/2 (see [DATA_SOURCES.md](DATA_SOURCES.md)).
- No real XGBoost model has been trained. For temperature/humidity this
  remains a deliberate deferral (they satisfy the contract). For
  **rainfall it is now a measured blocker**: the available window has no
  usable rain in its test split, and `ml.cli train rainfall` refuses —
  see the rainfall-baseline section above. A scientifically justified
  DATA BLOCKED result was chosen over a misleading model.
- `maximum_temperature` (real, 366 days) is not yet a recognized `ml/`
  forecastable variable — the file is ready at the canonical path, but
  wiring it in (deciding whether it becomes the "temperature" ML
  target instead of/alongside ERA5-Land's) is a deliberate future
  decision, not done here.
- The common multi-source dataset (`mumbai_climate_daily_2024_q1.csv`)
  is currently limited to Q1 2024 (91 rows) by humidity, the computed
  limiting variable — rainfall and maximum_temperature each
  independently hold the full real 2024 year, so 275 days of each are
  reported as excluded by the intersection. Acquiring ERA5-Land
  April–December 2024 would widen the common dataset to the full year
  without touching rainfall/MaxT.
- **Historical expansion has NOT happened.** Real coverage is still
  3 ERA5-Land months + 1 IMD year per IMD variable. The architecture
  now supports multi-year expansion, but no additional data has been
  downloaded, and the target period remains an open project decision —
  no target period was ever documented (see
  [DATA_SOURCES.md](DATA_SOURCES.md)'s "Historical Expansion Plan" for
  the file-count breakdown and why ERA5-Land dominates the effort).
- No ML grid finalized (intentionally — Phase 2 left it open; the
  ERA5-Land/IMD rainfall integrations preserve this, aggregating to the
  single AOI rather than any grid).
- No flood hazard, risk/exposure calculations, advanced ML (Phase 5),
  or dashboard.
- No `predicted`/`hazard`/`risk` state values exist yet (schema supports
  them; proven only with synthetic values in tests) — Phase 4 does not
  write into the Digital Twin state engine, since no real forecast
  exists to write.

## Next Phase

Still **Phase 4 — Baseline ML**, not yet Phase 5: rainfall, temperature,
and humidity now all have enough real data to train (not yet done — an
explicit next step). soil_moisture still needs its own real dataset
(see [DATA_SOURCES.md](DATA_SOURCES.md) for what the project owner
needs to supply: MOSDAC account approval). Per docs/ML_NOTES.md, Phase
5 (advanced architectures) is only evaluated "after baseline results
exist," so it remains blocked until a real model is actually trained.
