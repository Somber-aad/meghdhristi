# ML Notes

Lightweight record of ML direction. See
[ML_BASELINE.md](ML_BASELINE.md) for the full Phase 4 baseline pipeline
reference (dataset contract, feature/target definitions, validation,
current blocked status).

- **Baseline model:** XGBoost, trained on historical rainfall/flood data
  for Greater Mumbai. **Phase 4 status:** the pipeline (`ml/`) is built
  and tested. Real data now covers three months (Jan–Mar 2024) of
  ERA5-Land temperature/humidity, clipped to Greater Mumbai and
  processed to the dataset contract's shape — 91 real days, clearing
  the 60-day minimum. Real **rainfall** — IMD's RF25 0.25° gridded daily
  product, the MVP's primary rainfall source and the variable the
  project's actual flood pathway depends on — has now also been
  acquired, inspected, and processed: full real year 2024, 366 days
  (`data/processed/timeseries/rainfall.csv`). `ml.cli status` now
  reports `rainfall`/`temperature`/`humidity` all as `ready`. A second
  real temperature dataset — IMD daily **maximum** temperature (MaxT),
  the MVP's intended primary temperature source, full real year 2024,
  366 days — is also processed (`data/processed/timeseries/
  maximum_temperature.csv`) but **not yet wired into `ml.dataset.
  FORECASTABLE_VARIABLES`**; that's a deliberate future decision (e.g.
  whether "temperature" as an ML target should mean IMD MaxT instead of
  ERA5-Land's mean), not made in this phase. A common multi-source daily
  feature table aligning rainfall/maximum_temperature/humidity on their
  real overlapping dates (`data/processed/timeseries/
  mumbai_climate_daily_2024_q1.csv`, 91 rows, Jan–Mar 2024 — bounded by
  humidity's current coverage) has also been assembled, as a future
  feature-engineering input, not itself wired into `ml/`. No model has
  actually been trained yet — a deliberate next step. soil_moisture
  remains blocked on data existence, same as Phase 1/2. See
  [ML_BASELINE.md](ML_BASELINE.md).
- **Real-data training is explicit-only.** `ml.pipeline.run()` has no
  production defaults: it needs either explicit `path`+`models_dir`, or
  `allow_real_data=True`, and refuses (training nothing) otherwise.
  `python -m ml.cli train` is the sole caller passing that flag — so a
  status check, a test run, and a `preparation/` command cannot train a
  production model or write a real artifact, by construction rather
  than by discipline. This followed two real incidents where the test
  suite trained and persisted a real model as a side effect; see
  [CURRENT_STATE.md](CURRENT_STATE.md) and ml/pipeline.py's REAL-DATA
  TRAINING SAFETY note. ML tests use synthetic fixtures exclusively and
  read no real project data.
- **The common ML table is AOI-level daily data — not gridded.** Each
  source is reduced to one Greater Mumbai value per day *on its own
  native grid* (humidity 0.1°, rainfall 0.25°, maximum_temperature 1°),
  and only then aligned by date. Native resolutions stay independent and
  are recorded per-variable in the dataset's metadata; nothing is
  resampled onto a shared artificial grid, and the resulting table must
  never be described as having 0.1°, 0.25°, or 1° resolution — it has
  none, being a single-AOI time series.
- **Common coverage is an intersection, never a fill.** Only dates
  present in *all* required variables enter the table; missing periods
  are reported per variable (with the discarded ranges summarized), not
  forward-filled or interpolated. Humidity is currently the limiting
  variable (91 days vs. rainfall/maximum_temperature's 366), and the
  limiting variable is computed from the data rather than assumed.
  A ~10-year horizon has been proposed but no target period is
  documented or decided, and no historical acquisition has happened —
  see [DATA_SOURCES.md](DATA_SOURCES.md).
- **Rainfall needs more than a row count.** `MIN_OBSERVATIONS=60` is
  necessary but nowhere near sufficient for a zero-inflated,
  monsoon-driven target. Real 2024 Mumbai rainfall is 63.4% dry days,
  median 0.0mm, wet-day mean 23.4mm, max 134.1mm. A window dominated by
  dry days makes MAE/RMSE meaningless (a constant 0.0mm predictor wins),
  and chronological splitting puts the test window at the end of the
  record — where Mumbai's year is dry. `ml/rainfall_profile.py` gates on
  real rain events per split and `ml.pipeline.run()` blocks rather than
  training; `python -m ml.cli rainfall-profile` reports the measurement
  read-only. `MIN_OBSERVATIONS` was not lowered or raised.
- **First rainfall baseline is DATA BLOCKED, by measurement.** Neither
  the 91-day common window (2 wet days, 0.7mm total) nor the full 366-day
  rainfall series (test window: 0 wet days) can support it, and no split
  fraction rescues a single year. Minimum is **24 months
  (2023-01-01 → 2024-12-31)**; 23 source files are required and none
  have been acquired. The target/feature/baseline/split specification is
  fixed in advance in [ML_BASELINE.md](ML_BASELINE.md); see
  [CURRENT_STATE.md](CURRENT_STATE.md) for the measured verdict and
  [DECISIONS.md](DECISIONS.md) for why two years rather than one.
- **Advanced models:** architecture (e.g. ConvLSTM, TFT, CNN-based) will
  be evaluated in Phase 5, after baseline results exist — not chosen now.
- **Training vs. inference:** kept as separate stages/processes; inference
  must not depend on a live training pipeline.
- **Training data:** initial models train on historical data only (no
  live/continuous data feed in the MVP).
- **Retraining:** periodic automatic retraining (e.g. every six months) is
  a future feature, not implemented in the MVP.

## Phase 2 preprocessing decisions affecting future modelling

- **Target temporal resolution: daily** (provisional) — matches IMD's
  daily gridded rainfall/temperature, the intended primary sources.
  Not yet exercised against real data (no time-series raw data exists
  locally yet); implemented and tested in `preparation/temporal.py`.
- **Target grid resolution: ~0.25° (~25km), candidate only** — matches
  the rainfall driver's documented resolution. Finer sources (DEM 30m,
  population 100m) will be spatially aggregated down to this grid rather
  than the reverse. Provisional pending inspection of a real rainfall/DEM
  file, since none has been downloaded yet.
- **Standard units per variable** (see `preparation/units.py`):
  rainfall=mm, temperature=degC, humidity=% RH, soil_moisture=volumetric
  fraction (0-1), elevation=m, population=count/pixel. Humidity is now
  actually derived this way from real ERA5-Land temp+dewpoint (Phase 4)
  — see [ML_BASELINE.md](ML_BASELINE.md).
- **Study-area clip mask**: the dissolved Greater Mumbai boundary
  (`data/processed/study_area/greater_mumbai_boundary.geojson`, 475.23
  km^2) is the canonical AOI for clipping every other dataset — features
  should be modelled within this extent, not the full India rasters
  sources are delivered as.
- **Soil moisture source is still open** — do not assume MOSDAC/SMAP SWI
  is final when designing feature pipelines later; it's a candidate only.
