# Current State

**Phase: Greater Mumbai prototype integration — production-safety hardening pass (current)**

The rest of this file (below, including the "Greater Mumbai prototype
integration" section immediately following) predates this pass and is
kept for history rather than rewritten; THIS section is authoritative.
Run concurrently with an independent, untouched ERA5-Land 8-variable
historical acquisition (`scripts/acquire_era5_8var_queue.py`) — see
"Independent, in-progress: ERA5 8-variable acquisition" below. Nothing
in this pass depends on that acquisition finishing, and nothing in that
acquisition was read from, modified, or interrupted by this pass.

## Established (production-safety hardening pass)

**1. Fixed a real production bug: model selection no longer trusts
"newest directory."** `ml/inference.py::load_latest_model()` picked the
lexicographically-latest run directory under
`data/processed/models/rainfall/` unconditionally. A stray, untagged
rerun (`20260817T172802364843Z` — no `experiment` field, apparently a
manual `python -m ml.cli train rainfall` invocation, preserved
untouched, not deleted) became "latest" and made every rainfall-serving
code path 503. **Fix**: new `ml.inference.load_serving_model()` selects
the latest run whose OWN `model.meta.json` is actually tagged
`experiment == ml.pipeline.EXPERIMENT_6_ID` (reusing the project's
existing experiment-id constant, not a new one) — never by directory
recency alone, and a malformed/untagged run is skipped as a candidate
rather than breaking resolution for the others. `backend/app/rainfall.py
::_load_current_model()` and `backend/app/catalog.py::_serving_run_id()`
both now call it, so `/rainfall/*` and the catalogue agree with each
other and both correctly resolve to Experiment 6
(`20260815T102628201497Z`) despite the stray run still being present on
disk. 13 new regression tests in `ml/tests/test_inference.py`
(`TestLoadServingModel*`) prove: Experiment 6 is selected correctly on
real data; a newer untagged run does not replace it; a newer
differently-tagged run does not replace it; a malformed
`model.meta.json` is skipped, not fatal; a directory with no sidecar at
all is skipped; the most recent among several correctly-tagged runs
wins; and "only malformed runs present" raises rather than guessing.
`load_latest_model()` itself is unchanged (still genuinely
experiment-agnostic, used for inspection/debugging) — the fix is a new,
separate, stricter selector for anything that calls itself "the serving
model."

**2. Test isolation audited — one real bug found and fixed, one
suspicion disproven.** Empirically verified (not assumed) by running
the full `ml/tests` suite before/after and diffing
`data/processed/models/`: **the test suite does NOT create production
artifacts** — the existing `test_pipeline.py`/`test_experiment_report.py`
snapshot-diff guards work, and the stray Aug-17 run was a real manual
CLI invocation, not test pollution (disproving a suspicion recorded in
this repo's own prior audit notes). A **real, separate bug** was found
and fixed instead: `ml/persistence.py::_new_run_dir()` used
`mkdir(..., exist_ok=True)`, so two saves whose `datetime.now()` calls
landed in the same microsecond silently shared one run directory —
directly contradicting the function's own "never overwrite" docstring
promise. Fixed to `exist_ok=False` with a numeric-suffix retry on
collision (preserves lexicographic/chronological ordering). Regression
test `test_same_microsecond_collision_still_gets_distinct_directories`
forces the collision via a frozen clock rather than hoping to catch it
by timing. `ml/tests/test_inference.py` was also hardened: every test
that exercises "the real serving model" now calls
`load_serving_model()` instead of `load_latest_model()` (restoring the
tests' actual intent — they predate the stray run and assumed
"latest == Experiment 6"), plus a `MODELS_DIR`-snapshot guard was added
matching `test_pipeline.py`'s pattern. Full suite, run twice with a
directory diff in between: **294 `ml/` tests, 0 failures, 0 new
artifacts.**

**3. Digital Twin re-bootstrapped to the real current data state.**
`digital_twin.sqlite` had not been rebuilt since 2026-08-14 — before
rainfall/temperature/humidity had any real prepared data — so it still
reported all three as `pending` weeks after 731-day real series existed
on disk. `digital_twin/bootstrap.py::run()` now checks, per approved
variable, whether a real `ml/`-dataset-contract series exists
(`ml.dataset.load_variable_timeseries`, the SAME validated loader every
other consumer uses — no second readiness check invented) and writes an
honest `observed`/`available` record with the series' latest real value,
date, and sidecar-sourced provenance if it validates, or an honest
`observed`/`pending` record with a real reason if it doesn't. Re-run
live against the real DB: `rainfall` → available, 0.0mm, 2024-12-31,
IMD; `temperature` → available, 26.69°C, 2024-12-31, ERA5-Land;
`humidity` → available, 67.36%, 2024-12-31, ERA5-Land — `soil_moisture`
/`elevation_dem`/`population`/`flood_events_extent` remain honestly
`pending` (none have real data; unchanged). `area_km2` unaffected.
Re-running is idempotent by design (`state_records` is append-only;
`get_latest_state` returns the newest row per variable). **This never
writes `predicted` state** — bootstrap only ever constructs
`state_type=observed`/`derived`; a new regression test
(`TestBootstrapNeverTouchesPredictedState`) asserts this directly. 9
tests in `digital_twin/tests/test_bootstrap.py` (real-data integration
tests plus mocked-`DataUnavailableError` tests for the honest-pending
fallback, independent of what real files happen to exist). Full
`digital_twin/` suite: **24 tests, 0 failures.**

**4/5. Dataset/model catalogue and the Digital Twin prediction
read-path — already built in the prior session (`backend/app/catalog.py`,
`backend/app/twin_predictions.py`), now verified correct against the
FIXED model selection.** `GET /catalog/models` correctly shows
`serving_run_id: "20260815T102628201497Z"` and marks only that run
`is_serving_model: true`; the stray untagged run appears in the list
(never hidden) with `experiment: null`, `is_serving_model: false`. `GET
/catalog/datasets` unchanged (8 datasets discovered, native-resolution
distinctions preserved). `GET /twin/state/{unit_id}/prediction/{variable}`
verified live: `observed` (2024-12-31, 0.0mm, IMD, real Twin state) and
`predicted` (2025-01-01, 0.0mm, Experiment 6, `is_real_time: false`)
returned as distinct, separately-labelled objects — never merged, never
persisted (`digital_twin.state.TwinState.upsert_state` is never called
by this route).

**6. All `/rainfall/*` and `/twin/*` endpoints verified live** (real
`uvicorn` process, real `curl`, not just the test suite):
`/rainfall/prediction` → 200 (was 503 before the fix), Experiment 6;
`/rainfall/metrics` → 200, primary=Experiment 6 vs compare_to=Experiment
5, MAE 5.4938 vs 5.6648, RMSE 16.1039 vs 14.9988 (still correctly NOT
presented as universally better); `/rainfall/feature-importance` → 200;
`POST /rainfall/scenario` → 200, baseline 4.2666mm vs scenario 40.8104mm
for a wet-vs-dry 7-day window (What-If functional); `/twin/state` → 200,
reflects the re-bootstrapped state. **Full `backend/tests/` suite
(`python -m unittest discover -s backend/tests`, since `backend/` has no
top-level `__init__.py` and is silently skipped by a root-level
discover — pre-existing, not fixed here as it's a packaging convention
question, not a bug in scope): 45 tests, 0 failures, 1 honest skip**
(a test that explicitly checks the "no qualifying model" 503 path skips
itself now that a qualifying model correctly resolves — the skip itself
is the passing signal).

**7. DEM: verified ready, genuinely still blocked, nothing fabricated.**
`ingestion/providers/opentopography_dem.py` re-inspected: request
builder, download, and TIFF-signature validation are all real and
correct; `preparation/raster_clip.py::clip_raster()` (generic,
unit-tested) would clip it to the Greater Mumbai AOI immediately once a
real file exists. **`OPENTOPOGRAPHY_API_KEY` is not set** (no `.env`
file anywhere in the repo, env var unset) — confirmed live, not
assumed. No acquisition was attempted; no DEM-specific preparation
pipeline was written speculatively (there is nothing real to run it
against yet, and the project's established pattern is to build/verify a
pipeline against real data, not in advance of it).

**8. Flood hazard: correctly NOT built this pass.** The task's own
instruction was conditional — "if DEM is available, build the
foundation" — and DEM is not available (see #7). No
`rainfall→hazard`/`rainfall→risk` code of any kind was added. This
remains a hard zero, confirmed by the same exhaustive grep this repo's
prior audit already ran (`risk`/`hazard` appear only in docstrings
explaining the absence).

**9. Population / soil moisture / flood events: all still genuinely
blocked, all still honestly reported, none touched.** WorldPop remains
verify-only (`SOURCE_VERIFIED_NOT_DOWNLOADED.txt`, full 500MB-1.8GB
raster deliberately not fetched — server doesn't honor Range requests,
so no windowed clip is possible either); MOSDAC soil moisture remains
`AUTH_REQUIRED` (no `MOSDAC_USERNAME`/`PASSWORD`); GEE flood events
remains `provider_module: ""`, Mumbai coverage unconfirmed. No new
acquisition was started for any of the three (per the "only ERA5 is the
other active acquisition, don't start competing large jobs" instruction).

**10. Frontend wired to the (now-correct) catalogue and prediction
read-path.** New: `frontend/src/api/catalog.ts` (+ types/parsers for
`DatasetCatalog`/`ModelCatalog`), `frontend/src/hooks/useCatalog.ts`;
`frontend/src/api/twin.ts` gained `fetchTwinPrediction()`, `useTwinState.ts`
gained `useTwinPrediction()`; `frontend/src/api/types.ts`/`parsers.ts`
gained hand-written runtime-validated parsers for both new response
shapes (same "throw on anything unexpected, never default to a
plausible-looking value" convention as every existing parser).
`capabilities.ts` gained a `twin.prediction` entry (previously had none
at all despite the route existing) and flipped `catalog.datasets`/
`catalog.models` to `integrated` (they were already implemented but
still marked `not-implemented`, a real, now-fixed drift the prior
session's audit had flagged). `DataModelsPage.tsx`'s hardcoded 3-row
`KNOWN_DATASETS` constant and hardcoded "Training has not run" model
text are GONE, replaced with live `GET /catalog/datasets`/`GET
/catalog/models` tables and a new "Digital Twin Prediction Provenance"
card rendering `observed`/`predicted` side by side. `RainfallPage.tsx`/
`ScenariosPage.tsx`'s existing rainfall content is unchanged; no
flood-risk visualization was added or implied. Verified: `tsc -b
--noEmit` clean, production `vite build` clean, and — the same
end-to-end verification method this project has used before — a real
`uvicorn` + real `vite dev` process pair, with the actual dev-server
proxy (`/api/*` → FastAPI) confirmed live via `curl` returning real
catalogue and prediction JSON through the proxy exactly as the browser
would receive it. (No frontend test files exist in this repo at all —
confirmed via `npm run test`, "No test files found" — pre-existing,
out of this pass's scope.)

**11. ML was deliberately NOT expanded.** No training run of any kind
was executed. The 8-variable ERA5 acquisition variables are not new
ML features — that audit is explicitly deferred until acquisition
finishes.

## Independent, in-progress: ERA5 8-variable acquisition (NOT part of this pass)

`scripts/acquire_era5_8var_queue.py` was running before this pass began
and was not read from, modified, or interrupted by it. Snapshot only
(re-verify before relying on it): **55 of 120 queued actions complete**
as of this pass's end (`data/raw/era5_land_humidity/
era5_8var_acquisition_results.json`, incrementally written). **Do NOT
claim the 2001-2024 8-variable corpus is complete** — it is not, and
this pass makes no changes that depend on it finishing. Per
docs/ML_NOTES.md's existing rule, the acquired variables (`tp`,
`swvl1`, `swvl2`, `sp`, `u10`, `v10`) are not automatically approved ML
features even once acquisition finishes; that audit (temporal
completeness, spatial consistency, units, aggregation semantics, AOI
aggregation, missingness) is a separate, deliberately deferred task.

## Established (Greater Mumbai prototype integration)

Experiments 1–6 (`ml/pipeline.py`, `ml/two_stage.py`, persisted artifacts
under `data/processed/models/rainfall/`) are complete and were **not**
modified by this phase. The serving model is **Experiment 6**
(`experiment_6_log_amount_stage2`, two-stage: XGBoost occurrence gate +
log1p-transformed amount regressor). Experiment 6 is **not universally
better** than Experiment 5 — on the recorded held-out test window (1096
days, 2022–2024) it has lower MAE (5.4938 vs 5.6648mm) but higher RMSE
(16.1039 vs 14.9988mm); both are surfaced together by `GET
/rainfall/metrics` rather than presenting one as simply superior.

- **`ml/inference.py`** (new): loads a persisted model artifact
  read-only (never retrains), validates inputs, rejects insufficient
  history, and is deterministic. Added this phase: `latest_source_observations()`
  / `predict_latest()` (the "current" T+1 prediction — the day after the
  model's own recorded source series ends, 2025-01-01 for the current
  artifact, since the series ends 2024-12-31 — **explicitly labelled
  `is_real_time: false`, never described as live**), and `run_scenario()`
  (What-If: runs the same persisted model on a baseline and a
  user-perturbed 7-day observation window, returns both predictions plus
  absolute/percent change, labelled non-causal). 41 tests in
  `ml/tests/test_inference.py`.
- **`backend/app/rainfall.py` + `backend/app/schemas.py`** (new): typed
  FastAPI routes — `GET /timeseries/{variable}` (observed history from
  the canonical `data/processed/timeseries/*.csv` contract), `GET
  /rainfall/prediction`, `GET /rainfall/metrics` (Experiment 6 +
  Experiment 5 comparison), `GET /rainfall/feature-importance`, `POST
  /rainfall/scenario`. `GET /twin/state` and `GET /twin/state/{unit_id}`
  are unchanged. Blocked/unsupported inputs return real HTTP errors
  (404/422/503) — nothing is silently substituted. 21 integration tests
  in `backend/tests/test_rainfall_routes.py` (FastAPI `TestClient`,
  in-process, no live server required).
- **`digital_twin/predictions.py`** (new): maps an `ml.inference`
  prediction dict onto the Twin's `StateRecord` contract
  (`state_type=predicted`, full model/run provenance). Deliberately
  **not wired to a live write path**: the Twin's "latest state" is keyed
  by `(unit_id, variable)` with no `state_type` dimension, so publishing
  a prediction under the same `rainfall` variable name the
  observed/pending marker already occupies would silently replace it in
  `get_full_twin_state()` — the exact "never overwrite observed with
  predicted" failure this module exists to avoid. This is demonstrated
  by a real test
  (`test_publishing_a_prediction_under_the_SAME_variable_name_as_observed_replaces_it_in_the_latest_view`),
  not just documented in prose. Giving predictions their own variable
  name would extend `digital_twin.models.APPROVED_VARIABLES`, which its
  own comment marks as requiring explicit project-owner approval — left
  as an open decision rather than made unilaterally. 5 tests in
  `digital_twin/tests/test_predictions.py`.
- **Frontend** (`frontend/`, brought over from the `frontend` branch,
  where it already existed as a React 19 + TypeScript + Vite + Leaflet +
  Plotly + TanStack Query app with an honest "capability registry"
  pattern — see `frontend/src/api/capabilities.ts`): five capabilities
  flipped from `not-implemented` to `integrated`
  (`timeseries.observed`, `rainfall.prediction`, `rainfall.modelMetrics`,
  `rainfall.featureImportance`, and a new `rainfall.scenario`), backed by
  new `frontend/src/api/rainfall.ts` + typed parsers + `frontend/src/hooks/useRainfall.ts`.
  `RainfallPage.tsx` now renders real observed history, the current
  prediction, metrics, and feature importance. `ScenariosPage.tsx` gained
  a genuine rainfall-model What-If form; its existing honest
  flood-hazard-blocked section is preserved unchanged — that capability
  (`scenario.simulate`) genuinely still does not exist and is not
  conflated with the rainfall-model one.
- **Verified end-to-end**: `uvicorn backend.app.main:app` +
  `npm run dev` through the real Vite dev-server proxy
  (`VITE_BACKEND_ORIGIN` → the FastAPI origin), all five new routes plus
  the existing Twin routes reachable at `/api/...` exactly as the
  browser would call them.
- **Not implemented this phase** (unchanged/out of scope, per the task
  boundary): CNN/TFT, Maharashtra spatial modelling, INSAT integration,
  real-time ingestion, flood-hazard/risk modelling. The rainfall model's
  source data ends 2024-12-31; nothing in this phase claims real-time
  behaviour anywhere in the API or UI.

## Established (Phase 4 — 24-month historical acquisition + 2023–2024 ML dataset)

The 24-month depth that docs/DECISIONS.md identified as the *measured*
minimum for a defensible rainfall baseline now exists as real data, and
has been assembled into a leakage-safe feature matrix. **No model has
been trained** — that remains the next task, deliberately separated so
the dataset can be inspected first.

**Real raw coverage (acquired, validated — see the acquisition section
below):** ERA5-Land 24 monthly NetCDFs (2023-01 … 2024-12, zero gaps);
IMD RF25 rainfall 2023 + 2024; IMD MaxT 2023 + 2024.

**Multi-year preparation.** `prepare_imd_rainfall.py` and
`prepare_imd_max_temperature.py` gained `run_multi_year()`, mirroring the
`run_multi_month()` pattern ERA5-Land already used — each year validated
and AOI-reduced independently through the *same* shared
`_load_year_series()` the single-year path uses, then ordered, and
blocked on duplicate dates, absent calendar years, an inconsistent AOI
cell set, or day-level gaps. The spatial methodology is unchanged and was
proven so: all 16 pre-existing IMD tests pass unmodified, and MaxT still
resolves to the same single cell (19.5N, 72.5E). Registered as
`imd_rainfall_combined` / `imd_max_temperature_combined`.

An honest asymmetry is recorded in MaxT's output metadata: a `.GRD` is a
headerless binary with **no embedded dates**, so its year genuinely
cannot be read from content — the filename is the only claim, cross-
checked against file size (365 vs 366 days), which catches a leap/
non-leap mislabel but not two same-length years. The NetCDF pipelines
(ERA5-Land, RF25) still verify periods from file content.

**All three variables now cover the full 731-day calendar:**
`rainfall.csv`, `maximum_temperature.csv`, `humidity.csv` (and
ERA5-Land's separate `temperature.csv`) each hold 731 real daily rows,
2023-01-01 → 2024-12-31. `python -m ml.cli status` reports rainfall,
temperature, and humidity as `ready` at 731 observations.

**Common dataset — `mumbai_climate_daily_2023_2024.csv`.** 731 rows,
2023-01-01 → 2024-12-31, columns `date`, `rainfall_mm`,
`maximum_temperature_c`, `relative_humidity_pct`. Built by
`build_mumbai_climate_daily_2023_2024.py`, which uses a deliberately
different date rule from the Q1 builder: it **reindexes onto an
explicitly constructed expected calendar** rather than inner-joining, so
a date any source lacked would survive as a visible, reportable NaN
instead of a silently dropped row. **Measured completeness: 0 missing
values in any column, 0 duplicate dates, 0 missing calendar dates, 731
complete rows / 0 incomplete.** rainfall 0–176.96mm (mean 8.38);
maximum_temperature 26.93–38.57°C (mean 32.38); relative_humidity
36.70–93.25% (mean 72.67).

**Feature matrix — `mumbai_climate_daily_2023_2024_features.csv`.** Built
by `ml/feature_matrix.py` (new; `ml/features.py` is untouched, since that
module is what `ml/pipeline.py`'s training path uses). Timing contract:
a row dated **T** carries features using only T and earlier, and targets
`target_rainfall_t1 = rainfall(T+1)`. 731 rows before null handling →
**723 after**, 2023-01-08 → 2024-12-30. The 8 removed rows are entirely
structural (7 warm-up rows that cannot form a 7-day lag/window, plus the
final row which has no T+1) — **0 rows were excluded for genuine
source-data gaps, because there are none.** 23 features:

- current-day observations (rainfall, maximum temperature, humidity at T)
- lags 1/2/3/7 for all three variables
- rainfall trailing rolling sum and mean over 3 and 7 days
- calendar: `month`, `day_of_year`, `sin_day_of_year`, `cos_day_of_year`

Two conventions were established (neither previously existed) and are
documented in the output metadata: rolling windows are **trailing/
right-aligned, ending at and including T**, with `min_periods == window`
so a warm-up window is NaN rather than a quietly-shorter sum; and the
cyclical annual period is the **row's own year length (365, or 366 in a
leap year)** — a fixed 365 would map 2024-12-31 (day 366) onto exactly
day 1's phase.

`temperature_lag_*` derives from `maximum_temperature_c` (IMD MaxT), not
a daily mean and not ERA5-Land's `temperature.csv` — stated in the module
docstring and metadata, so the project's never-call-MaxT-mean-temperature
rule survives the shorter column prefix.

**Leakage is enforced by test, not assertion.** `ml/tests/
test_feature_matrix.py` (49 tests) perturbs a value at a future date and
verifies every earlier feature row is byte-identical — and, more
strictly, that each `lag_k` changes at *exactly* one row (k days later)
and each rolling window at *exactly* `window` rows, with a non-vacuity
check that later rows genuinely do change. The same guarantee is
re-verified on the final supervised matrix after structural-null removal.
A gapped or shuffled input calendar is refused outright rather than
silently shifted across.

**Independently verified against the written CSVs** (not the builders'
return values): target equals next-day rainfall for all 723 rows, every
`rainfall_lag_k(T)` equals `rainfall(T-k)`, and `rainfall_rolling_sum_3`
equals the trailing 3-day sum — 0 mismatches each.

**Training status: not started, by design.** No XGBoost run, no
`data/processed/models/` directory, `MIN_OBSERVATIONS` / the rainfall
readiness gate / split policy / hyperparameters / persistence logic all
unmodified. Whether the rainfall gate now passes on 731 days is the
question the *next* task inspects; it has deliberately not been
re-litigated here.

## Established (Phase 4 — historical acquisition layer)

A reusable, resumable acquisition capability now exists —
`ingestion/historical.py` plus real provider logic — driven by
`python -m ingestion.cli historical-acquire --start YYYY-MM --end YYYY-MM`.
It is date-range-driven, not a one-off script: widening to 2015–2026 is a
date-range change, not a rewrite.

- **ERA5-Land / CDS.** `ingestion/providers/era5_land_humidity.py` gained
  `build_request()` / `validate_month_file()` / `source_file_metadata()`.
  The dataset id (`reanalysis-era5-land`) and request field names were
  read from the live CDS catalogue/process schema rather than guessed.
  Credentials come from the user's `%USERPROFILE%\.cdsapirc` via
  `cdsapi.Client()`; no key is ever logged, and a test asserts no
  credential reaches any report or sidecar. Concurrency is bounded
  (`CDS_CONCURRENCY`, default 3), downloads land on a unique temp path
  and are moved into place only after validation, and retries are
  bounded with backoff.
- **IMD (both products), previously believed unautomatable.** The old
  "server unreachable / per-year URL unconfirmed" blocker was true of the
  earlier dev sandbox but not of this machine. Reading the official
  product pages' raw HTML revealed plain, unauthenticated forms —
  `RF25.php` (field `RF25`) and `maxtemp.php` (field `maxtemp`), each
  taking a year — confirmed live from response headers. Implemented in
  `ingestion/providers/imd_rainfall.py` and `imd_max_temperature.py`
  using stdlib `urllib`, per docs/DECISIONS.md.
- **Discovery is content-based, not filename-based**: every candidate
  file is opened and validated (correct calendar month/year, complete
  hourly/daily coverage, no duplicates/gaps, expected variables, real
  data) before being classified VALID / MISSING / INVALID. A file whose
  name and content disagree is INVALID, not trusted — the earlier real
  Feb/Mar 2024 mismatch is why.
- **Result:** 24 valid ERA5-Land months and both IMD years present, with
  zero failures and zero validation failures. Already-valid months were
  skipped, never re-requested. The 2023-04 file (downloaded as a
  single-month demonstration before the bulk run) was later re-verified
  independently against all 23 other months — identical grid, variables,
  CF conventions and ocean-mask, contiguous to 1 hour on both boundaries.

soil_moisture remains fully blocked (no real data at all) — unchanged.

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

### Required acquisition to unblock — ✅ RESOLVED (all 23 files acquired)

| Source | Files needed | Period | Status |
|---|---|---|---|
| ERA5-Land humidity (monthly) | **21** | 2023-01 … 2023-12, and 2024-04 … 2024-12 | ✅ acquired + validated |
| IMD RF25 rainfall (yearly) | **1** | 2023 | ✅ acquired + validated |
| IMD MaxT (yearly) | **1** | 2023 | ✅ acquired + validated |

23 files total — far short of the ~120-month figure previously floated,
which this analysis does **not** support as a prerequisite for a first
baseline. Whether more depth materially improves the model is the
question the first baseline exists to answer.

**The analysis above remains accurate as the reasoning that set the
24-month target; its "nothing downloaded" premise is now superseded.**
The full 2023-01-01 → 2024-12-31 record exists, and the 91-day-window
and single-year limitations it describes no longer bind: the common
dataset is 731 days, and humidity/maximum_temperature now overlap
rainfall for the whole period rather than 91 days (so the stated reason
for excluding them as rainfall features no longer applies — whether to
include them is a modelling decision for the next task, not yet made).
Whether the rainfall readiness gate now passes on 731 days has
deliberately **not** been re-run or re-litigated here; the gate itself is
unchanged. See the 2023–2024 dataset section at the top of this file.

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
- **No real XGBoost model has been trained** — still true, and now a
  deliberate scope boundary rather than a data blocker. The 2023–2024
  dataset and feature matrix were built specifically so the data can be
  inspected *before* any training decision. The rainfall readiness gate
  is unchanged and has not been re-run against the 731-day record.
- `maximum_temperature` (real, now 731 days) is not yet a recognized
  `ml/` forecastable variable — the file is ready at the canonical path,
  but wiring it in (deciding whether it becomes the "temperature" ML
  target instead of/alongside ERA5-Land's) is a deliberate future
  decision, not done here. It *is* used as a feature source in the new
  2023–2024 feature matrix (`temperature_lag_*`), which is a separate
  artifact from the `ml/` single-variable dataset contract.
- The Q1 common dataset (`mumbai_climate_daily_2024_q1.csv`, 91 rows,
  inner-join) still exists and is unchanged — superseded for ML purposes
  by `mumbai_climate_daily_2023_2024.csv` (731 rows), which uses a
  different, calendar-preserving alignment rule. Both builders are
  registered; neither overwrites the other's output.
- **Historical expansion HAS now happened** for the 24-month target:
  24 ERA5-Land months + 2 years per IMD variable, all real and
  validated. The acquisition layer is date-range-driven, so extending
  further (e.g. 2015–2026) is an acquisition decision, not an
  engineering one. The longer-term target period remains an open project
  decision — no target beyond 24 months has been documented or decided.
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

Still **Phase 4 — Baseline ML**, not yet Phase 5. The 24-month record
identified as the measured minimum now exists (731 real days, all three
variables complete), and a leakage-safe 723-row feature matrix is built
and verified. The immediate next step is to **inspect that matrix and
decide whether the dataset is scientifically suitable for training** —
explicitly the next task, deliberately not begun here.

Open questions that step should settle, none pre-judged: whether the
rainfall readiness gate passes on the two-year record; whether
humidity/maximum_temperature should become rainfall features now that
they overlap the full period; and whether `log1p` is needed given the
distribution (docs/ML_BASELINE.md already names it as the first thing to
try if residuals are dominated by extremes).

soil_moisture still needs its own real dataset (see
[DATA_SOURCES.md](DATA_SOURCES.md): MOSDAC account approval). Per
docs/ML_NOTES.md, Phase 5 (advanced architectures) is only evaluated
"after baseline results exist," so it remains blocked until a real model
is actually trained.
