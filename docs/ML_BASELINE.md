# ML Baseline (Phase 4)

Detailed reference for the `ml/` package. See [ML_NOTES.md](ML_NOTES.md)
for lightweight direction and [CURRENT_STATE.md](CURRENT_STATE.md) for
the current phase status.

## Status: temperature/humidity now trainable; not yet trained; rainfall/soil_moisture still blocked

Phase 4 acquired the project's first real climate dataset: three real
months (January, February, March 2024) of ERA5-Land hourly 2m
temperature + 2m dewpoint for a bbox around Greater Mumbai, manually
downloaded via the CDS web form. `preparation/pipelines/
prepare_era5_land_humidity.py`'s `run_multi_month()` validates each
file independently, orders them by their own verified timestamps
(never trusting filename order), verifies the combined hourly series
has no duplicate timestamps or gaps across month boundaries, clips to
the canonical Greater Mumbai AOI (overlap-area-weighted mean over the
native ~0.1° grid cells that intersect the AOI and aren't ERA5-Land
ocean-masked — `preparation/netcdf_clip.py`), aggregates hourly to
daily, and derives relative humidity via the already-tested
Magnus-Tetens formula. Real, validated combined output now exists at
`data/processed/timeseries/temperature.csv` and `.../humidity.csv`
(**91 rows each**, 2024-01-01 to 2024-03-31, physically plausible
values for Mumbai's Jan–Mar dry season — see
[DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md)).

This now satisfies both the dataset contract's shape *and* its length:
`ml/dataset.py`'s `MIN_OBSERVATIONS = 60` requires at least 60 daily
observations, and 91 real days clears that (not lowered to force this
— the threshold is unchanged). `python -m ml.cli status` reports both
`temperature` and `humidity` as `ready`. **No model has actually been
trained yet** — that's a deliberate, explicit next step, not performed
as part of this data-integration phase. `rainfall` and `soil_moisture`
remain `blocked` for the original reason: no prepared file exists yet
at all — and rainfall specifically is the variable the project's flood
pathway actually depends on, so a temperature/humidity model, once
trained, will be a real self-forecast (see "Forecastable variables"
below), not a flood-risk model.

## Dataset contract

The pipeline consumes exactly one input shape per variable — a prepared
daily time series, produced by a future `preparation/` pipeline (none
exists yet for a time-varying variable):

```
data/processed/timeseries/<variable>.csv
  columns: date  (ISO 8601, one row per calendar day, no gaps)
           value (float, standard unit — see preparation/units.py)
```

Defined in `ml/dataset.py`. `load_variable_timeseries()` validates the
file (columns present, no duplicate dates, no missing values via
`preparation/quality.py`'s existing checks, at least
`MIN_OBSERVATIONS` = 60 rows) and raises `ml.exceptions.
DataUnavailableError` — never fabricates or silently repairs — if
anything is missing or malformed.

`preparation/pipelines/prepare_era5_land_humidity.py` (Phase 4) is now
the reference implementation for producing this contract's shape from a
real NetCDF/reanalysis source — reusable as a template for rainfall or
soil_moisture once their own real raw data exists. Its `run_multi_month()`
is the pattern for combining several raw files into one continuous
series when a source arrives as separate monthly downloads.

## Forecastable variables

Only variables that are both approved
(`digital_twin.models.APPROVED_VARIABLES`) and genuinely time-varying at
daily resolution are valid targets for this baseline:

| Variable | Included | Why |
|---|---|---|
| rainfall | yes | daily gridded product (intended) |
| temperature | yes | daily gridded product (intended) |
| humidity | yes | daily (via ERA5-Land, intended) |
| soil_moisture | yes | 3-day composite, forward-filled to daily upstream (intended) |
| elevation_dem | no | static raster, not a time series |
| population | no | static raster, not a time series |
| flood_events_extent | no | sparse event label, not a continuous daily series — a target for the future hazard-labeling phase, not this baseline |

## Feature / target definition

`ml/features.py`, `build_supervised_frame(series, n_lags=7)`:

- **Target**: `value(t)` — the variable's own value on day t (a next-day,
  T+1 forecast when made using only information available through
  t-1).
- **Features**: `lag_1..lag_n` = `value(t-1)..value(t-n)`, plus
  `day_of_year` and `month` derived from the target date itself
  (legitimate — the forecast date is always known in advance, this is
  not a leak of the target value).
- No cross-variable features yet (e.g. temperature as a rainfall
  predictor) — out of scope until more than one variable's real time
  series exists.

## Validation

`ml/split.py`, `chronological_split(frame, train_frac=0.7, val_frac=0.15)`
— strictly time-ordered: train = oldest segment, val = middle
(used for XGBoost early stopping), test = most recent segment (used
only for final evaluation). No shuffling, no random splitting — climate
time series are autocorrelated, so a random split would leak
information across adjacent days.

## Model

`ml/train.py` — XGBoost's native Booster API (`xgb.DMatrix`/`xgb.train`,
`reg:squarederror`), not the scikit-learn wrapper, so no new dependency
beyond `xgboost` itself (scikit-learn is not an approved project
dependency — see [ARCHITECTURE.md](ARCHITECTURE.md)). Early stopping on
the validation split when one is supplied.

## Evaluation

`ml/evaluate.py` reports MAE and RMSE, always alongside a naive
persistence baseline (`predict(t) = value(t-1)`, i.e. the `lag_1`
feature used directly as the prediction) computed on the same test
split — a trained model is only meaningful in contrast to that naive
comparison, not in isolation.

## Persistence

`ml/persistence.py` — each training run writes
`data/processed/models/<variable>/<run_id>/model.json` (native XGBoost
format) plus a `model.meta.json` sidecar (feature columns, split date
ranges, metrics, naive-baseline metrics, source file) via the same
`ingestion.metadata.write_metadata` JSON-sidecar convention used
elsewhere in the project.

## Usage

```
# Preparation (produces/refreshes the real temperature.csv/humidity.csv):
python -m preparation.cli era5_land_humidity_combined

# ML:
python -m ml.cli --list              # candidate forecastable variables
python -m ml.cli status              # per-variable ready/blocked + reason, no training
python -m ml.cli rainfall-profile    # rainfall distribution + split readiness, no training
python -m ml.cli train <variable>    # train + evaluate + persist (fails honestly if blocked)
```

## First rainfall baseline — specification (NOT yet trained)

Fixed in advance so the experiment is defined before any data arrives
to fit it — the target and features below are what a future run will
use, not a post-hoc description of results.

**Target**: `rainfall(t+1)` — next-day AOI-level daily accumulated
rainfall in **raw mm**. Raw mm rather than `log1p` for the first
baseline, so MAE/RMSE stay in a physical unit directly comparable with
the naive persistence baseline. The distribution *is* severely
zero-inflated and right-skewed (real 2024: 63.4% dry days, median
0.0mm, wet-day mean 23.4mm, max 134.1mm), so `log1p` is the first
transformation to try if residuals turn out dominated by extreme days
— a documented next step, not a silent default.

**Features** (all strictly available at prediction time):

| Feature | Time relation to target | Why available at prediction time |
|---|---|---|
| `lag_1` … `lag_7` (rainfall) | rainfall at t, t−1 … t−6 | Observed history; the forecast for t+1 is made once day t is complete |
| `day_of_year` | derived from the target date t+1 | The date being forecast is always known in advance — a calendar position, not an observation |
| `month` | derived from the target date t+1 | Same as above |

Using `rainfall(t+1)` as an input would be leakage and is structurally
impossible here: `build_supervised_frame` only ever calls `.shift(k)`
with k ≥ 1. Verified by test — perturbing a value at date D leaves
every feature row dated ≤ D byte-identical
(`test_no_feature_depends_on_a_future_value`).

Humidity and maximum temperature are deliberately **not** yet features:
they only overlap rainfall for 91 days, so including them would shrink
the usable record to the very window shown below to be unusable. They
become candidates once the common dataset is extended.

**Naive baseline**: persistence, `ŷ(t+1) = rainfall(t)` — already
implemented (`ml/evaluate.py:naive_persistence_metrics`) and reported
alongside every trained model. The question the first experiment must
answer is whether XGBoost beats it, not whether it produces a number.

**Split**: chronological only (`ml/split.py`), train oldest → val →
test most recent, no shuffling.

## What's needed to unblock training

**temperature / humidity**: nothing — 91 real daily observations
already clears the 60-observation minimum.

**rainfall**: real data now exists (366 days, full 2024) and clears
`MIN_OBSERVATIONS`, but training is **blocked on a second, stricter
gate**: `ml/rainfall_profile.py` requires each chronological split to
contain real rain events. Row count is not the binding constraint —
seasonal placement is. See
[CURRENT_STATE.md](CURRENT_STATE.md) for the measured verdict and the
exact months required.

**soil_moisture**: no prepared file exists at all — unchanged blocker
(MOSDAC account approval, see [DATA_SOURCES.md](DATA_SOURCES.md)).
