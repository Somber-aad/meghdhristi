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
python -m ml.cli train-multivariate  # Experiment 2: rainfall + MaxT + humidity lags -> T+1 rainfall
python -m ml.cli train-two-stage     # Experiment 3: occurrence classifier + amount regressor
python -m ml.cli compare-experiments # score every persisted run on the same window, no training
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

Humidity and maximum temperature were deliberately **not** features in
the first experiment: at the time they only overlapped rainfall for 91
days, so including them would have shrunk the usable record to the very
window shown below to be unusable. That blocker is now gone — all three
series cover 2023-01-01 → 2024-12-31 with no gaps — and they are added
in Experiment 2 (see "Experiments" below).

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

## Experiments

All experiments forecast next-day (T+1) rainfall over the identical
2023-2024 record, with the identical chronological split, the identical
XGBoost tree geometry and learning rate (`ml/train.py` defaults — **no
hyperparameter has been tuned in any experiment**), and the identical
110-day test window. Each run persists to its own timestamped directory;
no experiment's artifact is ever rewritten.

Reproduce the whole table with `python -m ml.cli compare-experiments`,
which reloads each saved booster, regenerates its test predictions, and
scores them all the same way.

| | Experiment 1 | Experiment 2 | Experiment 3 | naive persistence |
|---|---|---|---|---|
| what changed | baseline | **features** | **formulation** | — |
| features | rainfall lag 1-7 + calendar (9) | + MaxT lag 1-7 + RH lag 1-7 (23) | same 9 as Exp 1 | `ŷ(t+1)=rainfall(t)` |
| model | 1× `reg:squarederror` | 1× `reg:squarederror` | `binary:logistic` + `reg:squarederror` | none |
| code path | `ml/features.py` | `ml/multivariate_features.py` | `ml/two_stage.py` | `ml/evaluate.py` |
| run id | `20260815T053427168308Z` | `20260815T075101900117Z` | `20260815T080649818412Z` | — |
| train / val / test | 506 / 108 / 110 | 506 / 108 / 110 | 506 / 108 / 110 | — |
| **test MAE** | 4.3351 | 4.8090 | **3.7485** | 3.8632 |
| **test RMSE** | **10.2868** | 12.9822 | 10.5995 | 11.1649 |
| dry-day MAE (n=77) | 1.1119 | 0.9120 | **0.0932** | 0.0614 |
| heavy MAE (n=13) | 19.4459 | 25.8984 | 19.7192 | 22.5323 |
| heavy bias (n=13) | −11.97 | −11.77 | −8.88 | −6.27 |
| occurrence CSI | 0.300 | 0.300 | **0.676** | 0.718 |
| occurrence FAR | 0.700 | 0.700 | **0.042** | 0.176 |
| true negatives | 0 | 0 | 76 | 71 |

### Experiment 2 — negative result

**Adding maximum temperature and relative humidity did not improve
next-day rainfall prediction.** Experiment 2 is worse on both metrics
(MAE +0.4739, RMSE +2.6954) and worse in every rainfall segment. The
most likely reading is that 23 features over 506 training rows gave the
model more room to fit noise, not more signal — a hypothesis, not a
measurement. No hyperparameters were tuned and feature importance was
not inspected, so nothing here rules the covariates out permanently.

### Diagnosis — the weakness was occurrence, not amount

Aggregate MAE/RMSE could not explain why both models lost to
persistence. Segmenting the same errors did, immediately: **Experiments
1 and 2 predicted measurable rain on 110 of 110 test days**, 77 of which
were dry. Neither produced a single dry forecast (TN = 0, FAR 0.700, CSI
0.300, versus persistence's CSI 0.718). A squared-error regressor on a
zero-inflated target learns a conditional mean, which is positive almost
everywhere — it structurally cannot say "no rain".

That one defect accounts for the deficit arithmetically: Experiment 1's
dry-day error contributes 0.778mm of its 4.3351 MAE, larger than its
entire 0.4719 gap to persistence.

### Experiment 3 — two-stage formulation

Stage 1 (`binary:logistic`) predicts whether T+1 is wet; stage 2
(`reg:squarederror`, fit on training-split wet days only) predicts the
amount; the combined forecast is **exactly 0.0mm** wherever stage 1 says
dry, at the fixed, a-priori 0.5 probability boundary. Stage 2 reuses
Experiment 1's feature set, so exactly one thing differs from Experiment
1: the formulation.

**Mixed result, and reported as such.** The diagnosed defect was
largely fixed — dry-day MAE fell 1.1119 → 0.0932, false alarms fell from
77 to 1, CSI rose 0.300 → 0.676 — and MAE improved to 3.7485, **the
first result in the project to beat naive persistence (3.8632) on any
metric where the previous experiments did not**. But:

- **RMSE did not improve over Experiment 1** (10.5995 vs 10.2868, +0.3127).
  It beats Experiment 2 and persistence, not Experiment 1.
- **Occurrence still does not beat persistence** (CSI 0.676 vs 0.718).
  The gate trades false alarms for misses: POD fell 1.000 → 0.697, i.e.
  10 of 33 wet days are now missed entirely. Those misses are what holds
  RMSE up.
- **Heavy rain remains underpredicted** (bias −8.88mm on n=13, versus
  −11.97 for Experiment 1) and still carries 62% of remaining MAE.

So the formulation change is justified on MAE and on every occurrence
measure, and is not yet a clean win. Heavy-rain amount is the untouched
weakness; n=13 in this test window is too thin to draw a conclusion
from, and no further experiment has been run.

## Experiment 4 — historical rainfall expansion (data only, no training)

**Goal**: Experiments 1–3 trained on only 731 days (2 monsoon seasons);
their 110-day test window had just 13 days ≥10mm and 1 day ≥64.5mm
(IMD's official heavy-rain threshold) — too thin to draw firm
conclusions about heavy-rain behavior (see Experiment 3's diagnosis
above). This phase expands the rainfall record ONLY (no new predictor
variables, no training) to give a future experiment substantially more
seasons and wet/extreme observations to learn and be judged on.

### What was acquired

22 more real IMD RF25 yearly files (2001–2022; 2023/2024 already on
disk) via the project's existing automated form-POST provider
(`ingestion/providers/imd_rainfall.py`, orchestrated through
`ingestion.historical`) — **zero download or validation failures**.
Every acquired year, and three probe years back to **1901**, download
and validate identically (same file structure, ~25.4MB), confirming the
source and this pipeline are not technically limited to the modern era.
**2001 was chosen as the practical session cutoff**, not a technical
one — see `docs/DATA_SOURCES.md`'s "Historical Expansion — Rainfall"
section for the full reasoning. **2025 was deliberately not acquired**,
preserved untouched as a candidate genuinely-unseen future evaluation
year.

The 24 years were combined via the existing (previously untested)
`prepare_imd_rainfall.run_multi_year()` — now covered by 22 new tests in
`preparation/tests/test_prepare_imd_rainfall.py::TestRunMultiYear` — into
**`data/processed/timeseries/rainfall_historical/rainfall.csv`, a NEW
path**. `data/processed/timeseries/rainfall.csv` (Experiments 1–3's
input) and every existing model artifact are untouched and verified
byte-identical before/after.

### Coverage and quality

| | value |
|---|---|
| earliest / latest validated date | 2001-01-01 / 2024-12-31 |
| total daily observations | 8,766 |
| source years | 24 (2001–2024, every calendar year present) |
| duplicate dates | 0 |
| missing dates (calendar gaps) | 0 |
| missing values | 0 |
| wet days (>0.1mm) | 2,986 (34.1%) |
| dry days | 5,780 (65.9%) |
| days ≥10mm | 1,487 |
| days ≥20mm | 957 |
| days ≥50mm | 396 |
| days ≥100mm | 127 |
| days ≥64.5mm (IMD "heavy rain") | 289 |
| max daily rainfall | **553.50mm — 2005-07-27**, the well-documented Mumbai flood event |
| mean / median | 7.7447mm / 0.0mm |

Full figures, including the top-10 wettest days, are also written to
`data/processed/timeseries/rainfall_historical/expanded_dataset_report.json`.
Compared with Experiments 1–3's 731-day record: **12× the days, and the
110-day test window's 13/7/1 extreme-day counts (≥10/≥20/≥64.5mm) become
1,487/957/289 across the full expanded record** — enough for a test
split alone to carry hundreds of wet-day observations rather than a
few dozen.

### Acquisition/preparation limitations (honestly reported)

- **Gridded, not station data**: IMD RF25 is a spatially interpolated
  product; earlier-decade grid cells rest on a sparser underlying gauge
  network than recent decades, though the product provides no per-cell
  confidence/density metadata to quantify this, and every year in
  2001–2024 passed identical structural/completeness validation.
- **Single AOI methodology, unchanged**: same 4 native 0.25° cells,
  same overlap-area weights as Experiments 1–3's 2023–2024 record
  (verified identical in the combined run's metadata) — the expanded
  series is spatially consistent with the original, not a different
  footprint.
- **Rainfall only**: no matching MaxT/humidity history was acquired.
  Experiment 2 already showed those covariates did not help at the
  2-year scale, and this phase deliberately did not revisit that
  question — a future multivariate expansion is a separate, larger
  effort (~117 more ERA5-Land monthly files; see the multivariate
  "Historical Expansion Plan" section above).
- **2025 exists at the source but was not acquired** — a deliberate
  scope choice, not a source limitation.

### Proposed train/validation/test design for the next experiment

Not implemented — training was explicitly out of scope for this phase.
Two designs were evaluated against the expanded record; both satisfy
`ml.rainfall_profile`'s existing readiness gate (≥60 wet training days,
≥20 wet test days) by a wide margin.

**Recommended — calendar-year-aligned 18/3/3 split** (75% / 12.5% / 12.5%):

| split | date range | n | wet days | ≥10mm | ≥20mm | max |
|---|---|---|---|---|---|---|
| train | 2001-01-01 → 2018-12-31 | 6,574 | 2,179 | 1,058 | 676 | 553.5mm (2005-07-27) |
| val | 2019-01-01 → 2021-12-31 | 1,096 | 425 | 225 | 149 | 240.9mm |
| test | 2022-01-01 → 2024-12-31 | 1,096 | 382 | 204 | 132 | 177.0mm |

Chosen over a literal continuation of Experiments 1–3's row-fraction
0.7/0.15/0.15 split (which lands on 2017-10-19 / 2021-05-25 — mid-monsoon
boundaries that would split a wet season across two partitions) because:
whole calendar years keep every split's seasonal cycle intact, val and
test each span 3 full monsoons rather than fragments, and the July 2005
extreme event falls safely inside train, not at a split boundary. Test
is still the most recent segment (chronological, no shuffling — same
ordering rule as Experiments 1–3), so the design remains forward-looking.
Note this test window (2022–2024) is **not** the same as Experiments
1–3's (Sep–Dec 2024 only), so metrics from a future Experiment 5 are not
directly comparable to Experiments 1–3's numbers — they are evaluating a
different, much larger problem.

2025 remains available afterward as a genuinely held-out check on
whatever model that future experiment selects.

STOP — no model was trained in this phase.

## Experiment 5 — two-stage formulation on the expanded historical record

**Question**: does the Experiment 3 two-stage formulation (occurrence
classifier + amount regressor) hold up with 18 years of training data
instead of ~1.4 years? Identical formulation, features, hyperparameters,
and decision threshold to Experiment 3 — the only change is data volume.

**Dataset**: `data/processed/timeseries/rainfall_historical/rainfall.csv`
(Experiment 4's expanded 2001–2024 record). **Split** (calendar-year
boundaries, so every partition covers complete monsoon seasons):

| split | date range | n |
|---|---|---|
| train | 2001-01-08 → 2018-12-31 | 6,567 |
| val | 2019-01-01 → 2021-12-31 | 1,096 |
| test | 2022-01-01 → 2024-12-31 | 1,096 |

**Result**: MAE 5.6648, RMSE 14.9988, vs. naive persistence MAE 5.661 /
RMSE 15.7878 on the same window. Occurrence: POD 0.895, FAR 0.066, CSI
0.842 (TP 342, FP 24, FN 40, TN 690) — markedly better separation than
Experiment 3's 110-day window (CSI 0.676), consistent with a much larger
and more representative training set. RMSE beats persistence
(-0.789); MAE is effectively tied with persistence (+0.0038, i.e. no
real difference). Heavy rain (≥10mm, n=204) MAE 20.81, bias -10.61mm
(underprediction, the same direction as every prior experiment).

Artifact: `data/processed/models/rainfall/20260815T092948955466Z/`
(`stage1_occurrence.json`, `stage2_amount.json`, `model.meta.json`).

## Experiment 6 — log1p-transformed Stage 2 target

**Hypothesis**: Experiment 5's Stage 2 still underpredicts heavy
rainfall (bias -10.61mm at ≥10mm). Rainfall amount is strongly
right-skewed (median 0mm, max 553.5mm in the historical record), and a
squared-error loss weighs the rare extreme days quadratically — does
training Stage 2 on `log1p(rainfall_mm)` instead of raw mm, with
predictions back-transformed via `expm1()`, improve amount prediction,
particularly for heavy rain?

**Controlled change**: Stage 2's target representation ONLY. Stage 1,
dataset, split, features, hyperparameters, and the 0.5 decision
threshold are all identical to Experiment 5 — confirmed not just by
design but empirically: **Stage 1's persisted booster is byte-identical
between Experiment 5 and Experiment 6** (same SHA-256 hash,
`d1ee2bd8120f3948`), and their occurrence metrics match exactly (POD
0.895, FAR 0.066, CSI 0.842, TP/FP/FN/TN 342/24/40/690 — both).

**Transform**: `log1p(x) = log(1+x)` applied only to Stage 2's training
and validation targets on wet days; `expm1(y) = exp(y)-1` applied to
Stage 2's predictions before `combine_stages()`, so the final forecast
is always in mm, identical unit to every other experiment.

### Full metrics — Experiment 5 vs Experiment 6 (test 2022-2024, n=1096)

| | Exp 5 (raw target) | Exp 6 (log1p target) | naive persistence |
|---|---|---|---|
| **MAE** | 5.6648 | **5.4938** | 5.661 |
| **RMSE** | **14.9988** | 16.1039 | 15.7878 |
| dry-day MAE (n=714) | 0.3586 | **0.1676** | — |
| wet-day MAE (n=382) | 15.5825 | 15.449 | — |
| moderate 0.1–10mm MAE / bias (n=178) | 9.589 / +8.74 | **4.3053 / +2.82** | — |
| heavy ≥10mm MAE / bias (n=204) | **20.8121 / -10.61** | 25.1724 / -22.25 | — |
| very heavy ≥20mm MAE / bias (n=132) | **25.8266 / -20.09** | 34.0645 / -33.33 | — |
| POD / FAR / CSI | 0.8953 / 0.0656 / 0.8424 | 0.8953 / 0.0656 / 0.8424 | — |
| TP / FP / FN / TN | 342 / 24 / 40 / 690 | 342 / 24 / 40 / 690 | — |

Delta vs. Experiment 5 (same test window, both regenerated and verified
to reproduce their recorded metrics via `python -m ml.cli
compare-experiments 20260815T092948955466Z 20260815T102628201497Z`):
**MAE -0.171 (better), RMSE +1.1051 (worse)**.

**Verdict: log1p did NOT improve heavy-rain prediction — it made it
measurably worse, in the opposite direction from the hypothesis.**
Moderate rainfall (0.1–10mm) improved substantially (MAE more than
halved, bias cut by two-thirds), and dry-day and overall MAE both
improved. But at exactly the regime the experiment targeted, the
picture reverses: heavy-rain MAE rose from 20.81 to 25.17mm, very-heavy
MAE rose from 25.83 to 34.06mm, and underprediction bias roughly
**doubled** at both thresholds (-10.6→-22.2mm at ≥10mm; -20.1→-33.3mm at
≥20mm). The mean predicted amount for very-heavy days fell from 36.4mm
to 23.1mm against an actual mean of 56.5mm — log1p compresses the loss
function's sensitivity to large values, and the trained model responded
exactly as that predicts: it now cares less about getting the rare
extreme days right, and it shows. RMSE (which weighs large errors
quadratically) rose accordingly. Occurrence performance is unaffected,
as designed. **Not claimed as an improvement** — it is a regime trade
that helps typical rainfall amounts at the direct expense of the
extreme events this project's flood-risk motivation cares about most.

Artifact: `data/processed/models/rainfall/20260815T102628201497Z/`
(`stage1_occurrence.json`, `stage2_amount_log.json`, `model.meta.json`).

STOP — no Experiment 7 was started.
