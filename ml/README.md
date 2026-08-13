# ML

Baseline model training/inference code (Phase 4). See
[docs/ML_BASELINE.md](../docs/ML_BASELINE.md) for the full pipeline
reference (dataset contract, feature/target definitions, validation,
current blocked status) and [docs/ML_NOTES.md](../docs/ML_NOTES.md) for
lightweight direction.

- `dataset.py` — dataset contract + validated loader for a prepared
  daily time series per variable.
- `features.py` — lag + calendar feature framing, T+1 target.
- `split.py` — chronological (time-aware) train/val/test split.
- `train.py` — XGBoost baseline trainer (native Booster API).
- `evaluate.py` — MAE/RMSE + naive-persistence-baseline comparison.
- `persistence.py` — model + metadata artifact saving.
- `pipeline.py` — orchestrates the above; reports `blocked` honestly
  when real data doesn't exist rather than fabricating a result.
- `cli.py` — `python -m ml.cli --list` / `status` / `train <variable>`.

`ml/tests/` covers all of the above with synthetic fixtures only
(`ml/tests/synthetic_fixtures.py`, clearly labeled, never used outside
tests) — real training is currently blocked because no real prepared
time series exists yet for any approved variable (see
[docs/DATA_SOURCES.md](../docs/DATA_SOURCES.md)).
