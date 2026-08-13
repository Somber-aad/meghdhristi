# ML Notes

Lightweight record of ML direction. No models are implemented yet.

- **Baseline model:** XGBoost, trained on historical rainfall/flood data
  for Greater Mumbai.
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
  fraction (0-1), elevation=m, population=count/pixel. Humidity will be
  derived from ERA5-Land's temp+dewpoint via Magnus-Tetens, once that
  source is unblocked.
- **Study-area clip mask**: the dissolved Greater Mumbai boundary
  (`data/processed/study_area/greater_mumbai_boundary.geojson`, 475.23
  km^2) is the canonical AOI for clipping every other dataset — features
  should be modelled within this extent, not the full India rasters
  sources are delivered as.
- **Soil moisture source is still open** — do not assume MOSDAC/SMAP SWI
  is final when designing feature pipelines later; it's a candidate only.
