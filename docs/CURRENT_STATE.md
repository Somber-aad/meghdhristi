# Current State

**Phase: 2 — Data Preparation & Spatial-Temporal Alignment (PARTIAL)**

Marked partial, not complete: most approved variables still have no raw
data to prepare (see [DATA_SOURCES.md](DATA_SOURCES.md)). The
preparation pipeline itself is built, tested, and proven end-to-end on
the one dataset that's actually available.

## Established

- `preparation/` package: `boundary.py`, `raster_clip.py`, `quality.py`,
  `units.py`, `temporal.py`, `metadata.py`, `pipelines/`, `cli.py`
  (`python -m preparation.cli <pipeline_id|--list|--all>`).
- **Study area boundary — fully prepared**: validated, dissolved into a
  single AOI polygon, area = 475.23 km², bbox computed. Output at
  `data/processed/study_area/greater_mumbai_boundary.geojson`, this is
  now the canonical clip mask for every other dataset.
- Generic, tested infrastructure ready for when raw data lands: raster
  clipping (rasterio), missing/invalid/outlier detection, unit
  conversions (incl. Magnus-Tetens dewpoint→RH%), daily temporal
  alignment. Validated with synthetic fixtures since no other real raw
  data exists yet.
- **Correction to the Phase 1 record**: WorldPop's server advertises
  Range support but doesn't honor it (confirmed via curl + rasterio/GDAL
  vsicurl probe) — a windowed remote clip-read is not possible; only a
  full 531MB-1.8GB download would get real pixels, and that hasn't been
  done. Population status changed from "verified" to "access-pending".
- Provisional (not yet data-confirmed) decisions: daily target temporal
  resolution, ~0.25° candidate target grid resolution, standard units
  per variable — see [ML_NOTES.md](ML_NOTES.md) and
  [DECISIONS.md](DECISIONS.md).
- Data quality report: [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md).
- 32 automated tests total (12 ingestion + 20 preparation), all passing.
- New dependencies: `geopandas`, `rasterio`, `shapely`.

## NOT Implemented / Pending

- Rainfall, temperature: IMD unreachable from this dev sandbox + exact
  download URL unconfirmed.
- Humidity: needs a free `CDS_API_KEY` (ERA5-Land fallback).
- Elevation/DEM: needs a free `OPENTOPOGRAPHY_API_KEY`.
- Soil moisture: satellite source not finalized (MOSDAC SWI is a
  candidate only, per explicit project direction); also approval-gated.
- Flood events: access mechanism known, but Mumbai coverage in the
  candidate database is unverified.
- Population: reachable but full download not performed (size policy);
  no real pixels prepared yet.
- No digital twin state engine, ML, flood/risk/exposure engine, dashboard.

## Next Phase

**Phase 3 — Digital Twin State Engine.** Read
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) and
[DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md) before starting — most
variables will still be pending real data at that point.
