# Data Quality Report

Phase 2 snapshot. One entry per selected variable/dataset. Machine-readable
counterparts (where a real transformation ran) are the `.meta.json`
sidecars next to each file in `data/processed/`.

## Study Area Boundary

```
Dataset:          Greater Mumbai boundary (OSM Mumbai City + Mumbai Suburban districts)
Variable:         study_area_boundary (infrastructure, not an MVP variable)
Time coverage:    n/a (static administrative snapshot)
Spatial coverage: Mumbai City + Mumbai Suburban districts, Maharashtra
Spatial resolution: vector polygon
Temporal resolution: static
CRS:              EPSG:4326 (assumed per GeoJSON/RFC 7946; no explicit CRS in source)
Units:            n/a
Missing data:     0 of 2 features missing/empty geometry
Invalid values:   0 of 2 geometries invalid (validated via shapely.is_valid)
Processing performed: loaded -> validated -> dissolved to single polygon -> computed bbox + area
Output:           data/processed/study_area/greater_mumbai_boundary.geojson (475.23 km^2)
Status:           PREPARED
```

## Rainfall

```
Dataset:          IMD gridded rainfall 0.25deg (intended)
Variable:         rainfall
Status:           PENDING - no raw data exists locally. IMD server
                   unreachable from this dev sandbox; exact download URL
                   also unconfirmed. See docs/DATA_SOURCES.md.
Processing performed: none (nothing to process)
```

## Temperature

```
Dataset:          ERA5-Land 2m temperature, Jan 2024, bbox N19.3/S18.9/
                   W72.7/E73.0, 0.1deg hourly (real; IMD 1.0deg gridded
                   product still pending, same blockers as rainfall)
Variable:         temperature
Time coverage:    2024-01-01 to 2024-01-31 (31 days) — real but short
Spatial coverage: Greater Mumbai AOI (475.23 km^2), clipped from the
                   requested bbox via overlap-area-weighted mean of the
                   8 native grid cells intersecting the AOI polygon
                   (4 candidate cells excluded as ERA5-Land ocean-mask)
Spatial resolution: native 0.1deg (~11km), preserved (no new grid)
Temporal resolution: daily (aggregated from hourly via mean)
CRS:              EPSG:4326
Units:             degC (converted from source K)
Missing data:     0 of 744 hourly source timestamps missing/duplicated
                   (validated); land-sea NaN cells excluded, not
                   imputed
Processing performed: validated -> AOI-clipped (weighted mean) -> K to
                   degC -> hourly to daily mean
Output:           data/processed/timeseries/temperature.csv (31 rows)
Status:           PREPARED (real data) but BLOCKED for ML training —
                   31 observations is below ml/'s MIN_OBSERVATIONS=60
```

## Humidity

```
Dataset:          ERA5-Land 2m temperature + 2m dewpoint, same Jan 2024
                   file as temperature above (fallback, now real)
Variable:         humidity (derived)
Time coverage:    2024-01-01 to 2024-01-31 (31 days) — real but short
Spatial coverage: same AOI clip as temperature
Spatial resolution: native 0.1deg (~11km), preserved
Temporal resolution: daily
CRS:              EPSG:4326
Units:             percent RH (derived via Magnus-Tetens,
                   preparation/units.py, unit-tested since Phase 2)
Missing data:     0; derived series validated in [0, 100]%
Invalid values:   0 — range 40.3-74.4% RH, physically plausible for
                   Mumbai's January dry season
Processing performed: same AOI clip as temperature -> K to degC (t2m,
                   d2m) -> hourly to daily mean (each) -> RH derived
                   from daily temp+dewpoint
Output:           data/processed/timeseries/humidity.csv (31 rows)
Status:           PREPARED (real data) but BLOCKED for ML training —
                   same 60-observation minimum as temperature
```

## Elevation / DEM

```
Dataset:          OpenTopography SRTM GL1, 30m (intended)
Variable:         elevation_dem
Status:           PENDING - needs free OPENTOPOGRAPHY_API_KEY (not yet
                   obtained). Provider fully wired (ingestion/providers/
                   opentopography_dem.py); clip logic ready
                   (preparation/raster_clip.py, tested against a
                   synthetic raster).
Processing performed: none
```

## Soil Moisture / Soil Wetness

```
Dataset:          UNDECIDED - candidate is MOSDAC Soil Wetness Index
                   (SMAP-derived, not INSAT), but per explicit project
                   direction this is NOT finalized as the source.
Variable:         soil_moisture (approved variable; source open)
Status:           PENDING - satellite source selection open; candidate
                   also access-pending (MOSDAC account approval).
Processing performed: none
```

## Historical Flood Events / Extent

```
Dataset:          PER-EVENT VALIDATED, NOT YET ML-READY - Global Flood
                   Database (Cloud to Street/DFO) via Google Earth Engine,
                   GLOBAL_FLOOD_DB/MODIS_EVENTS/V1, 250m, Feb 2000-Dec 2018.
Variable:         flood_events_extent (ML target; sparse event label,
                   not a continuous time series — see docs/ML_BASELINE.md)
Status:           PER-EVENT VALIDATION COMPLETE (2026-08-18) against the
                   REAL Mumbai AOI polygon (not the bbox), via a real,
                   live Earth Engine query — not assumed. A user-supplied
                   GCP service account key was wired in via the
                   GEE_SERVICE_ACCOUNT_KEY env var (key file stays
                   outside the repo; never copied in, printed, or
                   committed — verified via `git status`).
                   Of the 20 bbox-candidate events, all 20 genuinely
                   intersect the real AOI polygon; 12 have at least one
                   real, non-cloud-masked flooded pixel inside it (8 have
                   real observations but zero flooding; 1 is fully
                   cloud/no-data masked over the AOI for its window).
                   Full machine-readable report:
                   data/processed/flood_events/gfd_mumbai_validation.json
                   (gitignored). Generated by
                   ingestion/providers/gee_flood_events.py:
                   validate_events_against_mumbai_polygon() via
                   scripts/validate_gfd_mumbai_events.py.
                   VERDICT: NOT YET a validated ML training label source,
                   even restricted to the 12 usable events. At native
                   250m resolution over the ~475 km^2 AOI, the largest
                   detected event (id 4198, Cyclone Hudhud remnants,
                   2014-10-12..27) covers only ~30.6 km^2 (~6.4% of the
                   AOI); 4 of the 12 usable events resolve to just 1-2
                   flooded pixels (<=0.125 km^2), at/near the single-
                   pixel noise floor of a MODIS-composite classifier.
                   The well-documented 26 July 2005 flood (event 2698,
                   window 2005-07-23..08-16) resolves to only 2 flooded
                   pixels — a real measurement confirming this product
                   genuinely cannot resolve Mumbai's fast urban flash
                   floods, not just the earlier prose caveat.
                   The originally recorded asset ID
                   (GLOBAL_FLOOD_DB/MODIS_EVENTS_V1) was wrong — fixed
                   to the real nested-collection ID from EE's live
                   catalog page.
Other sources checked (2026-08-13, re-checked 2026-08-18) — kept for
completeness; access is no longer why GFD needed a workaround, but these
remain the honest state of every other candidate, all rejected/deferred:
  - CWC: live/forecast only, no historical archive
  - NRSC/Bhuvan flood hazard atlas: susceptibility zonation, not
    historical event extent; no confirmed bulk-download format
  - DFO legacy archive (floodobservatory.colorado.edu): reachable
    (HTTP 200/301) but its catalog is point/text event records
    (location, date, narrative), not GIS extent polygons
  - Copernicus EMS Rapid Mapping activations: no Mumbai activation
    found by name search (page may be JS-rendered, not fully conclusive)
  - GFD web viewer (global-flood-database.cloudtostreet.ai): reachable,
    but a JS SPA backed by Earth Engine itself — same credential
    blocker, no separate bulk-download path
  - Guessed public GCS bucket names for the GFD asset: all 404 — Earth
    Engine ImageCollection assets are not exposed as plain GCS buckets
26 July 2005 Mumbai flood (Santacruz: 944mm, ~709mm/5h) has rich
narrative documentation (Maharashtra govt fact-finding report, NIDM
case study) but explicitly NOT treated as a GIS flood label per project
direction — it IS event 2698 in the GFD candidate set (composite window
2005-07-23..08-16), which resolves to just 2 flooded pixels (0.125
km^2), confirming rather than replacing the narrative caveat about
MODIS's resolution limits for this event.
Processing performed: none (validation only — event counts/areas
computed server-side in Earth Engine via reduceRegion; no imagery
downloaded, no label written to any training-facing location)
```

## Population

```
Dataset:          WorldPop India population counts, 100m, 2020
Variable:         population
Spatial resolution: 100m (source, not yet clipped)
Format:           GeoTIFF (531MB-1.8GB full country, not downloaded)
CRS:              EPSG:4326 (per source documentation, unverified locally)
Status:           PENDING - format/reachability confirmed, but a windowed
                   remote clip-to-Mumbai read is NOT possible (server
                   advertises Range support but doesn't honor it, disproven
                   in Phase 2 with curl + rasterio/GDAL). Full 531MB-1.8GB
                   download required to get real pixels; not performed
                   pending an explicit size/bandwidth decision. Clip logic
                   (preparation/raster_clip.py) is ready and tested against
                   a synthetic raster once a local file exists.
Processing performed: none (no local raster to process)
```

## Summary

| Variable | Status | Blocker |
|---|---|---|
| Study area boundary | **Prepared** | none |
| Rainfall | Pending | IMD unreachable + URL unconfirmed |
| Temperature | **Prepared (real, 31 days)** | too short to train — needs 60+ days |
| Humidity | **Prepared (real, 31 days)** | too short to train — needs 60+ days |
| Elevation/DEM | Pending | needs free OpenTopography API key |
| Soil moisture | Pending, source undecided | MOSDAC approval-gated; source not finalized |
| Flood events | Per-event validated, not ML-ready | 12/20 events have real flooded pixels in the actual AOI polygon, but coverage is too coarse/partial (max ~6.4% of AOI) and 4 are near the classifier's noise floor |
| Population | Pending | full 531MB-1.8GB download not yet performed |

3 of 8 tracked datasets are now actually prepared (Phase 4 added real
ERA5-Land temperature and humidity for January 2024). Temperature and
humidity are real, validated, AOI-clipped daily series — not a
pipeline shortfall — but at 31 observations each, both are still below
the `ml/` pipeline's 60-observation minimum for training (see
docs/ML_BASELINE.md). The other pending variables are unchanged from
Phase 1/2's blockers.
