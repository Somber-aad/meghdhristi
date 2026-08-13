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
Dataset:          IMD gridded max/min temperature 1.0deg (intended)
Variable:         temperature
Status:           PENDING - same blockers as rainfall.
Processing performed: none
```

## Humidity

```
Dataset:          ERA5-Land 2m dewpoint (fallback, intended)
Variable:         humidity
Status:           PENDING - needs free CDS_API_KEY (not yet obtained).
                   Conversion formula (dewpoint -> RH%, Magnus-Tetens) is
                   implemented and unit-tested in preparation/units.py,
                   ready for real data.
Processing performed: none (no raw data to run it on)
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
Dataset:          UNVERIFIED - Global Flood Database (GEE), Mumbai
                   coverage not confirmed to exist in the dataset.
Variable:         flood_events_extent (ML target)
Status:           PENDING / UNVERIFIED - no raw data, no confirmed
                   Mumbai record in the candidate database.
Processing performed: none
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
| Temperature | Pending | same as rainfall |
| Humidity | Pending | needs free CDS API key |
| Elevation/DEM | Pending | needs free OpenTopography API key |
| Soil moisture | Pending, source undecided | MOSDAC approval-gated; source not finalized |
| Flood events | Pending, unverified | Mumbai coverage unconfirmed in candidate DB |
| Population | Pending | full 531MB-1.8GB download not yet performed |

1 of 8 tracked datasets is actually prepared. This reflects genuine data
availability, not a shortfall in the preparation pipeline itself — the
pipeline (`preparation/`) is built and tested for all the transformation
types (spatial clip, missing-data checks, unit conversion, temporal
alignment, quality checks) and will run against each variable as soon as
its raw data is unblocked in Phase 1's providers.
