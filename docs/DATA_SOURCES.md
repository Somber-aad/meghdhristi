# Data Sources

Central registry of external data sources. Full field-level configuration
lives in `config/data_sources/<source_id>.yaml` (one file per source,
loaded by `ingestion/config.py`) — this file is the human-readable
summary. Do not hardcode URLs/paths/credentials in application code.

Verified 2026-08-13 by direct API calls / official page checks (not
inferred). See each YAML's `notes` field for full detail. Updated
2026-08-13 (Phase 2) with corrections found while actually preparing the
data — see the Population and Soil Moisture sections below.

## Rainfall

| | |
|---|---|
| Config | `imd_rainfall.yaml` |
| Provider | IMD Pune — "High Spatial Resolution (0.25°×0.25°) Long Period (1901–2024) Daily Gridded Rainfall Data Set over India" (Pai et al. 2014) |
| Status | **in-use** — a real 2024 file (`RF25_ind2024_rfp25.nc`, CF-1.0 NetCDF-3 Classic, manually acquired) was independently inspected (dimensions/units/missing-value convention verified against the file's own attributes and cross-checked against the official IMD product page) and processed: AOI overlap-weighted mean of the 4 native 0.25° grid cells intersecting Greater Mumbai — `data/processed/timeseries/rainfall.csv`, **366 days**, 2024-01-01 to 2024-12-31, no gaps/duplicates/missing values, 0–~173mm/day range (physically plausible dry-season-then-monsoon pattern). This is the MVP's **primary rainfall source** — the variable the flood-risk pathway actually depends on, and the intended primary ML forecasting target. Automated re-acquisition (`ingestion/providers/imd_rainfall`) is still unimplemented — the file was acquired manually, same gap as ERA5-Land and IMD MaxT. The original access blockers (IMD's server unreachable from the dev sandbox; exact per-year download URL unconfirmed) remain true for *automated* acquisition, documented in `imd_rainfall.yaml`. |

## Temperature

**Two distinct real sources now exist for this approved variable — never conflated:**

| | IMD Maximum Temperature (primary) | ERA5-Land 2m temperature (secondary/reference) |
|---|---|---|
| Config | `imd_max_temperature.yaml` | `era5_land_humidity.yaml` |
| Provider | IMD Pune — 1.0°×1.0° daily gridded **maximum** temperature ("Yearly Gridded Maximum Temperature (1.0 x 1.0) data Binary File"), 1951–2024 | ERA5-Land (Copernicus CDS) 2m temperature — 0.1° (~11km), hourly |
| What it measures | **Daily maximum** temperature only — not mean/average, not hourly | Hourly instantaneous 2m air temperature, aggregated to a daily mean |
| Status | **in-use** — real 2024 file (`Maxtemp_MaxT_2024.GRD`, .GRD binary), format independently verified (byte-level + official IMD product page cross-check), parsed, and processed into a real 366-day daily series for the single native 1° grid cell (19.5N, 72.5E) with greatest overlap with the Greater Mumbai AOI — `data/processed/timeseries/maximum_temperature.csv`. 27.2–37.6°C, no missing days. | **in-use** — three real months (Jan/Feb/Mar 2024, hourly, bbox N19.3/S18.9/W72.7/E73.0) manually acquired via the CDS web form, combined chronologically, clipped/aggregated to a real daily AOI series — `data/processed/timeseries/temperature.csv`, 91 days, unchanged by this addition. |
| Role in MVP | **Primary temperature source** | **Secondary/reanalysis reference** — kept, not replaced or merged |
| Blocker/gap | Automated re-acquisition (`ingestion/providers/imd_max_temperature`) not implemented — file was manually acquired, same as ERA5-Land | Automated re-acquisition (`cdsapi`) still unimplemented |

Old `imd_temperature.yaml` (Phase 1's generic, unverified Max/Min placeholder) remains as the historical record of that initial access investigation — superseded for MaxT specifically by `imd_max_temperature.yaml` above.

## Humidity

| | |
|---|---|
| Config | `imd_humidity.yaml` (primary attempt, rejected — see below) / `era5_land_humidity.yaml` (real fallback, now in use) |
| Provider | IMD Data Supply Portal is **paid, per-request, approval-gated** station data — no free bulk gridded product exists. ERA5-Land (Copernicus CDS, 0.1°/~11km, 1950–present) is free with instant self-registration. |
| Status | IMD humidity: **access-pending** (paid/manual, not pipeline-appropriate; unchanged). ERA5-Land: **in-use** — same real Jan–Mar 2024 files as temperature above; 2m temperature + 2m dewpoint clipped to the Greater Mumbai AOI (overlap-area-weighted mean of the 8 native grid cells that actually intersect the AOI polygon and aren't ERA5-Land ocean-masked — see `preparation/netcdf_clip.py`), aggregated to daily, and converted to relative humidity via the already-tested Magnus-Tetens formula (`preparation/units.py`). Real output: `data/processed/timeseries/humidity.csv` (91 days, 36.7–78.8% RH — physically plausible for Mumbai's Jan–Mar dry season). Meets the 60-observation minimum, same as temperature. |

## Elevation / DEM

| | |
|---|---|
| Config | `opentopography_dem.yaml` |
| Provider | OpenTopography — SRTM GL1, 30m, GeoTIFF |
| Status | **access-pending** — endpoint verified live (HTTP 401 without a key, confirmed 2026-08-13). Fully wired provider; just needs a free `OPENTOPOGRAPHY_API_KEY` (self-service, no approval wait). |

## Soil Moisture

| | |
|---|---|
| Config | `mosdac_soil_moisture.yaml` |
| Provider | MOSDAC (ISRO) — Soil Wetness Index, 0.125°, 3-day composite, since April 2015 |
| Status | **access-pending, NOT finalized as the soil moisture source.** Soil moisture/wetness remains an approved MVP variable, but which satellite product supplies it is an open decision — this MOSDAC product is a candidate only. **Caveat:** it is SMAP-derived (NASA L-band radiometer), not an INSAT-3D/3DR sensor product, despite being hosted on MOSDAC — flagged for project-owner awareness since the mandate specifies INSAT/MOSDAC. Self-signup exists but account activation is manual/email-confirmed with no published SLA. |

## Historical Flood Events / Extent

| | |
|---|---|
| Config | `gee_flood_events.yaml` |
| Provider | Global Flood Database (Cloud to Street/DFO) via Google Earth Engine, 250m, Feb 2000–Dec 2018 |
| Status | **unverified** — access mechanism confirmed (free GEE account), but whether the database actually contains a usable Mumbai event is **not confirmed**; MODIS's resolution/cloud cover make small urban flash floods unreliable to detect this way. The well-documented 26 July 2005 Mumbai flood has rich narrative records (govt fact-finding report, NIDM case study) but no ready-made GIS extent polygon. CWC, Bhuvan flood atlas, and DFO's legacy archive were checked and rejected/deferred (live-only, susceptibility-only, or site mid-redesign, respectively). Needs direct in-Earth-Engine verification before relying on it as an ML label source. |

## Population

| | |
|---|---|
| Config | `worldpop_population.yaml` |
| Provider | WorldPop — India population counts, 100m, UN-adjusted constrained 2020 |
| Status | **access-pending** — HTTP 200, confirmed genuine (Big)TIFF, no auth. **Correction (Phase 2):** despite advertising `Accept-Ranges: bytes`, the server does not honor partial Range requests (always HTTP 200 full body, confirmed via curl and independently by rasterio/GDAL's vsicurl probe, which refuses the connection). A windowed/clip-on-read of just the Mumbai area is therefore **not possible** — only a full 531MB–1.8GB download would get real pixels, and that has intentionally not been done pending an explicit size/bandwidth decision. |

## Study Area Boundary (infrastructure, not a climate variable)

| | |
|---|---|
| Config | `mumbai_boundary_osm.yaml` |
| Provider | OpenStreetMap/Nominatim — Mumbai City + Mumbai Suburban district polygons |
| Status | **verified, ingested, and prepared** — real GeoJSON acquired 2026-08-13, saved to `data/raw/mumbai_boundary_osm/`. Phase 2 validated geometries (0 invalid), dissolved into a single AOI polygon, and computed area = 475.23 km², bbox = [72.7732, 18.8922, 72.9817, 19.2695] (EPSG:4326) — output at `data/processed/study_area/greater_mumbai_boundary.geojson`. Approximates Greater Mumbai/BMC limits via two Census district polygons; not the official BMC municipal jurisdiction line (Survey of India would be authoritative but no working open access was found). Sufficient as the MVP study-area reference and clip mask for all other datasets. |

## Historical Expansion Plan (planned — NOT acquired)

Nothing in this section has been downloaded. It records what a longer
history would require, so the cost is visible before anyone commits to it.

**The target period is an open project decision.** No target was ever
documented — `PS_REFERENCE.md` says only "historical and real-time
national datasets," and `ROADMAP.md` specifies none. A ~10-year /
~120-month horizon has been *proposed* (2015–2024 being the obvious
decade-ending-at-current-data reading), but the start year is not
settled and is deliberately not treated as decided here.

**Source availability is not the binding constraint** — all three
sources already reach back past any plausible 10-year window (ERA5-Land
1950–present, IMD RF25 1901–2024, IMD MaxT 1951–2024). Acquisition
effort is.

### What a ~120-month common dataset would actually require

The common ML table is the **intersection** of all three variables, so
expanding humidity alone does not lengthen it beyond what rainfall and
maximum_temperature also cover. Reaching ~120 months of *common* data
means expanding all three:

| Variable | Source | On disk now | Files needed for 2015–2024 | Granularity |
|---|---|---|---|---|
| humidity (+ ERA5-Land temperature) | ERA5-Land, CDS | 3 months (2024-01…03) | **117 more** | one file per **month** |
| rainfall | IMD RF25 | 1 year (2024) | **9 more** | one file per **year** |
| maximum_temperature | IMD MaxT | 1 year (2024) | **9 more** | one file per **year** |

ERA5-Land dominates the effort (117 files vs. 9 + 9) because CDS is
requested per month, and because `ingestion/providers/era5_land_humidity.py`
is still a `cdsapi`-not-implemented stub — every month is currently a
manual web download. **Implementing that provider is the highest-leverage
step before any large acquisition**, and needs no new service or key:
`CDS_API_KEY` is already the configured `auth_env_var`.

### ERA5-Land per-month request parameters

Identical for every month, matching the three already acquired so the
files stay combinable (any change to area or variables would make new
months inconsistent with existing ones):

- Dataset: *ERA5-Land hourly data from 1950 to present*
- Variables: `2m_temperature`, `2m_dewpoint_temperature` (dewpoint is an
  intermediate for deriving relative humidity — never a project or ML
  variable in its own right)
- All days, all 24 hours; area **N19.3 / W72.7 / S18.9 / E73.0**; NetCDF
- One file per calendar month → `data/raw/era5_land_humidity/era5_land_<YYYY>_<MM>.nc`
- Optional sibling `era5_land_<YYYY>_<MM>.json` metadata sidecar

No renaming or restructuring is needed as months arrive: the pipeline
discovers files by glob, derives each file's period from its own verified
timestamps rather than its filename, and names any absent calendar month
explicitly rather than silently splicing across the hole.

## Entry Format (for new sources)

| Field | Description |
|---|---|
| Source / Provider | e.g. MOSDAC, IMD, Bhuvan |
| Dataset name | Official dataset/product name |
| Variables | Which selected project variable(s) it provides |
| Spatial / temporal resolution | |
| Format | e.g. NetCDF, GeoTIFF, CSV |
| Access method | API, bulk download, manual request |
| Authentication requirement | Yes/No, type |
| Geographic coverage | Confirm it covers Greater Mumbai |
| Historical availability | Date range |
| Current status | `unverified` / `verified` / `access-pending` / `in-use` |
| Notes | Caveats, licensing, known issues |
