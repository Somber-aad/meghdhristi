# Data Sources

Central registry of external data sources. Full field-level configuration
lives in `config/data_sources/<source_id>.yaml` (one file per source,
loaded by `ingestion/config.py`) — this file is the human-readable
summary. Do not hardcode URLs/paths/credentials in application code.

Verified 2026-08-13 by direct API calls / official page checks (not
inferred). See each YAML's `notes` field for full detail.

## Rainfall

| | |
|---|---|
| Config | `imd_rainfall.yaml` |
| Provider | IMD Pune — 0.25°×0.25° daily gridded rainfall, 1901–2024 |
| Status | **access-pending** — IMD's server is unreachable from the current dev sandbox (connection refused, verified via curl); the exact per-year download URL also couldn't be confirmed from the product page. No URL was guessed. Needs retry from an unrestricted network, or manual contact (cmagpune@gmail.com). |

## Temperature

| | |
|---|---|
| Config | `imd_temperature.yaml` |
| Provider | IMD Pune — 1.0°×1.0° daily gridded max/min temperature, 1951–2024 |
| Status | **access-pending** — same two blockers as rainfall (unreachable + unconfirmed URL). ERA5-Land is a viable fallback once needed. |

## Humidity

| | |
|---|---|
| Config | `imd_humidity.yaml` (primary attempt) / `era5_land_humidity.yaml` (recommended fallback) |
| Provider | IMD Data Supply Portal is **paid, per-request, approval-gated** station data — no free bulk gridded product exists. ERA5-Land (Copernicus CDS, ~9km, 1950–present) is free with instant self-registration. |
| Status | IMD humidity: **access-pending** (paid/manual, not pipeline-appropriate). ERA5-Land: **access-pending** — reachable, free registration, just needs a `CDS_API_KEY`; download logic not yet implemented (would need the `cdsapi` package, not installed since nothing needs it yet). |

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
| Status | **access-pending** — self-signup exists but account activation is manual/email-confirmed with no published SLA. **Caveat:** this product is SMAP-derived (NASA L-band radiometer), not an INSAT-3D/3DR sensor product, despite being hosted on MOSDAC — flagged for project-owner awareness since the mandate specifies INSAT/MOSDAC. |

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
| Status | **verified** — HTTP 200, confirmed genuine (Big)TIFF via range request (2026-08-13), no auth. Full raster (531MB–1.8GB depending on variant) intentionally **not bulk-downloaded** in Phase 1 per the no-blind-large-downloads rule; full acquisition + clip-to-Mumbai deferred to Phase 2. |

## Study Area Boundary (infrastructure, not a climate variable)

| | |
|---|---|
| Config | `mumbai_boundary_osm.yaml` |
| Provider | OpenStreetMap/Nominatim — Mumbai City + Mumbai Suburban district polygons |
| Status | **verified and ingested** — real GeoJSON acquired 2026-08-13, saved to `data/raw/mumbai_boundary_osm/`. Approximates Greater Mumbai/BMC limits via two Census district polygons; not the official BMC municipal jurisdiction line (Survey of India would be authoritative but no working open access was found). Sufficient as the MVP study-area reference. |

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
