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
| Status | **in-use** — `data/processed/timeseries/rainfall.csv` (2023-01-01 → 2024-12-31, **731 days**, no gaps/duplicates/missing values) is the file Experiments 1–3 (`docs/ML_BASELINE.md`) train against and is **never overwritten**. Automated acquisition (`ingestion/providers/imd_rainfall.py`, driven by `ingestion.historical`) is implemented and working — IMD's per-year form endpoint (`RF25.php`) is reachable and requires no login/API key. See "Historical Expansion (Phase — rainfall, 2001–2024)" below for the acquired-but-not-yet-merged-into-`rainfall.csv` expanded record. |

## Temperature

**Two distinct real sources now exist for this approved variable — never conflated:**

| | IMD Maximum Temperature (primary) | ERA5-Land 2m temperature (secondary/reference) |
|---|---|---|
| Config | `imd_max_temperature.yaml` | `era5_land_humidity.yaml` |
| Provider | IMD Pune — 1.0°×1.0° daily gridded **maximum** temperature ("Yearly Gridded Maximum Temperature (1.0 x 1.0) data Binary File"), 1951–2024 | ERA5-Land (Copernicus CDS) 2m temperature — 0.1° (~11km), hourly |
| What it measures | **Daily maximum** temperature only — not mean/average, not hourly | Hourly instantaneous 2m air temperature, aggregated to a daily mean |
| Status | **in-use** — full 2001–2024 historical corpus (24 yearly `.GRD` files, `Maxtemp_MaxT_2001.GRD` … `_2024.GRD`) acquired via `ingestion/historical.py`'s automated form-POST download (`imd_max_temperature`), same mechanism already proven for IMD rainfall. All 24 files validated (byte-size vs. leap/non-leap day count, real-data check) and combined via `prepare_imd_max_temperature.run_multi_year()` into `data/processed/timeseries/maximum_temperature.csv` — **8766 daily rows, 2001-01-01 → 2024-12-31, 0 duplicates/gaps**, single native 1° grid cell (19.5N, 72.5E). The pre-existing 2023–2024 subset (731 rows) is verified byte-identical in value (26.93–38.57°C, matching the prior documented range) — the extension only adds history backward, nothing was altered. 2024's raw file still lacks a metadata sidecar (pre-existing gap from its original manual acquisition, not created by the historical-expansion run). | **in-use** — three real months (Jan/Feb/Mar 2024, hourly, bbox N19.3/S18.9/W72.7/E73.0) manually acquired via the CDS web form, combined chronologically, clipped/aggregated to a real daily AOI series — `data/processed/timeseries/temperature.csv`, 91 days, unchanged by this addition. |
| Role in MVP | **Primary temperature source** | **Secondary/reanalysis reference** — kept, not replaced or merged |
| Blocker/gap | None — automated re-acquisition (`ingestion/providers/imd_max_temperature.py`, driven by `ingestion.historical`) is implemented and was used for the full 2001–2024 expansion; the 2023/2024 files remain the earlier manually-acquired ones (re-validated, not re-downloaded) | Automated re-acquisition (`cdsapi`) still unimplemented |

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
| Provider | Global Flood Database (Cloud to Street/DFO) via Google Earth Engine, `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1`, 250m, Feb 2000–Dec 2018 |
| Status | **verified, per-event validated — NOT YET ML-ready** (2026-08-18) — a user-supplied GCP service account key was wired in via `GEE_SERVICE_ACCOUNT_KEY` (env var only; key file never copied in, printed, or committed). Two real live queries: `verify_mumbai_coverage()` found 20 GFD events intersecting the Mumbai AOI **bbox**; `validate_events_against_mumbai_polygon()` then checked each against the real dissolved AOI **polygon** (not the bbox) — all 20 genuinely intersect it, and **12 have real, non-cloud-masked flooded pixels inside the AOI** (full per-event report: `data/processed/flood_events/gfd_mumbai_validation.json`, gitignored). Verdict: **not yet a usable ML label**, even for those 12 — largest event covers only ~6.4% of the AOI at native 250m, and 4 of the 12 resolve to just 1–2 pixels (at/near the classifier's noise floor, including the well-documented 26 July 2005 flood, which resolves to only 2 pixels — a real measurement of MODIS's known inability to resolve Mumbai's fast urban flash floods, not just the earlier prose caveat). The originally-recorded asset ID (`GLOBAL_FLOOD_DB/MODIS_EVENTS_V1`) was wrong — corrected to `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1`. CWC, Bhuvan flood atlas, DFO's legacy archive, and Copernicus EMS's activation list remain checked-and-rejected/deferred. Full detail in `config/data_sources/gee_flood_events.yaml`. See docs/DATA_QUALITY_REPORT.md. |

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

## Historical Expansion — Rainfall (acquired 2026-08-15, univariate only)

**Rainfall-only historical expansion is done, real, and validated —
2001-01-01 → 2024-12-31, 24 calendar years, 0 gaps/duplicates/missing
values.** This is deliberately narrower than the multivariate "Historical
Expansion Plan" below (rainfall only, no MaxT/humidity), because the
ML task that motivated it (a future rainfall-only baseline with more
wet/extreme-rainfall observations) does not need a multivariate common
table — see `docs/ML_BASELINE.md`'s "Experiment 4" section.

- **Acquired**: 22 new IMD RF25 yearly NetCDFs (2001–2022; 2023 and 2024
  already on disk) via `ingestion/providers/imd_rainfall.py`'s automated
  form-POST download (`ingestion.historical.download_and_validate_imd_year`,
  called directly, source `imd_rainfall` only — `imd_max_temperature` was
  deliberately not touched). Each file individually validated (structure,
  units, calendar-year timestamp span, no all-missing data) before being
  installed; a metadata sidecar (`.nc.json`) records the real HTTP
  response facts for every download. Zero download or validation
  failures across all 22 years.
- **Every probed year back to 1901 downloads and validates identically**
  (same ~25.4MB file size, same structure) — the IMD RF25 product is a
  complete, homogenized grid for its full advertised 1901–2025 span, so
  the pipeline is not technically limited to 2001. 2001 was chosen as
  the **practical** cutoff for a single session: ~24 sequential
  form-POST downloads (~10–80s each) is a reasonable one-time cost
  against a live government server; the full 125-year span would be
  ~10x that with no corresponding gain for a first expanded baseline.
  Going further back (into the pre-1980s / pre-satellite-era gauge
  network) remains available on request — see `preparation.pipelines.
  prepare_imd_rainfall.run_multi_year()`, which needs no code change to
  reach further, only more `RF25_ind<year>_rfp25.nc` files under
  `data/raw/era5_land_humidity/`.
- **2025 was deliberately NOT acquired** in this expansion, even though
  IMD's form offers it — preserved untouched as a candidate genuinely
  unseen evaluation year for whenever a model is actually selected.
- **Combined and validated** via the existing (previously untested)
  `prepare_imd_rainfall.run_multi_year()` — now covered by
  `preparation/tests/test_prepare_imd_rainfall.py::TestRunMultiYear` (22
  new tests: gaps, duplicate/overlapping years, an absent calendar year
  named explicitly, inconsistent AOI grids across years, out-of-order
  file ordering by each file's own verified TIME coordinate, leap-year
  boundaries, discovery). Output written to **`data/processed/timeseries/
  rainfall_historical/rainfall.csv`** — a NEW path, not
  `data/processed/timeseries/rainfall.csv`, so Experiments 1–3's input
  and artifacts remain byte-identical and fully reproducible.
- Full coverage/quality figures: see `docs/ML_BASELINE.md`'s "Experiment
  4" section and the sidecar
  `data/processed/timeseries/rainfall_historical/expanded_dataset_report.json`.

## Historical Expansion Plan (multivariate — planned, NOT acquired)

Everything below this line predates the rainfall-only expansion above
and describes the (still unstarted) MULTIVARIATE expansion — rainfall +
MaxT + humidity on one common calendar. It records what a longer common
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
