# Data Sources

Central registry of external data sources. No source is considered
"available" until verified and marked accordingly. Do not hardcode
URLs/paths/credentials in application code — reference a per-source
config file in `config/data_sources/` instead (see
[TEMPLATE.yaml](../config/data_sources/TEMPLATE.yaml)).

## Status

No data sources have been verified or connected yet (Phase 0). This file
establishes the documentation format only. Phase 1 will populate entries.

## Entry Format

Each data source should be documented with:

| Field | Description |
|---|---|
| Source / Provider | e.g. MOSDAC, IMD, Bhuvan |
| Dataset name | Official dataset/product name |
| Variables | Which selected variable(s) it provides |
| Spatial resolution | e.g. 4 km, 1 km, 30 m |
| Temporal resolution | e.g. hourly, daily |
| Format | e.g. NetCDF, GeoTIFF, CSV |
| Access method | e.g. API, bulk download, manual request |
| Authentication requirement | Yes/No, type |
| Geographic coverage | Confirm it covers Greater Mumbai |
| Historical availability | Date range |
| Current status | `unverified` / `verified` / `access-pending` / `in-use` |
| Notes | Caveats, licensing, known issues |

## Sources (to be populated in Phase 1)

_None yet._
