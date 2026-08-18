# Roadmap

## MVP (Phases 0–10)

| Phase | Description | Status |
|---|---|---|
| 0 | Project/context foundation | Complete |
| 1 | Data ingestion | Complete — see caveats in CURRENT_STATE.md |
| 2 | Data preparation | Partial — pipeline built/tested; only the study-area boundary had real data to process, see CURRENT_STATE.md |
| 3 | Digital Twin state engine | Partial — real state engine + API working; rainfall/temperature/humidity now `available` (re-bootstrapped from real prepared data), soil_moisture/elevation_dem/population/flood_events_extent still pending, see CURRENT_STATE.md |
| 4 | Baseline ML | **Partial (current)** — Experiments 1–6 trained on real data (2001–2024 rainfall); Experiment 6 (two-stage, log-amount) is the serving model, not universally better than Experiment 5 (lower MAE, higher RMSE). Served over HTTP via `ml/inference.py` + `backend/app/rainfall.py` — see CURRENT_STATE.md |
| 5 | Advanced ML | Not started |
| 6 | Flood hazard engine | Not started |
| 7 | Risk + population exposure | Not started |
| 8 | What-if simulation | **Partial (current)** — rainfall-model inference-time sensitivity (`POST /rainfall/scenario`) implemented and non-causal by design. Flood-hazard/risk What-If genuinely still not started (depends on Phases 6–7) |
| 9 | Validation + explainability | Not started |
| 10 | Dashboard + integration | **Partial (current)** — React frontend wired to real Digital Twin + rainfall endpoints (Overview, Rainfall, Scenarios pages functional); dataset/model catalogue (`GET /catalog/datasets`, `GET /catalog/models`) and the Digital Twin prediction read-path (`GET /twin/state/{unit_id}/prediction/{variable}`) are now implemented, tested, and wired into `DataModelsPage.tsx`; flood-risk/-events pages remain honestly not-implemented |

## Historical Data Depth (cross-cutting, not a phase)

Real coverage today is 3 ERA5-Land months (Jan–Mar 2024) plus one full
2024 year each for IMD rainfall and maximum temperature. The common ML
table is their intersection: **91 days**, bounded by humidity.

A **~10-year / ~120-month** horizon was previously floated as an
engineering proposal. It is **not a documented or decided target**, and
analysis of the real rainfall distribution does **not** support it as a
prerequisite for a first baseline: the measured minimum for a
defensible next-day rainfall experiment is **24 months
(2023-01-01 → 2024-12-31)**, requiring 23 source files rather than
~120. Whether greater depth materially improves the model is precisely
the question the first baseline exists to answer — see
CURRENT_STATE.md.

Deliberately **not** started: no additional data has been acquired. The
pipelines now support multi-year expansion (glob-based discovery,
timestamp-verified ordering, absent-month reporting, per-variable
coverage reporting), so expansion is an acquisition decision rather than
an engineering one. The practical bottleneck is that ERA5-Land needs one
request per month (~117 more for a decade) while its `cdsapi` provider
is still an unimplemented stub — see docs/DATA_SOURCES.md's "Historical
Expansion Plan".

## Future Advanced Development (Phases 11–16)

Not implemented, documented for direction only. Scope to be defined when
reached. Examples of future direction: multi-hazard expansion beyond
flood, continuous data ingestion, automatic periodic model retraining,
broader geographic coverage beyond Greater Mumbai. Individual phase
numbers (11–16) will be detailed when the MVP is complete.
