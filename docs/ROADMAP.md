# Roadmap

## MVP (Phases 0–10)

| Phase | Description | Status |
|---|---|---|
| 0 | Project/context foundation | Complete |
| 1 | Data ingestion | Complete — see caveats in CURRENT_STATE.md |
| 2 | Data preparation | Partial — pipeline built/tested; only the study-area boundary had real data to process, see CURRENT_STATE.md |
| 3 | Digital Twin state engine | **Partial (current)** — real state engine + API working; most variables still pending, see CURRENT_STATE.md |
| 4 | Baseline ML | **Partial (current)** — pipeline built/tested (synthetic fixtures only). Rainfall baseline is **DATA BLOCKED by measurement** (test window has no rain; 24 months required, 23 files unacquired). Experiment specified in advance; no model trained — see CURRENT_STATE.md |
| 5 | Advanced ML | Not started |
| 6 | Flood hazard engine | Not started |
| 7 | Risk + population exposure | Not started |
| 8 | What-if simulation | Not started |
| 9 | Validation + explainability | Not started |
| 10 | Dashboard + integration | Not started |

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
