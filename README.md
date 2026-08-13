# DinoCoders — AI-Powered Digital Twin of India's Climate for Disaster Management

MVP: Greater Mumbai, extreme rainfall → flood risk pathway.

Start here: [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) and
[docs/CURRENT_STATE.md](docs/CURRENT_STATE.md) (persistent project memory
— read these before making changes). Full phase plan:
[docs/ROADMAP.md](docs/ROADMAP.md).

## Layout

- `backend/` — FastAPI application
- `frontend/` — React + TypeScript dashboard
- `ml/` — model training/inference code
- `ingestion/` — data ingestion pipeline (config → acquire → validate → register)
- `preparation/` — data preparation pipeline (clip → validate → align → register)
- `data/` — local data working directories (git-ignored contents)
- `config/` — per-data-source configuration
- `tests/` — cross-cutting/integration tests
- `docs/` — persistent project documentation

## Ingestion

`python -m ingestion.cli --list` / `<source_id>` / `--all` (run from repo
root inside `.venv`). See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) for
what's verified and what's blocked.

## Preparation

`python -m preparation.cli --list` / `<pipeline_id>` / `--all`. See
[docs/DATA_QUALITY_REPORT.md](docs/DATA_QUALITY_REPORT.md) for what's
actually prepared vs. pending.

## ML (baseline)

`python -m ml.cli --list` / `status` / `train <variable>`. See
[docs/ML_BASELINE.md](docs/ML_BASELINE.md) for the dataset contract and
current blocked-on-data status.

## Environment

Python 3.11 (see `.venv/`). Copy `.env.example` to `.env` for local
config; never commit `.env`.
