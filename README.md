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
- `data/` — local data working directories (git-ignored contents)
- `config/` — per-data-source configuration
- `tests/` — cross-cutting/integration tests
- `docs/` — persistent project documentation

## Environment

Python 3.11 (see `.venv/`). Copy `.env.example` to `.env` for local
config; never commit `.env`.
