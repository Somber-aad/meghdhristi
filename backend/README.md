# Backend

FastAPI application (Python 3.11). Run with:

    uvicorn backend.app.main:app --reload

Routes:

- `GET /twin/state`, `GET /twin/state/{unit_id}` — Digital Twin state
  (`digital_twin/`).
- `GET /timeseries/{variable}` — observed daily history for a supported
  variable.
- `GET /rainfall/prediction` — current T+1 rainfall prediction from the
  persisted Experiment 6 model (`ml/inference.py`). Historical dataset,
  not real-time.
- `GET /rainfall/metrics` — held-out test metrics for the serving model,
  plus the prior formulation for comparison.
- `GET /rainfall/feature-importance` — ranked feature importance.
- `POST /rainfall/scenario` — What-If: baseline vs. perturbed model
  inputs through the same persisted model. Non-causal, not a flood-hazard
  simulation.

`app/main.py` wires the app; `app/rainfall.py` holds the rainfall routes;
`app/schemas.py` holds the typed request/response models. Tests:
`backend/tests/` (FastAPI `TestClient`, no live server needed).
`requirements.txt` is populated incrementally, only with dependencies a
given phase actually needs.
