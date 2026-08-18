"""FastAPI app exposing the Digital Twin state and the XGBoost rainfall
inference service (Greater Mumbai prototype).

Serves the Digital Twin (Phase 3) plus rainfall prediction / metrics /
feature-importance / observed-timeseries / What-If scenario endpoints
built on the Experiment 6 model (ml/inference.py). Not real-time: the
rainfall model's source data ends 2024-12-31 — see each rainfall route's
response for explicit provenance. Run:
    uvicorn backend.app.main:app --reload
"""
from fastapi import FastAPI, HTTPException

from digital_twin.state import TwinState
from digital_twin.study_area import AOI_UNIT_ID

from .catalog import router as catalog_router
from .rainfall import router as rainfall_router
from .twin_predictions import router as twin_predictions_router

app = FastAPI(title="Greater Mumbai Digital Twin", version="0.2.0")
app.include_router(rainfall_router)
app.include_router(catalog_router)
app.include_router(twin_predictions_router)


@app.get("/twin/state")
def get_default_state():
    return _state_or_404(AOI_UNIT_ID)


@app.get("/twin/state/{unit_id}")
def get_state(unit_id: str):
    return _state_or_404(unit_id)


def _state_or_404(unit_id: str) -> dict:
    with TwinState() as twin:
        state = twin.get_full_twin_state(unit_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"No such spatial unit: {unit_id}. Run "
            "`python -m digital_twin.cli bootstrap` first.",
        )
    return state
