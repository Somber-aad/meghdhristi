"""Minimal FastAPI app exposing the Digital Twin state (Phase 3 demo).

Not the final API — just enough to show GET /twin/state works against
the real Digital Twin built in digital_twin/. Run:
    uvicorn backend.app.main:app --reload
"""
from fastapi import FastAPI, HTTPException

from digital_twin.state import TwinState
from digital_twin.study_area import AOI_UNIT_ID

app = FastAPI(title="Greater Mumbai Digital Twin", version="0.1.0")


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
