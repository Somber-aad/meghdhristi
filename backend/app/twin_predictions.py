"""Digital Twin prediction read-path.

Read-only API representation of an ML prediction mapped onto the
Digital Twin's StateRecord shape (digital_twin/predictions.py). Exists
specifically because that module was deliberately NOT wired into a live
write path: the Twin's "latest state" is keyed by (unit_id, variable)
with no state_type dimension, so upserting a PREDICTED record under the
`rainfall` variable name would silently replace the OBSERVED/PENDING
marker in `get_full_twin_state()`. See digital_twin/predictions.py's
module docstring and digital_twin/tests/test_predictions.py for the
real test proving that failure mode.

This route never calls `TwinState.upsert_state`. It reads the Twin's
actual stored state (untouched) alongside a prediction computed fresh,
on every request, from the persisted ML model — nothing is persisted,
nothing is fabricated, and the two concepts are always returned as
separate, clearly labeled fields.
"""
from datetime import date as date_cls
from datetime import timedelta

from fastapi import APIRouter, HTTPException

from digital_twin.predictions import prediction_to_state_record
from digital_twin.state import TwinState
from ml.inference import InferenceError, N_REQUIRED_LAGS, predict_latest

from .rainfall import _load_current_model
from .schemas import TwinObservedSnapshot, TwinPredictedSnapshot, TwinPredictionResponse

router = APIRouter()

# The only variable a trained, persisted model currently exists for.
# Extending this requires a real trained model for that variable, not
# just adding a name here.
PREDICTABLE_VARIABLES = ("rainfall",)


@router.get("/twin/state/{unit_id}/prediction/{variable}", response_model=TwinPredictionResponse)
def get_twin_prediction(unit_id: str, variable: str):
    if variable not in PREDICTABLE_VARIABLES:
        raise HTTPException(
            status_code=404,
            detail=f"No trained prediction model exists for '{variable}'. Supported: {list(PREDICTABLE_VARIABLES)}",
        )

    with TwinState() as twin:
        full_state = twin.get_full_twin_state(unit_id)
    if full_state is None:
        raise HTTPException(status_code=404, detail=f"No such spatial unit: {unit_id}")

    model = _load_current_model()  # raises 503 HTTPException if unavailable/not the designated model
    try:
        prediction = predict_latest(model)
    except InferenceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    record = prediction_to_state_record(prediction, unit_id=unit_id, variable=f"{variable}_forecast_t1")

    observed_row = full_state["variables"].get(variable)
    observed = None
    if observed_row is not None:
        observed = TwinObservedSnapshot(
            state_type=observed_row["state_type"],
            status=observed_row["status"],
            value=observed_row["value"],
            unit_of_measure=observed_row["unit_of_measure"],
            timestamp=observed_row["timestamp"],
            source=observed_row["source"],
        )

    last_observed_date = date_cls.fromisoformat(prediction["last_observed_date"])
    window_start = last_observed_date - timedelta(days=N_REQUIRED_LAGS - 1)

    predicted = TwinPredictedSnapshot(
        status=record.status.value,
        value=record.value,
        unit_of_measure=record.unit_of_measure,
        timestamp=record.timestamp,
        source=record.source,
        dataset=record.dataset,
        processing_version=record.processing_version,
        model_run_id=prediction["model_run_id"],
        model_experiment=prediction["model_experiment"],
        is_real_time=prediction["is_real_time"],
        last_observed_date=prediction["last_observed_date"],
        source_observation_period=[str(window_start), prediction["last_observed_date"]],
    )

    note = (
        f"Read-only representation, not persisted: writing 'predicted' into the Twin under "
        f"the '{variable}' variable name would silently replace the observed/pending marker in "
        "the Twin's latest-state view (see digital_twin/predictions.py and "
        "digital_twin/tests/test_predictions.py). 'observed' reflects the Twin's actual stored "
        "state; 'predicted' is recomputed from the persisted ML model on every request and never "
        "written to storage. The prediction is a historical-data extrapolation "
        f"(source series ends {prediction['last_observed_date']}), not a live forecast — see is_real_time."
    )

    return TwinPredictionResponse(
        unit_id=unit_id,
        variable=variable,
        observed=observed,
        predicted=predicted,
        note=note,
    )
