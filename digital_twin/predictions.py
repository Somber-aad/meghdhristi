"""Maps an `ml.inference` rainfall prediction onto the Digital Twin's
`StateRecord` contract — the connection between the XGBoost inference
service and the Digital Twin state model.

DELIBERATELY NOT WIRED TO A LIVE WRITE PATH YET
------------------------------------------------
The Twin tracks one "latest" state record per (unit_id, variable) — see
`TwinState.get_latest_state`. The approved `rainfall` variable is
already occupied by the OBSERVED/PENDING marker `bootstrap.py` writes
(there is no real observed rainfall feed into the Twin yet). Upserting a
PREDICTED record under that same variable name would become the new
"latest" state returned for `rainfall` and hide the pending-observed
marker behind it — precisely the failure mode ("never overwrite an
observed value with a prediction") this module exists to avoid; see
`digital_twin/tests/test_predictions.py` for a test that names this
risk explicitly.

Giving a published prediction its own variable name (e.g.
`rainfall_forecast_t1`) would sidestep the collision, but
`digital_twin.models.APPROVED_VARIABLES` documents the 7 approved
variable names as requiring "explicit project-owner approval" to
extend. That is a real governance decision, not an engineering one, so
it is left for a deliberate follow-up rather than made unilaterally
here. This module therefore only provides the (real, tested) mapping —
the FastAPI layer serves predictions read-only and does not persist
them into the Twin.
"""
from digital_twin.models import StateRecord, StateStatus, StateType

REQUIRED_PREDICTION_FIELDS = (
    "prediction_mm",
    "unit",
    "forecast_date",
    "model_run_id",
    "model_experiment",
)


def prediction_to_state_record(
    prediction: dict,
    unit_id: str,
    variable: str = "rainfall",
) -> StateRecord:
    """Converts an `ml.inference` prediction dict (from
    `RainfallModel.predict_t_plus_1` / `predict_latest` / `run_scenario`'s
    `baseline`/`scenario` sub-dicts) into the Digital Twin's `StateRecord`
    shape.

    Carries enough metadata to identify the variable, forecast date,
    value, unit, and the exact model run that produced it — the same
    provenance fields the Twin already uses for observed data, so a
    predicted record is auditable the same way.
    """
    missing = [f for f in REQUIRED_PREDICTION_FIELDS if f not in prediction]
    if missing:
        raise ValueError(f"prediction is missing required field(s): {missing}")

    return StateRecord(
        unit_id=unit_id,
        variable=variable,
        state_type=StateType.PREDICTED,
        status=StateStatus.AVAILABLE,
        timestamp=str(prediction["forecast_date"]),
        value=float(prediction["prediction_mm"]),
        unit_of_measure=prediction["unit"],
        source=f"XGBoost {prediction['model_experiment']} (run {prediction['model_run_id']})",
        dataset="ml_pipeline_rainfall_forecast",
        processing_version=prediction["model_run_id"],
    )
