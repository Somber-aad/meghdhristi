"""Bootstraps the Digital Twin with real project data plus explicit
PENDING markers for the approved variables that have no real data yet.

Run: python -m digital_twin.cli bootstrap

Re-running is safe and intended: `TwinState.upsert_state` only ever
INSERTs (state_records is append-only), and `get_latest_state` returns
the newest row per variable, so a rerun against the CURRENT verified
data/model state simply adds a fresher "latest" without erasing the
audit trail of what was previously recorded.
"""
import json

from digital_twin.models import APPROVED_VARIABLES, StateRecord, StateStatus, StateType
from digital_twin.state import TwinState
from digital_twin.study_area import load_aoi_spatial_unit
from ml.dataset import TIMESERIES_DIR, load_variable_timeseries
from ml.exceptions import DataUnavailableError

# Which of the Twin's 7 approved variables have a real ml/-dataset-contract
# daily time series to check readiness against (data/processed/timeseries/
# <variable>.csv). elevation_dem/population are static rasters and
# flood_events_extent is a sparse event label -- none are ml/ time series,
# so they are never auto-promoted to "available" here (see ml/dataset.py's
# FORECASTABLE_VARIABLES / COVARIATE_VARIABLES). soil_moisture has no
# prepared file at all yet either way.
VARIABLES_WITH_TIMESERIES = ("rainfall", "temperature", "humidity")

# Why each variable is pending — kept in sync with docs/DATA_SOURCES.md.
# Still the honest reason for soil_moisture/elevation_dem/population/
# flood_events_extent (all still genuinely blocked); rainfall/temperature/
# humidity now have real prepared data and are resolved dynamically below
# instead of being forced pending unconditionally.
PENDING_SOURCE_NOTES = {
    "rainfall": "IMD RF25 prepared series not found at data/processed/timeseries/rainfall.csv (see docs/DATA_SOURCES.md)",
    "temperature": "ERA5-Land prepared series not found at data/processed/timeseries/temperature.csv (see docs/DATA_SOURCES.md)",
    "humidity": "ERA5-Land/CDS prepared series not found at data/processed/timeseries/humidity.csv (see docs/DATA_SOURCES.md)",
    "soil_moisture": "satellite source undecided — MOSDAC SWI is a candidate only, not finalized; see docs/DECISIONS.md",
    "elevation_dem": "OpenTopography SRTM GL1 (access-pending: needs free OPENTOPOGRAPHY_API_KEY; see docs/DATA_SOURCES.md)",
    "population": "WorldPop (access-pending: full 531MB-1.8GB download not yet performed; see docs/DATA_SOURCES.md)",
    "flood_events_extent": "Global Flood Database via GEE (unverified: Mumbai coverage in candidate dataset unconfirmed; see docs/DATA_SOURCES.md)",
}


def _sidecar_provenance(variable: str) -> dict:
    """Reads source/dataset citation straight from the SAME .meta.json
    sidecar `preparation/` already writes for this variable -- no second
    provenance system, and honestly empty (not guessed) if the sidecar
    is absent or unreadable.
    """
    meta_path = TIMESERIES_DIR / f"{variable}.csv.meta.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _observed_state_record(unit_id: str, variable: str) -> StateRecord:
    """The real current OBSERVED state for `variable`: AVAILABLE with the
    latest real value from its prepared time series if one validates
    (same `ml.dataset.load_variable_timeseries` validation every other
    consumer of this contract uses -- no separate readiness check
    invented here), otherwise honestly PENDING. Never writes a
    `predicted` record and never touches any existing predicted state --
    this function only ever constructs `state_type=OBSERVED`.
    """
    if variable in VARIABLES_WITH_TIMESERIES:
        try:
            series = load_variable_timeseries(variable)
        except DataUnavailableError:
            series = None
        if series is not None and len(series) > 0:
            meta = _sidecar_provenance(variable)
            latest_date = series.index.max()
            latest_value = float(series.loc[latest_date])
            return StateRecord(
                unit_id=unit_id,
                variable=variable,
                state_type=StateType.OBSERVED,
                status=StateStatus.AVAILABLE,
                timestamp=str(latest_date.date()),
                value=latest_value,
                unit_of_measure=meta.get("unit_of_measure"),
                source=meta.get("source", f"prepared series at {TIMESERIES_DIR / (variable + '.csv')}"),
                dataset=meta.get("dataset_id", variable),
                processing_version=f"{len(series)}_observations_through_{latest_date.date()}",
            )

    return StateRecord(
        unit_id=unit_id,
        variable=variable,
        state_type=StateType.OBSERVED,
        status=StateStatus.PENDING,
        value=None,
        source=PENDING_SOURCE_NOTES[variable],
    )


def run(db_path=None) -> dict:
    twin = TwinState(db_path) if db_path else TwinState()
    try:
        aoi = load_aoi_spatial_unit()
        twin.register_spatial_unit(aoi)

        if aoi.area_km2 is not None:
            twin.upsert_state(StateRecord(
                unit_id=aoi.unit_id,
                variable="area_km2",
                state_type=StateType.DERIVED,
                status=StateStatus.AVAILABLE,
                value=aoi.area_km2,
                unit_of_measure="km2",
                source="computed from observed boundary geometry (EPSG:32643 area calc)",
                dataset="mumbai_boundary_osm",
                processing_version="phase2",
            ))

        for variable in APPROVED_VARIABLES:
            twin.upsert_state(_observed_state_record(aoi.unit_id, variable))

        return twin.get_full_twin_state(aoi.unit_id)
    finally:
        twin.close()


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
