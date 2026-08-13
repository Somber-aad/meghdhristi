"""Bootstraps the Digital Twin with real Phase 2 data plus explicit
PENDING markers for the approved variables that have no real data yet.

Run: python -m digital_twin.cli bootstrap
"""
from digital_twin.models import APPROVED_VARIABLES, StateRecord, StateStatus, StateType
from digital_twin.state import TwinState
from digital_twin.study_area import load_aoi_spatial_unit

# Why each variable is pending — kept in sync with docs/DATA_SOURCES.md.
PENDING_SOURCE_NOTES = {
    "rainfall": "IMD Pune (access-pending: server unreachable from dev sandbox; see docs/DATA_SOURCES.md)",
    "temperature": "IMD Pune (access-pending: server unreachable from dev sandbox; see docs/DATA_SOURCES.md)",
    "humidity": "ERA5-Land/CDS (access-pending: needs free CDS_API_KEY; see docs/DATA_SOURCES.md)",
    "soil_moisture": "satellite source undecided — MOSDAC SWI is a candidate only, not finalized; see docs/DECISIONS.md",
    "elevation_dem": "OpenTopography SRTM GL1 (access-pending: needs free OPENTOPOGRAPHY_API_KEY; see docs/DATA_SOURCES.md)",
    "population": "WorldPop (access-pending: full 531MB-1.8GB download not yet performed; see docs/DATA_SOURCES.md)",
    "flood_events_extent": "Global Flood Database via GEE (unverified: Mumbai coverage in candidate dataset unconfirmed; see docs/DATA_SOURCES.md)",
}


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
            twin.upsert_state(StateRecord(
                unit_id=aoi.unit_id,
                variable=variable,
                state_type=StateType.OBSERVED,
                status=StateStatus.PENDING,
                value=None,
                source=PENDING_SOURCE_NOTES[variable],
            ))

        return twin.get_full_twin_state(aoi.unit_id)
    finally:
        twin.close()


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, default=str))
