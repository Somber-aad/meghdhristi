"""Digital Twin state model — lightweight dataclasses.

Mirrors what a future PostgreSQL/PostGIS schema would hold:
spatial_units (geometry + CRS) and state_records (one row per
variable/timestamp/spatial-unit value). See db.py for why SQLite is
used for now — the shape here is deliberately relational so a later
migration is a storage-layer swap, not a redesign.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class StateType(str, Enum):
    OBSERVED = "observed"    # data actually obtained from a source
    DERIVED = "derived"      # calculated from observed data
    PREDICTED = "predicted"  # future ML model output
    HAZARD = "hazard"        # future flood-hazard output
    RISK = "risk"            # future population/risk output


class StateStatus(str, Enum):
    AVAILABLE = "available"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


# The 7 approved MVP variables (see docs/PROJECT_CONTEXT.md) — no others
# may be added without explicit project-owner approval.
APPROVED_VARIABLES = (
    "rainfall",
    "temperature",
    "humidity",
    "soil_moisture",
    "elevation_dem",
    "population",
    "flood_events_extent",
)


@dataclass
class SpatialUnit:
    unit_id: str
    kind: str  # "aoi" | "grid_cell" (future, once a grid is finalized) | "test_fixture"
    geometry_geojson: str
    crs: str
    bbox: Optional[tuple] = None
    area_km2: Optional[float] = None


@dataclass
class StateRecord:
    unit_id: str
    variable: str
    state_type: StateType
    status: StateStatus
    timestamp: Optional[str] = None
    value: Optional[float] = None
    unit_of_measure: Optional[str] = None
    source: Optional[str] = None
    dataset: Optional[str] = None
    processing_version: Optional[str] = None
