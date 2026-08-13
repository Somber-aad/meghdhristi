"""SQLite-backed storage for the Digital Twin.

Deliberately lightweight for Phase 3 (stdlib `sqlite3`, zero new
dependency) rather than standing up PostgreSQL/PostGIS before it's
needed. The schema is normalized/relational on purpose: `spatial_units`
holds one geometry per spatial unit (GeoJSON text for now — a straight
swap to a real PostGIS `geometry(Polygon,4326)` column later) and
`state_records` holds one row per variable/timestamp/unit value. When
concurrent writers, real spatial queries (ST_Intersects etc.), or a
finalized multi-cell grid make SQLite insufficient, migrate this to the
project's existing Postgres/PostGIS Docker service — the table shapes
carry over directly. See docs/DECISIONS.md.
"""
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("data/processed/digital_twin.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS spatial_units (
    unit_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    geometry_geojson TEXT NOT NULL,
    crs TEXT NOT NULL,
    bbox TEXT,
    area_km2 REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS state_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unit_id TEXT NOT NULL REFERENCES spatial_units(unit_id),
    variable TEXT NOT NULL,
    state_type TEXT NOT NULL,
    status TEXT NOT NULL,
    timestamp TEXT,
    value REAL,
    unit_of_measure TEXT,
    source TEXT,
    dataset TEXT,
    processing_version TEXT,
    inserted_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_state_unit_var ON state_records(unit_id, variable);
"""


def connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn
