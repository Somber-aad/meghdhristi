"""Digital Twin update/retrieval interface.

Deliberately simple: register a spatial unit once, then upsert/get state
records for it. No continuous ingestion, no scheduling — a future
preparation pipeline run calls this directly.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from digital_twin.db import DEFAULT_DB_PATH, connect
from digital_twin.models import SpatialUnit, StateRecord, StateStatus, StateType


class TwinState:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self._conn = connect(db_path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def register_spatial_unit(self, unit: SpatialUnit) -> None:
        self._conn.execute(
            """
            INSERT INTO spatial_units (unit_id, kind, geometry_geojson, crs, bbox, area_km2, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(unit_id) DO UPDATE SET
                kind = excluded.kind,
                geometry_geojson = excluded.geometry_geojson,
                crs = excluded.crs,
                bbox = excluded.bbox,
                area_km2 = excluded.area_km2
            """,
            (
                unit.unit_id,
                unit.kind,
                unit.geometry_geojson,
                unit.crs,
                json.dumps(list(unit.bbox)) if unit.bbox else None,
                unit.area_km2,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()

    def get_spatial_unit(self, unit_id: str) -> dict:
        row = self._conn.execute(
            "SELECT * FROM spatial_units WHERE unit_id = ?", (unit_id,)
        ).fetchone()
        return dict(row) if row else None

    def upsert_state(self, record: StateRecord) -> None:
        known_units = {
            r["unit_id"] for r in self._conn.execute("SELECT unit_id FROM spatial_units")
        }
        if record.unit_id not in known_units:
            raise ValueError(f"Unknown spatial unit '{record.unit_id}' — register it first")

        state_type = StateType(record.state_type)  # raises ValueError if invalid
        status = StateStatus(record.status)

        if status == StateStatus.AVAILABLE and record.value is None:
            raise ValueError("status=available requires a non-null value")
        if status != StateStatus.AVAILABLE and record.value is not None:
            raise ValueError(
                f"status={status.value} must not carry a value (got {record.value}) — "
                "missing data must stay explicitly missing, not look like a real reading"
            )

        self._conn.execute(
            """
            INSERT INTO state_records
                (unit_id, variable, state_type, status, timestamp, value,
                 unit_of_measure, source, dataset, processing_version, inserted_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.unit_id, record.variable, state_type.value, status.value,
                record.timestamp, record.value, record.unit_of_measure, record.source,
                record.dataset, record.processing_version,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self._conn.commit()

    def get_latest_state(self, unit_id: str) -> dict:
        """Latest record per variable for a spatial unit."""
        rows = self._conn.execute(
            """
            SELECT * FROM state_records
            WHERE unit_id = ? AND id IN (
                SELECT MAX(id) FROM state_records WHERE unit_id = ? GROUP BY variable
            )
            ORDER BY variable
            """,
            (unit_id, unit_id),
        ).fetchall()
        return {row["variable"]: dict(row) for row in rows}

    def get_full_twin_state(self, unit_id: str) -> dict:
        unit = self.get_spatial_unit(unit_id)
        if not unit:
            return None
        return {"spatial_unit": unit, "variables": self.get_latest_state(unit_id)}
