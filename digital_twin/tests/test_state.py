import tempfile
import unittest
from pathlib import Path

from digital_twin.models import SpatialUnit, StateRecord, StateStatus, StateType
from digital_twin.state import TwinState

SYNTHETIC_UNIT = SpatialUnit(
    unit_id="TEST_FIXTURE_unit",
    kind="test_fixture",
    geometry_geojson='{"type": "Polygon", "coordinates": []}',
    crs="EPSG:4326",
    bbox=(72.80, 18.90, 72.85, 18.95),
    area_km2=12.3,
)


class TestTwinState(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "twin.sqlite"
        self.twin = TwinState(self.db_path)

    def tearDown(self):
        self.twin.close()
        self._tmpdir.cleanup()

    def test_register_and_retrieve_spatial_unit(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        stored = self.twin.get_spatial_unit(SYNTHETIC_UNIT.unit_id)
        self.assertEqual(stored["unit_id"], SYNTHETIC_UNIT.unit_id)
        self.assertEqual(stored["area_km2"], 12.3)

    def test_upsert_available_state_and_provenance(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        self.twin.upsert_state(StateRecord(
            unit_id=SYNTHETIC_UNIT.unit_id, variable="test_var",
            state_type=StateType.OBSERVED, status=StateStatus.AVAILABLE,
            value=42.0, unit_of_measure="mm", source="synthetic test source",
            dataset="synthetic_dataset", processing_version="test-v1",
        ))
        state = self.twin.get_full_twin_state(SYNTHETIC_UNIT.unit_id)
        record = state["variables"]["test_var"]
        self.assertEqual(record["value"], 42.0)
        self.assertEqual(record["source"], "synthetic test source")
        self.assertEqual(record["dataset"], "synthetic_dataset")
        self.assertEqual(record["processing_version"], "test-v1")

    def test_pending_variable_has_no_value(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        self.twin.upsert_state(StateRecord(
            unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall",
            state_type=StateType.OBSERVED, status=StateStatus.PENDING, value=None,
            source="synthetic: source not available",
        ))
        state = self.twin.get_full_twin_state(SYNTHETIC_UNIT.unit_id)
        self.assertIsNone(state["variables"]["rainfall"]["value"])
        self.assertEqual(state["variables"]["rainfall"]["status"], "pending")

    def test_all_state_types_are_supported(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        for i, state_type in enumerate(
            [StateType.OBSERVED, StateType.DERIVED, StateType.PREDICTED, StateType.HAZARD, StateType.RISK]
        ):
            self.twin.upsert_state(StateRecord(
                unit_id=SYNTHETIC_UNIT.unit_id, variable=f"synthetic_{state_type.value}",
                state_type=state_type, status=StateStatus.AVAILABLE, value=float(i),
                source="synthetic test value — not a real prediction/hazard/risk",
            ))
        state = self.twin.get_full_twin_state(SYNTHETIC_UNIT.unit_id)
        for state_type in ["observed", "derived", "predicted", "hazard", "risk"]:
            self.assertIn(f"synthetic_{state_type}", state["variables"])
            self.assertEqual(state["variables"][f"synthetic_{state_type}"]["state_type"], state_type)

    def test_get_latest_state_returns_most_recent_per_variable(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        self.twin.upsert_state(StateRecord(
            unit_id=SYNTHETIC_UNIT.unit_id, variable="test_var", state_type=StateType.OBSERVED,
            status=StateStatus.AVAILABLE, value=1.0, source="first",
        ))
        self.twin.upsert_state(StateRecord(
            unit_id=SYNTHETIC_UNIT.unit_id, variable="test_var", state_type=StateType.OBSERVED,
            status=StateStatus.AVAILABLE, value=2.0, source="second (latest)",
        ))
        latest = self.twin.get_latest_state(SYNTHETIC_UNIT.unit_id)
        self.assertEqual(latest["test_var"]["value"], 2.0)

    def test_unknown_spatial_unit_rejected(self):
        with self.assertRaises(ValueError):
            self.twin.upsert_state(StateRecord(
                unit_id="never_registered", variable="rainfall",
                state_type=StateType.OBSERVED, status=StateStatus.PENDING,
            ))

    def test_available_status_requires_value(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        with self.assertRaises(ValueError):
            self.twin.upsert_state(StateRecord(
                unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall",
                state_type=StateType.OBSERVED, status=StateStatus.AVAILABLE, value=None,
            ))

    def test_pending_status_must_not_carry_a_value(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        with self.assertRaises(ValueError):
            self.twin.upsert_state(StateRecord(
                unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall",
                state_type=StateType.OBSERVED, status=StateStatus.PENDING, value=0.0,
            ))

    def test_invalid_state_type_rejected(self):
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)
        with self.assertRaises(ValueError):
            self.twin.upsert_state(StateRecord(
                unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall",
                state_type="not_a_real_state_type", status=StateStatus.PENDING,
            ))

    def test_get_full_twin_state_none_for_unknown_unit(self):
        self.assertIsNone(self.twin.get_full_twin_state("nope"))


if __name__ == "__main__":
    unittest.main()
