import tempfile
import unittest
from pathlib import Path

from digital_twin.models import SpatialUnit, StateStatus, StateType
from digital_twin.predictions import prediction_to_state_record
from digital_twin.state import TwinState

SYNTHETIC_UNIT = SpatialUnit(
    unit_id="TEST_FIXTURE_unit",
    kind="test_fixture",
    geometry_geojson='{"type": "Polygon", "coordinates": []}',
    crs="EPSG:4326",
)

SAMPLE_PREDICTION = {
    "prediction_mm": 12.3456,
    "unit": "mm",
    "forecast_date": "2025-01-01",
    "model_run_id": "20260815T102628201497Z",
    "model_experiment": "experiment_6_log_amount_stage2",
}


class TestPredictionToStateRecord(unittest.TestCase):
    def test_maps_all_prediction_metadata(self):
        record = prediction_to_state_record(SAMPLE_PREDICTION, unit_id="greater_mumbai_aoi")
        self.assertEqual(record.unit_id, "greater_mumbai_aoi")
        self.assertEqual(record.variable, "rainfall")
        self.assertEqual(record.state_type, StateType.PREDICTED)
        self.assertEqual(record.status, StateStatus.AVAILABLE)
        self.assertEqual(record.value, 12.3456)
        self.assertEqual(record.unit_of_measure, "mm")
        self.assertEqual(record.timestamp, "2025-01-01")
        self.assertIn("20260815T102628201497Z", record.source)
        self.assertIn("experiment_6_log_amount_stage2", record.source)
        self.assertEqual(record.processing_version, "20260815T102628201497Z")

    def test_missing_required_field_raises(self):
        incomplete = {k: v for k, v in SAMPLE_PREDICTION.items() if k != "model_run_id"}
        with self.assertRaises(ValueError):
            prediction_to_state_record(incomplete, unit_id="greater_mumbai_aoi")

    def test_custom_variable_name(self):
        record = prediction_to_state_record(
            SAMPLE_PREDICTION, unit_id="greater_mumbai_aoi", variable="rainfall_forecast_t1"
        )
        self.assertEqual(record.variable, "rainfall_forecast_t1")


class TestObservedVsPredictedSeparationInTheTwin(unittest.TestCase):
    """Verifies the real behaviour of persisting a mapped prediction
    against the actual TwinState — including the collision this module's
    docstring warns about, so the caveat is enforced by a test rather
    than only documented in prose.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "twin.sqlite"
        self.twin = TwinState(self.db_path)
        self.twin.register_spatial_unit(SYNTHETIC_UNIT)

    def tearDown(self):
        self.twin.close()
        self._tmpdir.cleanup()

    def test_predicted_record_under_a_distinct_variable_coexists_with_observed_pending(self):
        from digital_twin.models import StateRecord

        self.twin.upsert_state(StateRecord(
            unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall",
            state_type=StateType.OBSERVED, status=StateStatus.PENDING, value=None,
            source="no observed feed yet",
        ))

        prediction_record = prediction_to_state_record(
            SAMPLE_PREDICTION, unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall_forecast_t1"
        )
        self.twin.upsert_state(prediction_record)

        state = self.twin.get_full_twin_state(SYNTHETIC_UNIT.unit_id)
        self.assertEqual(state["variables"]["rainfall"]["status"], "pending")
        self.assertIsNone(state["variables"]["rainfall"]["value"])
        self.assertEqual(state["variables"]["rainfall_forecast_t1"]["status"], "available")
        self.assertEqual(state["variables"]["rainfall_forecast_t1"]["state_type"], "predicted")
        self.assertEqual(state["variables"]["rainfall_forecast_t1"]["value"], 12.3456)

    def test_publishing_a_prediction_under_the_SAME_variable_name_as_observed_replaces_it_in_the_latest_view(self):
        """Documents, via a real assertion, exactly why
        `digital_twin/predictions.py` refuses to publish under the
        `rainfall` variable name automatically: the Twin's "latest
        state" is keyed by (unit_id, variable) alone, with no state_type
        dimension, so a later PREDICTED write for the same variable name
        becomes the new "latest" and the OBSERVED/PENDING marker is no
        longer what `get_full_twin_state` returns for that key.
        """
        from digital_twin.models import StateRecord

        self.twin.upsert_state(StateRecord(
            unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall",
            state_type=StateType.OBSERVED, status=StateStatus.PENDING, value=None,
            source="no observed feed yet",
        ))

        prediction_record = prediction_to_state_record(
            SAMPLE_PREDICTION, unit_id=SYNTHETIC_UNIT.unit_id, variable="rainfall"
        )
        self.twin.upsert_state(prediction_record)

        state = self.twin.get_full_twin_state(SYNTHETIC_UNIT.unit_id)
        # The "latest" rainfall record is now the prediction, not the
        # observed/pending marker — this is the collision to avoid in
        # any future live-publish path.
        self.assertEqual(state["variables"]["rainfall"]["state_type"], "predicted")
        self.assertEqual(state["variables"]["rainfall"]["value"], 12.3456)


if __name__ == "__main__":
    unittest.main()
