"""Tests for the Digital Twin prediction read-path
(GET /twin/state/{unit_id}/prediction/{variable}).

Runs against the real bootstrapped Twin state and the real persisted
rainfall model (read-only). The central property under test: this route
must NEVER write to the Twin's SQLite store, and must always keep
"observed" and "predicted" as distinct fields rather than merging or
overwriting one with the other -- see digital_twin/predictions.py's
module docstring for the exact failure mode this route exists to avoid.
"""
import unittest

from fastapi.testclient import TestClient

from backend.app.main import app
from digital_twin.state import TwinState
from digital_twin.study_area import AOI_UNIT_ID

client = TestClient(app)


class TestTwinPredictionRoute(unittest.TestCase):
    def test_unknown_spatial_unit_is_404(self):
        response = client.get("/twin/state/not_a_real_unit/prediction/rainfall")
        self.assertEqual(response.status_code, 404)

    def test_unsupported_variable_is_404_not_fabricated(self):
        response = client.get(f"/twin/state/{AOI_UNIT_ID}/prediction/soil_moisture")
        self.assertEqual(response.status_code, 404)
        self.assertNotIn("predicted", response.json())

    def test_does_not_persist_anything_to_the_twin_store(self):
        with TwinState() as twin:
            before = twin.get_latest_state(AOI_UNIT_ID)

        client.get(f"/twin/state/{AOI_UNIT_ID}/prediction/rainfall")

        with TwinState() as twin:
            after = twin.get_latest_state(AOI_UNIT_ID)

        self.assertEqual(before, after)

    def test_response_shape_when_model_available(self):
        response = client.get(f"/twin/state/{AOI_UNIT_ID}/prediction/rainfall")
        if response.status_code == 503:
            self.skipTest("No qualifying serving model currently persisted (see docs/CURRENT_STATE.md).")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["unit_id"], AOI_UNIT_ID)
        self.assertEqual(body["variable"], "rainfall")
        self.assertIn("observed", body)
        self.assertIn("predicted", body)
        predicted = body["predicted"]
        self.assertEqual(predicted["state_type"], "predicted")
        self.assertFalse(predicted["is_real_time"])
        self.assertEqual(predicted["model_experiment"], "experiment_6_log_amount_stage2")
        self.assertIn("model_run_id", predicted)
        self.assertIn("source_observation_period", predicted)
        self.assertEqual(len(predicted["source_observation_period"]), 2)

    def test_observed_and_predicted_never_collapse_into_one_value(self):
        response = client.get(f"/twin/state/{AOI_UNIT_ID}/prediction/rainfall")
        if response.status_code == 503:
            self.skipTest("No qualifying serving model currently persisted (see docs/CURRENT_STATE.md).")

        body = response.json()
        # rainfall's real bootstrapped Twin marker is observed/pending
        # (see digital_twin/bootstrap.py) -- if this ever silently reports
        # a fabricated observed value, that's the exact failure this
        # module exists to prevent.
        if body["observed"] is not None:
            self.assertIn(body["observed"]["state_type"], ("observed",))
            if body["observed"]["status"] == "pending":
                self.assertIsNone(body["observed"]["value"])

    def test_no_qualifying_model_is_503_not_fabricated(self):
        response = client.get(f"/twin/state/{AOI_UNIT_ID}/prediction/rainfall")
        if response.status_code == 200:
            self.skipTest("A qualifying serving model is currently persisted.")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("predicted", response.json())


if __name__ == "__main__":
    unittest.main()
