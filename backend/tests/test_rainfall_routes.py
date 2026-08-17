"""Integration tests for the rainfall inference routes.

Runs against the REAL persisted Experiment 6 artifact and the real
prepared timeseries files on disk (read-only — nothing here trains or
writes a model artifact or a Digital Twin record). Uses FastAPI's
TestClient, which calls the ASGI app in-process (no network, no server
process required).
"""
import unittest

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


class TestTimeseriesEndpoint(unittest.TestCase):
    def test_rainfall_timeseries_returns_observations(self):
        response = client.get("/timeseries/rainfall")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["variable"], "rainfall")
        self.assertGreater(body["count"], 0)
        self.assertEqual(len(body["observations"]), body["count"])

    def test_date_range_filter_narrows_results(self):
        response = client.get("/timeseries/rainfall", params={"from": "2024-12-25", "to": "2024-12-31"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["count"], 7)
        self.assertEqual(body["observations"][0]["date"], "2024-12-25")
        self.assertEqual(body["observations"][-1]["date"], "2024-12-31")

    def test_unsupported_variable_is_404(self):
        response = client.get("/timeseries/flood_events_extent")
        self.assertEqual(response.status_code, 404)

    def test_blocked_variable_is_503_not_fabricated(self):
        # soil_moisture has no prepared file at all (see docs/DATA_SOURCES.md).
        response = client.get("/timeseries/soil_moisture")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("observations", response.json())


class TestRainfallPredictionEndpoint(unittest.TestCase):
    def test_returns_a_real_prediction(self):
        response = client.get("/rainfall/prediction")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertGreaterEqual(body["prediction_mm"], 0.0)
        self.assertEqual(body["unit"], "mm")
        self.assertEqual(body["model_experiment"], "experiment_6_log_amount_stage2")

    def test_is_explicitly_labeled_not_real_time(self):
        response = client.get("/rainfall/prediction")
        body = response.json()
        self.assertFalse(body["is_real_time"])
        self.assertIn("last_observed_date", body)

    def test_is_deterministic_across_requests(self):
        first = client.get("/rainfall/prediction").json()
        second = client.get("/rainfall/prediction").json()
        self.assertEqual(first["prediction_mm"], second["prediction_mm"])
        self.assertEqual(first["model_run_id"], second["model_run_id"])


class TestRainfallMetricsEndpoint(unittest.TestCase):
    def test_returns_primary_metrics(self):
        response = client.get("/rainfall/metrics")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["primary"]["experiment"], "experiment_6_log_amount_stage2")
        self.assertIn("mae", body["primary"]["test_metrics"])
        self.assertIn("rmse", body["primary"]["test_metrics"])

    def test_includes_experiment_5_comparison(self):
        response = client.get("/rainfall/metrics")
        body = response.json()
        self.assertIsNotNone(body["compare_to"])
        self.assertEqual(body["compare_to"]["experiment"], "experiment_5_two_stage_historical")

    def test_note_states_experiment_6_is_not_universally_better(self):
        response = client.get("/rainfall/metrics")
        note = response.json()["note"].lower()
        self.assertIn("not universally better", note)


class TestFeatureImportanceEndpoint(unittest.TestCase):
    def test_returns_two_stage_importance(self):
        response = client.get("/rainfall/feature-importance")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("stage1_occurrence", body)
        self.assertIn("stage2_amount", body)
        self.assertEqual(body["importance_type"], "gain")

    def test_importance_type_query_param_is_respected(self):
        response = client.get("/rainfall/feature-importance", params={"importance_type": "weight"})
        self.assertEqual(response.json()["importance_type"], "weight")

    def test_invalid_importance_type_is_422(self):
        response = client.get("/rainfall/feature-importance", params={"importance_type": "bogus"})
        self.assertEqual(response.status_code, 422)


class TestScenarioEndpoint(unittest.TestCase):
    def setUp(self):
        self.valid_payload = {
            "forecast_date": "2025-07-15",
            "baseline_observations": [0.0, 1.5, 3.2, 0.0, 10.0, 0.5, 2.0],
            "scenario_observations": [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0],
        }

    def test_returns_baseline_and_scenario(self):
        response = client.post("/rainfall/scenario", json=self.valid_payload)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("prediction_mm", body["baseline"])
        self.assertIn("prediction_mm", body["scenario"])
        self.assertFalse(body["is_causal"])

    def test_absolute_and_percent_change_are_consistent(self):
        response = client.post("/rainfall/scenario", json=self.valid_payload)
        body = response.json()
        expected = round(body["scenario"]["prediction_mm"] - body["baseline"]["prediction_mm"], 4)
        self.assertEqual(body["absolute_change_mm"], expected)

    def test_scenario_is_deterministic(self):
        first = client.post("/rainfall/scenario", json=self.valid_payload).json()
        second = client.post("/rainfall/scenario", json=self.valid_payload).json()
        self.assertEqual(first["absolute_change_mm"], second["absolute_change_mm"])

    def test_wrong_length_observations_is_422(self):
        bad_payload = dict(self.valid_payload, baseline_observations=[1.0, 2.0, 3.0])
        response = client.post("/rainfall/scenario", json=bad_payload)
        self.assertEqual(response.status_code, 422)

    def test_negative_observation_is_rejected(self):
        bad_payload = dict(self.valid_payload)
        bad_payload["baseline_observations"] = [-1.0, 1.5, 3.2, 0.0, 10.0, 0.5, 2.0]
        response = client.post("/rainfall/scenario", json=bad_payload)
        self.assertEqual(response.status_code, 422)

    def test_invalid_forecast_date_is_422(self):
        bad_payload = dict(self.valid_payload, forecast_date="not-a-date")
        response = client.post("/rainfall/scenario", json=bad_payload)
        self.assertEqual(response.status_code, 422)


class TestTwinStateStillWorks(unittest.TestCase):
    """Regression check: the pre-existing Digital Twin routes must be
    unaffected by adding the rainfall router."""

    def test_default_twin_state_route_exists(self):
        response = client.get("/twin/state")
        self.assertIn(response.status_code, (200, 404))

    def test_unknown_unit_is_404(self):
        response = client.get("/twin/state/does_not_exist")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
