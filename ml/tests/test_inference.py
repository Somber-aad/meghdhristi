"""Tests for ml/inference.py — the XGBoost inference service.

Tests model loading, feature ordering, input validation, determinism,
and prediction units.  Uses the REAL persisted Experiment 6 artifact
on disk (read-only — never modifies it).
"""
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import xgboost as xgb

from ml.inference import (
    FEATURE_COLUMNS,
    N_REQUIRED_LAGS,
    InferenceError,
    RainfallModel,
    latest_source_observations,
    load_latest_model,
    load_model_by_run_id,
    predict_latest,
    run_scenario,
)
from ml.persistence import MODELS_DIR


class TestLoadLatestModel(unittest.TestCase):
    """Tests that the model-loading machinery works against the real
    artifact directory."""

    def test_load_latest_model_succeeds(self):
        model = load_latest_model()
        self.assertIsInstance(model, RainfallModel)
        self.assertTrue(model.run_id)
        self.assertTrue(model.experiment)

    def test_load_latest_is_experiment_6(self):
        model = load_latest_model()
        self.assertEqual(model.experiment, "experiment_6_log_amount_stage2")
        self.assertTrue(model.is_two_stage)

    def test_load_by_run_id(self):
        model = load_model_by_run_id("20260815T102628201497Z")
        self.assertEqual(model.run_id, "20260815T102628201497Z")
        self.assertEqual(model.experiment, "experiment_6_log_amount_stage2")

    def test_load_nonexistent_run_id_raises(self):
        with self.assertRaises(InferenceError):
            load_model_by_run_id("nonexistent_run_id")

    def test_load_nonexistent_variable_raises(self):
        with self.assertRaises(InferenceError):
            load_latest_model(variable="nonexistent_variable")


class TestFeatureOrdering(unittest.TestCase):
    """Ensures the model's expected feature columns match the inference
    service's FEATURE_COLUMNS constant."""

    def test_feature_columns_match_metadata(self):
        model = load_latest_model()
        self.assertEqual(model.feature_columns, FEATURE_COLUMNS)

    def test_feature_columns_are_9(self):
        self.assertEqual(len(FEATURE_COLUMNS), 9)
        self.assertEqual(FEATURE_COLUMNS[:7], [f"lag_{i}" for i in range(1, 8)])
        self.assertEqual(FEATURE_COLUMNS[7], "day_of_year")
        self.assertEqual(FEATURE_COLUMNS[8], "month")


class TestInputValidation(unittest.TestCase):
    """Tests that invalid inputs are cleanly rejected."""

    def setUp(self):
        self.model = load_latest_model()
        self.valid_observations = [0.0, 1.5, 3.2, 0.0, 10.0, 0.5, 2.0]
        self.valid_date = date(2025, 7, 15)

    def test_insufficient_history_rejected(self):
        with self.assertRaises(InferenceError) as ctx:
            self.model.predict_t_plus_1([1.0, 2.0, 3.0], self.valid_date)
        self.assertIn("at least 7", str(ctx.exception))

    def test_empty_observations_rejected(self):
        with self.assertRaises(InferenceError):
            self.model.predict_t_plus_1([], self.valid_date)

    def test_none_observations_rejected(self):
        with self.assertRaises(InferenceError):
            self.model.predict_t_plus_1(None, self.valid_date)

    def test_nan_observation_rejected(self):
        obs = [0.0, 1.5, float("nan"), 0.0, 10.0, 0.5, 2.0]
        with self.assertRaises(InferenceError) as ctx:
            self.model.predict_t_plus_1(obs, self.valid_date)
        self.assertIn("null/NaN", str(ctx.exception))

    def test_negative_observation_rejected(self):
        obs = [0.0, 1.5, -3.0, 0.0, 10.0, 0.5, 2.0]
        with self.assertRaises(InferenceError) as ctx:
            self.model.predict_t_plus_1(obs, self.valid_date)
        self.assertIn("negative", str(ctx.exception))

    def test_non_numeric_observation_rejected(self):
        obs = [0.0, "abc", 3.2, 0.0, 10.0, 0.5, 2.0]
        with self.assertRaises(InferenceError):
            self.model.predict_t_plus_1(obs, self.valid_date)

    def test_invalid_forecast_date_rejected(self):
        with self.assertRaises(InferenceError):
            self.model.predict_t_plus_1(self.valid_observations, "2025-07-15")


class TestDeterministicInference(unittest.TestCase):
    """Same inputs must produce exactly the same output."""

    def test_repeated_predictions_identical(self):
        model = load_latest_model()
        obs = [0.0, 2.5, 15.0, 3.0, 0.0, 8.2, 1.5]
        forecast = date(2025, 8, 1)

        result1 = model.predict_t_plus_1(obs, forecast)
        result2 = model.predict_t_plus_1(obs, forecast)

        self.assertEqual(result1["prediction_mm"], result2["prediction_mm"])
        self.assertEqual(result1["feature_vector"], result2["feature_vector"])

    def test_different_inputs_may_differ(self):
        model = load_latest_model()
        obs_dry = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        obs_wet = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        forecast = date(2025, 7, 15)

        result_dry = model.predict_t_plus_1(obs_dry, forecast)
        result_wet = model.predict_t_plus_1(obs_wet, forecast)

        # We can't assert they differ (model might coincidentally
        # produce the same value), but we can assert both are valid.
        self.assertIsNotNone(result_dry["prediction_mm"])
        self.assertIsNotNone(result_wet["prediction_mm"])


class TestPredictionUnitsAndMetadata(unittest.TestCase):
    """Prediction output contract checks."""

    def setUp(self):
        self.model = load_latest_model()
        self.result = self.model.predict_t_plus_1(
            [0.0, 5.0, 12.0, 0.0, 3.0, 0.0, 1.0],
            date(2025, 6, 20),
        )

    def test_prediction_unit_is_mm(self):
        self.assertEqual(self.result["unit"], "mm")

    def test_prediction_is_non_negative(self):
        self.assertGreaterEqual(self.result["prediction_mm"], 0.0)

    def test_metadata_includes_model_identity(self):
        self.assertIn("model_run_id", self.result)
        self.assertIn("model_experiment", self.result)
        self.assertEqual(self.result["model_experiment"], "experiment_6_log_amount_stage2")

    def test_state_type_is_predicted(self):
        self.assertEqual(self.result["state_type"], "predicted")

    def test_forecast_date_in_result(self):
        self.assertEqual(self.result["forecast_date"], "2025-06-20")

    def test_two_stage_metadata_present(self):
        self.assertIn("wet_probability", self.result)
        self.assertIn("decision_threshold", self.result)
        self.assertEqual(self.result["model_type"], "two_stage")

    def test_feature_vector_has_correct_keys(self):
        fv = self.result["feature_vector"]
        self.assertEqual(sorted(fv.keys()), sorted(FEATURE_COLUMNS))


class TestFeatureImportance(unittest.TestCase):
    """Tests feature importance extraction."""

    def test_feature_importance_returns_dict(self):
        model = load_latest_model()
        importance = model.get_feature_importance()
        self.assertIn("stage1_occurrence", importance)
        self.assertIn("stage2_amount", importance)
        self.assertIn("importance_type", importance)
        self.assertEqual(importance["importance_type"], "weight")

    def test_feature_importance_gain(self):
        model = load_latest_model()
        importance = model.get_feature_importance(importance_type="gain")
        self.assertEqual(importance["importance_type"], "gain")

    def test_invalid_importance_type_raises(self):
        model = load_latest_model()
        with self.assertRaises(InferenceError):
            model.get_feature_importance(importance_type="invalid")


class TestMoreThanSevenObservations(unittest.TestCase):
    """When given more than 7 observations, only the last 7 are used."""

    def test_extra_observations_uses_last_seven(self):
        model = load_latest_model()
        obs_long = [100.0, 200.0, 300.0, 0.0, 5.0, 12.0, 0.0, 3.0, 0.0, 1.0]
        obs_short = obs_long[-7:]  # last 7

        result_long = model.predict_t_plus_1(obs_long, date(2025, 6, 20))
        result_short = model.predict_t_plus_1(obs_short, date(2025, 6, 20))

        self.assertEqual(result_long["prediction_mm"], result_short["prediction_mm"])


class TestLatestSourceObservations(unittest.TestCase):
    """Tests the "current" observation window read from the model's own
    recorded source series."""

    def test_reads_from_the_models_own_source_series(self):
        model = load_latest_model()
        obs = latest_source_observations(model)
        self.assertEqual(len(obs["recent_observations"]), N_REQUIRED_LAGS)
        self.assertEqual(obs["source_timeseries"], model.metadata["source_timeseries"])

    def test_forecast_date_is_one_day_past_last_observed(self):
        model = load_latest_model()
        obs = latest_source_observations(model)
        self.assertEqual(
            obs["forecast_date"], obs["last_observed_date"] + timedelta(days=1)
        )

    def test_is_deterministic(self):
        model = load_latest_model()
        obs1 = latest_source_observations(model)
        obs2 = latest_source_observations(model)
        self.assertEqual(obs1["recent_observations"], obs2["recent_observations"])
        self.assertEqual(obs1["forecast_date"], obs2["forecast_date"])


class TestPredictLatest(unittest.TestCase):
    """Tests the end-to-end "current" T+1 prediction."""

    def test_predict_latest_returns_prediction(self):
        model = load_latest_model()
        result = predict_latest(model)
        self.assertIn("prediction_mm", result)
        self.assertGreaterEqual(result["prediction_mm"], 0.0)

    def test_predict_latest_is_labeled_not_real_time(self):
        model = load_latest_model()
        result = predict_latest(model)
        self.assertFalse(result["is_real_time"])
        self.assertIn("last_observed_date", result)

    def test_predict_latest_is_deterministic(self):
        model = load_latest_model()
        result1 = predict_latest(model)
        result2 = predict_latest(model)
        self.assertEqual(result1["prediction_mm"], result2["prediction_mm"])


class TestRunScenario(unittest.TestCase):
    """Tests the What-If (baseline vs. scenario) inference path."""

    def setUp(self):
        self.model = load_latest_model()
        self.baseline_obs = [0.0, 1.5, 3.2, 0.0, 10.0, 0.5, 2.0]
        self.forecast_date = date(2025, 7, 15)

    def test_scenario_returns_baseline_and_scenario_predictions(self):
        scenario_obs = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        result = run_scenario(self.model, self.baseline_obs, scenario_obs, self.forecast_date)
        self.assertIn("prediction_mm", result["baseline"])
        self.assertIn("prediction_mm", result["scenario"])

    def test_scenario_computes_absolute_change(self):
        scenario_obs = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        result = run_scenario(self.model, self.baseline_obs, scenario_obs, self.forecast_date)
        expected = round(
            result["scenario"]["prediction_mm"] - result["baseline"]["prediction_mm"], 4
        )
        self.assertEqual(result["absolute_change_mm"], expected)

    def test_identical_inputs_produce_zero_change(self):
        result = run_scenario(
            self.model, self.baseline_obs, list(self.baseline_obs), self.forecast_date
        )
        self.assertEqual(result["absolute_change_mm"], 0.0)

    def test_percent_change_is_none_when_baseline_is_zero(self):
        dry_baseline = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        scenario_obs = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        result = run_scenario(self.model, dry_baseline, scenario_obs, self.forecast_date)
        if result["baseline"]["prediction_mm"] == 0.0:
            self.assertIsNone(result["percent_change"])

    def test_scenario_is_labeled_non_causal(self):
        scenario_obs = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        result = run_scenario(self.model, self.baseline_obs, scenario_obs, self.forecast_date)
        self.assertFalse(result["is_causal"])

    def test_scenario_rejects_insufficient_history_in_either_window(self):
        with self.assertRaises(InferenceError):
            run_scenario(self.model, [1.0, 2.0], self.baseline_obs, self.forecast_date)
        with self.assertRaises(InferenceError):
            run_scenario(self.model, self.baseline_obs, [1.0, 2.0], self.forecast_date)

    def test_scenario_is_deterministic(self):
        scenario_obs = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        result1 = run_scenario(self.model, self.baseline_obs, scenario_obs, self.forecast_date)
        result2 = run_scenario(self.model, self.baseline_obs, scenario_obs, self.forecast_date)
        self.assertEqual(result1["absolute_change_mm"], result2["absolute_change_mm"])
        self.assertEqual(
            result1["scenario"]["prediction_mm"], result2["scenario"]["prediction_mm"]
        )

    def test_scenario_does_not_modify_persisted_model_artifact(self):
        artifact_path = Path(self.model.metadata["model_paths"]["stage2_amount_log"])
        before = artifact_path.read_bytes()
        scenario_obs = [50.0, 40.0, 30.0, 20.0, 10.0, 5.0, 60.0]
        run_scenario(self.model, self.baseline_obs, scenario_obs, self.forecast_date)
        after = artifact_path.read_bytes()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
