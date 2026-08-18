"""Tests for ml/inference.py — the XGBoost inference service.

Tests model loading, feature ordering, input validation, determinism,
and prediction units.  Uses the REAL persisted Experiment 6 artifact
on disk (read-only — never modifies it) via `load_serving_model()`,
which is the production-safe selector: it picks the latest run whose
own `model.meta.json` is actually TAGGED as Experiment 6, never
whichever run directory merely happens to be newest (see
`TestLoadServingModel` below for the regression tests proving that
distinction, using synthetic fixtures only).
"""
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from ml.inference import (
    CURRENT_SERVING_EXPERIMENT,
    FEATURE_COLUMNS,
    N_REQUIRED_LAGS,
    InferenceError,
    RainfallModel,
    latest_source_observations,
    load_latest_model,
    load_model_by_run_id,
    load_serving_model,
    predict_latest,
    run_scenario,
)
from ml.features import build_supervised_frame
from ml.persistence import MODELS_DIR
from ml.tests.synthetic_fixtures import make_synthetic_daily_series
from ml.train import train_xgboost_baseline


def _real_artifact_files() -> set:
    """Every file currently under the REAL model-artifact directory —
    same snapshot-diff pattern as ml/tests/test_pipeline.py, applied
    here too since this module also touches MODELS_DIR (read-only, but
    verified rather than assumed).
    """
    return set(MODELS_DIR.rglob("*")) if MODELS_DIR.exists() else set()


class TestLoadLatestModel(unittest.TestCase):
    """Tests the generic, experiment-agnostic `load_latest_model()` —
    "whatever run directory is newest", used for inspection/debugging.
    NOT the production serving selector; see TestLoadServingModel.
    """

    def test_load_latest_model_succeeds(self):
        model = load_latest_model()
        self.assertIsInstance(model, RainfallModel)
        self.assertTrue(model.run_id)
        self.assertTrue(model.experiment)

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


class TestLoadServingModel(unittest.TestCase):
    """Regression tests for `load_serving_model()` — the
    production-safe selector that fixes the real incident where a
    stray, untagged rerun (newer than every real experiment run)
    became `load_latest_model()`'s pick and broke every rainfall route
    (see docs/CURRENT_STATE.md). Synthetic-fixture tests use an
    isolated tmp `models_dir`; the one real-data test only reads.
    """

    def test_serving_model_is_experiment_6_on_real_data(self):
        model = load_serving_model()
        self.assertEqual(model.experiment, "experiment_6_log_amount_stage2")
        self.assertEqual(model.experiment, CURRENT_SERVING_EXPERIMENT)
        self.assertTrue(model.is_two_stage)

    def test_does_not_touch_real_model_artifacts(self):
        before = _real_artifact_files()
        load_serving_model()
        after = _real_artifact_files()
        self.assertEqual(before, after)


class TestLoadServingModelSyntheticFixtures(unittest.TestCase):
    """Synthetic-directory regression tests — never read or write the
    real MODELS_DIR, so these prove the selection LOGIC in isolation
    from whatever real runs happen to exist on disk.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmpdir.name) / "models"
        self.var_dir = self.models_dir / "rainfall"
        self.var_dir.mkdir(parents=True)
        self._real_artifacts_before = _real_artifact_files()
        # A real, trivially-trained booster -- only its structural
        # validity as a loadable artifact matters here, not accuracy.
        # Reused (re-saved) across every synthetic run this class
        # writes, since only run.meta.json's "experiment" tag differs
        # between them.
        series = make_synthetic_daily_series(n_days=60)
        frame, feature_columns = build_supervised_frame(series, n_lags=5)
        self._booster = train_xgboost_baseline(
            frame[feature_columns], frame["target"], feature_columns, num_boost_round=3
        )

    def tearDown(self):
        self._tmpdir.cleanup()
        # This test class only ever writes into self._tmpdir -- assert
        # that stays true, the same backstop ml/tests/test_pipeline.py
        # uses for every test that touches model persistence.
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}",
        )

    def _write_run(self, run_id: str, experiment) -> Path:
        run_dir = self.var_dir / run_id
        run_dir.mkdir()
        meta = {"run_id": run_id, "model_path": str(run_dir / "model.json")}
        if experiment is not None:
            meta["experiment"] = experiment
        (run_dir / "model.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self._booster.save_model(str(run_dir / "model.json"))
        return run_dir

    def test_selects_the_run_tagged_as_the_designated_experiment(self):
        self._write_run("20990101T000000000000Z", experiment="experiment_6_log_amount_stage2")

        model = load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

        self.assertEqual(model.run_id, "20990101T000000000000Z")
        self.assertEqual(model.experiment, "experiment_6_log_amount_stage2")

    def test_a_newer_untagged_run_does_not_replace_the_designated_experiment(self):
        # The exact real-world shape of the incident this function
        # fixes: an untagged rerun that is lexicographically NEWER than
        # the tagged Experiment 6 run must never be selected.
        self._write_run("20990101T000000000000Z", experiment="experiment_6_log_amount_stage2")
        self._write_run("20990102T000000000000Z", experiment=None)  # newer, untagged

        model = load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

        self.assertEqual(model.run_id, "20990101T000000000000Z")

    def test_a_newer_run_tagged_with_a_different_experiment_does_not_replace_it(self):
        self._write_run("20990101T000000000000Z", experiment="experiment_6_log_amount_stage2")
        self._write_run("20990102T000000000000Z", experiment="experiment_1_univariate_rainfall")

        model = load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

        self.assertEqual(model.run_id, "20990101T000000000000Z")

    def test_a_malformed_run_does_not_break_loading_the_valid_one(self):
        self._write_run("20990101T000000000000Z", experiment="experiment_6_log_amount_stage2")
        malformed_dir = self.var_dir / "20990103T000000000000Z"
        malformed_dir.mkdir()
        (malformed_dir / "model.meta.json").write_text("{not valid json", encoding="utf-8")

        model = load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

        self.assertEqual(model.run_id, "20990101T000000000000Z")

    def test_a_run_directory_with_no_metadata_sidecar_at_all_is_skipped(self):
        self._write_run("20990101T000000000000Z", experiment="experiment_6_log_amount_stage2")
        no_meta_dir = self.var_dir / "20990104T000000000000Z"
        no_meta_dir.mkdir()

        model = load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

        self.assertEqual(model.run_id, "20990101T000000000000Z")

    def test_most_recent_matching_run_wins_among_several_tagged_runs(self):
        self._write_run("20990101T000000000000Z", experiment="experiment_6_log_amount_stage2")
        self._write_run("20990102T000000000000Z", experiment="experiment_6_log_amount_stage2")

        model = load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

        self.assertEqual(model.run_id, "20990102T000000000000Z")

    def test_no_matching_experiment_raises_inference_error_not_fallback(self):
        self._write_run("20990101T000000000000Z", experiment="experiment_1_univariate_rainfall")

        with self.assertRaises(InferenceError):
            load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

    def test_only_malformed_runs_present_raises_rather_than_guessing(self):
        malformed_dir = self.var_dir / "20990101T000000000000Z"
        malformed_dir.mkdir()
        (malformed_dir / "model.meta.json").write_text("{not valid json", encoding="utf-8")

        with self.assertRaises(InferenceError):
            load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")

    def test_missing_variable_directory_raises(self):
        with self.assertRaises(InferenceError):
            load_serving_model(models_dir=self.models_dir, variable="nonexistent_variable")

    def test_no_run_directories_at_all_raises(self):
        with self.assertRaises(InferenceError):
            load_serving_model(models_dir=self.models_dir, experiment="experiment_6_log_amount_stage2")


class TestFeatureOrdering(unittest.TestCase):
    """Ensures the model's expected feature columns match the inference
    service's FEATURE_COLUMNS constant."""

    def test_feature_columns_match_metadata(self):
        model = load_serving_model()
        self.assertEqual(model.feature_columns, FEATURE_COLUMNS)

    def test_feature_columns_are_9(self):
        self.assertEqual(len(FEATURE_COLUMNS), 9)
        self.assertEqual(FEATURE_COLUMNS[:7], [f"lag_{i}" for i in range(1, 8)])
        self.assertEqual(FEATURE_COLUMNS[7], "day_of_year")
        self.assertEqual(FEATURE_COLUMNS[8], "month")


class TestInputValidation(unittest.TestCase):
    """Tests that invalid inputs are cleanly rejected."""

    def setUp(self):
        self.model = load_serving_model()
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
        model = load_serving_model()
        obs = [0.0, 2.5, 15.0, 3.0, 0.0, 8.2, 1.5]
        forecast = date(2025, 8, 1)

        result1 = model.predict_t_plus_1(obs, forecast)
        result2 = model.predict_t_plus_1(obs, forecast)

        self.assertEqual(result1["prediction_mm"], result2["prediction_mm"])
        self.assertEqual(result1["feature_vector"], result2["feature_vector"])

    def test_different_inputs_may_differ(self):
        model = load_serving_model()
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
        self.model = load_serving_model()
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
        model = load_serving_model()
        importance = model.get_feature_importance()
        self.assertIn("stage1_occurrence", importance)
        self.assertIn("stage2_amount", importance)
        self.assertIn("importance_type", importance)
        self.assertEqual(importance["importance_type"], "weight")

    def test_feature_importance_gain(self):
        model = load_serving_model()
        importance = model.get_feature_importance(importance_type="gain")
        self.assertEqual(importance["importance_type"], "gain")

    def test_invalid_importance_type_raises(self):
        model = load_serving_model()
        with self.assertRaises(InferenceError):
            model.get_feature_importance(importance_type="invalid")


class TestMoreThanSevenObservations(unittest.TestCase):
    """When given more than 7 observations, only the last 7 are used."""

    def test_extra_observations_uses_last_seven(self):
        model = load_serving_model()
        obs_long = [100.0, 200.0, 300.0, 0.0, 5.0, 12.0, 0.0, 3.0, 0.0, 1.0]
        obs_short = obs_long[-7:]  # last 7

        result_long = model.predict_t_plus_1(obs_long, date(2025, 6, 20))
        result_short = model.predict_t_plus_1(obs_short, date(2025, 6, 20))

        self.assertEqual(result_long["prediction_mm"], result_short["prediction_mm"])


class TestLatestSourceObservations(unittest.TestCase):
    """Tests the "current" observation window read from the model's own
    recorded source series."""

    def test_reads_from_the_models_own_source_series(self):
        model = load_serving_model()
        obs = latest_source_observations(model)
        self.assertEqual(len(obs["recent_observations"]), N_REQUIRED_LAGS)
        self.assertEqual(obs["source_timeseries"], model.metadata["source_timeseries"])

    def test_forecast_date_is_one_day_past_last_observed(self):
        model = load_serving_model()
        obs = latest_source_observations(model)
        self.assertEqual(
            obs["forecast_date"], obs["last_observed_date"] + timedelta(days=1)
        )

    def test_is_deterministic(self):
        model = load_serving_model()
        obs1 = latest_source_observations(model)
        obs2 = latest_source_observations(model)
        self.assertEqual(obs1["recent_observations"], obs2["recent_observations"])
        self.assertEqual(obs1["forecast_date"], obs2["forecast_date"])


class TestPredictLatest(unittest.TestCase):
    """Tests the end-to-end "current" T+1 prediction."""

    def test_predict_latest_returns_prediction(self):
        model = load_serving_model()
        result = predict_latest(model)
        self.assertIn("prediction_mm", result)
        self.assertGreaterEqual(result["prediction_mm"], 0.0)

    def test_predict_latest_is_labeled_not_real_time(self):
        model = load_serving_model()
        result = predict_latest(model)
        self.assertFalse(result["is_real_time"])
        self.assertIn("last_observed_date", result)

    def test_predict_latest_is_deterministic(self):
        model = load_serving_model()
        result1 = predict_latest(model)
        result2 = predict_latest(model)
        self.assertEqual(result1["prediction_mm"], result2["prediction_mm"])


class TestRunScenario(unittest.TestCase):
    """Tests the What-If (baseline vs. scenario) inference path."""

    def setUp(self):
        self.model = load_serving_model()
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
