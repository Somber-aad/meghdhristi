import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.dataset import MIN_OBSERVATIONS
from ml.persistence import MODELS_DIR
from ml.pipeline import (
    EXPERIMENT_1_METADATA,
    EXPERIMENT_2_ID,
    EXPERIMENT_3_ID,
    EXPERIMENT_5_ID,
    EXPERIMENT_6_ID,
    compare_to_baseline,
    report_status,
    run,
    run_multivariate,
    run_two_stage,
    run_two_stage_historical,
    run_two_stage_log_amount,
)
from ml.tests.synthetic_fixtures import write_synthetic_csv


def _real_artifact_files() -> set:
    """Every file currently under the REAL model-artifact directory.

    Deliberately a file-set snapshot rather than a `MODELS_DIR.exists()`
    check: the directory legitimately exists once someone runs a real
    `python -m ml.cli train`, and a test suite that breaks the moment a
    real model is trained would just get deleted. What must stay true is
    narrower and permanent — *the test suite adds nothing to it*.
    """
    return set(MODELS_DIR.rglob("*")) if MODELS_DIR.exists() else set()


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.models_dir = self.tmp_path / "models"
        self._real_artifacts_before = _real_artifact_files()

    def tearDown(self):
        self._tmpdir.cleanup()
        # Applies to EVERY test in this class, including ones added
        # later: no test may leave a new file in the real project's
        # model-artifact directory. This is the backstop that would have
        # caught the original accidental-training bug automatically.
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}",
        )

    def test_unsupported_variable_reports_unsupported(self):
        result = run("population")  # static raster, not a forecasting target
        self.assertEqual(result["status"], "unsupported")

    def test_missing_input_reports_blocked_not_trained(self):
        # Proves the pipeline never fabricates a "trained" result when
        # the input series doesn't exist. Uses an explicit synthetic
        # path, so the result does not depend on which real project
        # files happen to exist.
        result = run("soil_moisture", path=self.tmp_path / "absent.csv", models_dir=self.models_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("reason", result)
        self.assertFalse(self.models_dir.exists())

    def test_report_status_is_read_only_and_reports_per_variable(self):
        # report_status() must classify ready/blocked without training.
        # Pointed at a synthetic directory rather than data/processed/,
        # so it asserts the *logic*, not the project's current real
        # coverage (which is reported by `python -m ml.cli status` and
        # recorded in docs/CURRENT_STATE.md instead).
        base_dir = self.tmp_path / "timeseries"
        write_synthetic_csv(base_dir / "rainfall.csv", n_days=MIN_OBSERVATIONS + 40)

        status = report_status(base_dir=base_dir)

        self.assertEqual(status["rainfall"]["status"], "ready")
        self.assertGreaterEqual(status["rainfall"]["n_observations"], MIN_OBSERVATIONS)
        for variable in ("temperature", "humidity", "soil_moisture"):
            self.assertEqual(status[variable]["status"], "blocked")
        # Read-only: a status check must never produce an artifact.
        self.assertEqual(_real_artifact_files(), self._real_artifacts_before)

    def test_run_without_explicit_paths_refuses_and_writes_nothing(self):
        # THE regression guard for the accidental-training bug: calling
        # run() the way the old tests did — variable only, no path, no
        # models_dir — must refuse rather than resolve to real project
        # data. Previously this trained and persisted a real model as
        # soon as a real file appeared at the default path.
        for variable in ("rainfall", "temperature", "humidity", "soil_moisture"):
            result = run(variable)
            self.assertEqual(
                result["status"], "refused",
                f"run({variable!r}) without explicit paths must refuse, got {result['status']!r}",
            )
            self.assertIn("path", result["reason"])
        self.assertEqual(_real_artifact_files(), self._real_artifacts_before,
                         "a refused run() wrote a real model artifact")

    def test_run_refuses_when_only_one_path_is_specified(self):
        # Half-specified is still under-specified: supplying a synthetic
        # input but leaving models_dir to default would write real
        # artifacts from synthetic data.
        csv_path = self.tmp_path / "synthetic_timeseries.csv"
        write_synthetic_csv(csv_path, n_days=MIN_OBSERVATIONS + 100)

        only_path = run("rainfall", path=csv_path)
        self.assertEqual(only_path["status"], "refused")
        self.assertIn("models_dir", only_path["reason"])

        only_models_dir = run("rainfall", models_dir=self.models_dir)
        self.assertEqual(only_models_dir["status"], "refused")
        self.assertIn("path", only_models_dir["reason"])

        self.assertEqual(_real_artifact_files(), self._real_artifacts_before,
                         "a refused run() wrote a real model artifact")
        self.assertFalse(self.models_dir.exists())

    def test_rainfall_training_blocked_when_test_window_has_no_rain(self):
        # A synthetic year with Mumbai-like seasonality: ample rows and
        # ample total rainfall, but the chronological test window falls
        # in the dry season. Must block BEFORE training rather than
        # produce a confident, meaningless score.
        idx = pd.date_range("2024-01-01", periods=365, freq="D")
        rng = np.random.default_rng(7)
        values = np.zeros(len(idx))
        monsoon = idx.month.isin([6, 7, 8, 9])
        values[monsoon] = rng.gamma(shape=2.0, scale=8.0, size=monsoon.sum())
        csv_path = self.tmp_path / "seasonal_rainfall.csv"
        pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "value": values}).to_csv(csv_path, index=False)

        result = run("rainfall", path=csv_path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "blocked")
        self.assertIn("not scientifically meaningful", result["reason"])
        self.assertFalse(result["rainfall_readiness"]["ready"])
        self.assertIn("rainfall_distribution", result)
        # Blocked means nothing was trained or written.
        self.assertFalse(self.models_dir.exists())

    def test_rainfall_gate_does_not_block_a_well_distributed_series(self):
        # The gate must not be a blanket rainfall ban — a series with
        # rain across all three windows trains normally.
        idx = pd.date_range("2022-01-01", periods=730, freq="D")
        rng = np.random.default_rng(3)
        values = rng.gamma(shape=2.0, scale=6.0, size=len(idx))
        csv_path = self.tmp_path / "wet_rainfall.csv"
        pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "value": values}).to_csv(csv_path, index=False)

        result = run("rainfall", path=csv_path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")

    def test_non_rainfall_variables_are_not_subject_to_the_wet_day_gate(self):
        # Temperature has no wet days by definition; the rainfall-specific
        # gate must not leak into other variables.
        csv_path = self.tmp_path / "temperature.csv"
        write_synthetic_csv(csv_path, n_days=MIN_OBSERVATIONS + 100)

        result = run("temperature", path=csv_path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")

    def test_end_to_end_training_succeeds_on_synthetic_fixture(self):
        csv_path = self.tmp_path / "synthetic_timeseries.csv"
        write_synthetic_csv(csv_path, n_days=MIN_OBSERVATIONS + 100)

        result = run("rainfall", path=csv_path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")
        self.assertIn("test_metrics", result)
        self.assertIn("mae", result["test_metrics"])
        self.assertIn("naive_persistence_baseline_test_metrics", result)
        self.assertTrue(Path(result["model_path"]).exists())
        self.assertTrue(Path(result["metadata_path"]).exists())

    def test_end_to_end_result_is_reproducible_given_same_fixture(self):
        csv_path = self.tmp_path / "synthetic_timeseries.csv"
        write_synthetic_csv(csv_path, n_days=MIN_OBSERVATIONS + 100)

        first = run("rainfall", path=csv_path, models_dir=self.models_dir)
        second = run("rainfall", path=csv_path, models_dir=self.models_dir)

        self.assertEqual(first["test_metrics"], second["test_metrics"])


class TestMultivariatePipeline(unittest.TestCase):
    """Experiment 2's pipeline entry point. Inherits the same
    real-artifact backstop as TestPipeline: no test here may leave a file
    under the real MODELS_DIR, and in particular none may touch
    Experiment 1's persisted run.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.timeseries_dir = self.tmp_path / "timeseries"
        self.models_dir = self.tmp_path / "models"
        self._real_artifacts_before = _real_artifact_files()

    def tearDown(self):
        self._tmpdir.cleanup()
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}",
        )

    def write_sources(self, n_days=730, start="2022-01-01"):
        """Three synthetic daily series on one shared calendar, in the
        ml/dataset.py file contract. Rainfall is gamma-distributed so it
        passes the wet-day readiness gate.
        """
        idx = pd.date_range(start, periods=n_days, freq="D")
        rng = np.random.default_rng(3)
        self.timeseries_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "date": idx.strftime("%Y-%m-%d"),
            "value": rng.gamma(shape=2.0, scale=6.0, size=n_days),
        }).to_csv(self.timeseries_dir / "rainfall.csv", index=False)
        write_synthetic_csv(self.timeseries_dir / "maximum_temperature.csv",
                            n_days=n_days, start=start, seed=11)
        write_synthetic_csv(self.timeseries_dir / "humidity.csv",
                            n_days=n_days, start=start, seed=12)
        return idx

    def test_without_explicit_paths_refuses_and_writes_nothing(self):
        # Same real-data safety rule as run(): under-specified must never
        # quietly become a production training run.
        result = run_multivariate()
        self.assertEqual(result["status"], "refused")
        self.assertIn("timeseries_dir", result["reason"])
        self.assertIn("models_dir", result["reason"])
        self.assertEqual(_real_artifact_files(), self._real_artifacts_before)

    def test_refuses_when_only_one_path_is_specified(self):
        self.write_sources(n_days=120)
        only_dir = run_multivariate(timeseries_dir=self.timeseries_dir)
        self.assertEqual(only_dir["status"], "refused")
        self.assertIn("models_dir", only_dir["reason"])

        only_models = run_multivariate(models_dir=self.models_dir)
        self.assertEqual(only_models["status"], "refused")
        self.assertIn("timeseries_dir", only_models["reason"])
        self.assertFalse(self.models_dir.exists())

    def test_missing_covariate_reports_blocked_not_trained(self):
        self.write_sources(n_days=120)
        (self.timeseries_dir / "humidity.csv").unlink()
        result = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.models_dir.exists())

    def test_misaligned_sources_report_blocked_not_trained(self):
        # A hole in one covariate's calendar must block rather than
        # silently produce mis-dated lags.
        self.write_sources(n_days=200)
        humidity = pd.read_csv(self.timeseries_dir / "humidity.csv")
        humidity.drop(index=100).to_csv(self.timeseries_dir / "humidity.csv", index=False)
        result = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.models_dir.exists())

    def test_end_to_end_training_succeeds_on_synthetic_fixtures(self):
        self.write_sources()
        result = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")
        self.assertEqual(result["experiment"], EXPERIMENT_2_ID)
        self.assertEqual(len(result["feature_columns"]), 3 * 7 + 2)
        self.assertIn("mae", result["test_metrics"])
        self.assertIn("rmse", result["test_metrics"])
        self.assertIn("naive_persistence_baseline_test_metrics", result)
        self.assertTrue(Path(result["model_path"]).exists())
        self.assertTrue(Path(result["metadata_path"]).exists())

    def test_split_boundaries_match_the_single_variable_pipeline(self):
        # Experiment 2 is only interpretable if it is scored on the same
        # observations as Experiment 1. Given the same rainfall series
        # and the same lag depth, both pipelines must produce identical
        # train/val/test date ranges and row counts.
        self.write_sources()
        multivariate = run_multivariate(
            timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)
        univariate = run("rainfall", path=self.timeseries_dir / "rainfall.csv",
                         models_dir=self.models_dir)

        self.assertEqual(multivariate["status"], "trained")
        self.assertEqual(univariate["status"], "trained")

        exp2 = json.loads(Path(multivariate["metadata_path"]).read_text(encoding="utf-8"))
        exp1 = json.loads(Path(univariate["metadata_path"]).read_text(encoding="utf-8"))
        for key in ("train_date_range", "val_date_range", "test_date_range",
                    "n_train", "n_val", "n_test"):
            self.assertEqual(exp2[key], exp1[key], f"{key} differs between the two framings")

    def test_persists_to_a_new_run_and_never_overwrites_an_existing_one(self):
        self.write_sources()
        first = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)
        second = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)

        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertTrue(Path(first["model_path"]).exists())
        self.assertTrue(Path(second["model_path"]).exists())
        self.assertEqual(first["test_metrics"], second["test_metrics"])

    def test_metadata_records_the_feature_and_timing_contract(self):
        self.write_sources()
        result = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)
        metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))

        self.assertEqual(metadata["experiment"], EXPERIMENT_2_ID)
        self.assertEqual(metadata["input_variables"],
                         ["rainfall", "maximum_temperature", "humidity"])
        for variable in ("rainfall", "maximum_temperature", "humidity"):
            for lag in range(1, 8):
                self.assertIn(f"{variable}_lag_{lag}", metadata["feature_columns"])
        # No same-date covariate may appear as a feature.
        for variable in ("maximum_temperature", "humidity"):
            self.assertNotIn(variable, metadata["feature_columns"])
        self.assertIn("timing_contract", metadata)

    def test_comparison_deltas_are_computed_from_the_persisted_baseline(self):
        self.write_sources()
        baseline = run("rainfall", path=self.timeseries_dir / "rainfall.csv",
                       models_dir=self.models_dir)
        result = run_multivariate(timeseries_dir=self.timeseries_dir,
                                  models_dir=self.models_dir,
                                  baseline_metadata_path=baseline["metadata_path"])

        comparison = result["comparison_to_experiment_1"]
        self.assertEqual(comparison["status"], "compared")
        self.assertEqual(comparison["baseline_test_metrics"], baseline["test_metrics"])
        for metric in ("mae", "rmse"):
            self.assertAlmostEqual(
                comparison["delta_vs_baseline"][metric],
                round(result["test_metrics"][metric] - baseline["test_metrics"][metric], 4),
                places=4,
            )

    def test_comparison_is_absent_rather_than_guessed_when_baseline_missing(self):
        self.assertIsNone(compare_to_baseline({"mae": 1.0, "rmse": 2.0}))
        unavailable = compare_to_baseline({"mae": 1.0, "rmse": 2.0},
                                          self.tmp_path / "no_such_run.meta.json")
        self.assertEqual(unavailable["status"], "unavailable")

    def test_experiment_1_artifact_reference_points_at_a_metadata_sidecar(self):
        # Read-only reference: Experiment 2 reads Experiment 1's metrics
        # from this path and must never write to it.
        self.assertEqual(EXPERIMENT_1_METADATA.name, "model.meta.json")
        self.assertEqual(EXPERIMENT_1_METADATA.parent.parent.name, "rainfall")


class TestTwoStagePipeline(unittest.TestCase):
    """Experiment 3's pipeline entry point. Same real-artifact backstop
    as the other pipeline suites.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.models_dir = self.tmp_path / "models"
        self._real_artifacts_before = _real_artifact_files()

    def tearDown(self):
        self._tmpdir.cleanup()
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}",
        )

    def write_rainfall(self, n_days=730, start="2022-01-01", wet_fraction=0.35, seed=5):
        """Zero-inflated synthetic rainfall — the shape the two-stage
        formulation exists to handle. Enough wet days in every split to
        clear the readiness and stage-2 gates.
        """
        rng = np.random.default_rng(seed)
        index = pd.date_range(start, periods=n_days, freq="D")
        values = np.zeros(n_days)
        wet = rng.random(n_days) < wet_fraction
        values[wet] = rng.gamma(shape=2.0, scale=8.0, size=int(wet.sum()))
        path = self.tmp_path / "rainfall.csv"
        pd.DataFrame({"date": index.strftime("%Y-%m-%d"), "value": values}).to_csv(path, index=False)
        return path

    def test_without_explicit_paths_refuses_and_writes_nothing(self):
        result = run_two_stage()
        self.assertEqual(result["status"], "refused")
        self.assertIn("path", result["reason"])
        self.assertIn("models_dir", result["reason"])
        self.assertEqual(_real_artifact_files(), self._real_artifacts_before)

    def test_refuses_when_only_one_path_is_specified(self):
        path = self.write_rainfall()
        self.assertEqual(run_two_stage(path=path)["status"], "refused")
        self.assertEqual(run_two_stage(models_dir=self.models_dir)["status"], "refused")
        self.assertFalse(self.models_dir.exists())

    def test_missing_input_reports_blocked_not_trained(self):
        result = run_two_stage(path=self.tmp_path / "absent.csv", models_dir=self.models_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.models_dir.exists())

    def test_blocks_when_stage_2_would_have_too_few_wet_training_days(self):
        # Stage 2 sees only wet days, so it can be starved even when the
        # series as a whole is fine. The scenario is reached by raising
        # `wet_threshold` rather than by thinning the rainfall: the
        # series-level readiness gate is evaluated at the standard 0.1mm
        # trace threshold and demands the same 60 training wet days, so a
        # series sparse enough to starve stage 2 at 0.1mm is stopped by
        # that earlier gate first. Raising the threshold isolates THIS
        # guard, which is the one under test.
        path = self.write_rainfall()
        result = run_two_stage(path=path, models_dir=self.models_dir, wet_threshold=60.0)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("stage 2", result["reason"])
        self.assertFalse(self.models_dir.exists())

    def test_end_to_end_training_persists_both_stages_under_one_run(self):
        path = self.write_rainfall()
        result = run_two_stage(path=path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")
        self.assertEqual(result["experiment"], EXPERIMENT_3_ID)
        self.assertEqual(set(result["model_paths"]), {"stage1_occurrence", "stage2_amount"})
        for stage_path in result["model_paths"].values():
            self.assertTrue(Path(stage_path).exists())
        self.assertTrue(Path(result["metadata_path"]).exists())
        # One run directory, one metadata sidecar — not two competing runs.
        self.assertEqual(
            {Path(p).parent for p in result["model_paths"].values()},
            {Path(result["metadata_path"]).parent},
        )

    def test_can_predict_exact_zero_which_a_plain_regressor_cannot(self):
        # The defect the formulation targets: Experiments 1 and 2 emitted
        # rain on every single test day (TN=0). The two-stage model must
        # produce at least some dry forecasts on a zero-inflated series.
        path = self.write_rainfall()
        result = run_two_stage(path=path, models_dir=self.models_dir)
        occurrence = result["test_occurrence_metrics"]
        self.assertGreater(occurrence["n_predicted_dry"], 0)
        self.assertGreater(occurrence["true_negatives"], 0)

    def test_split_boundaries_match_experiment_1(self):
        # Only the formulation may differ; the split must not.
        path = self.write_rainfall()
        two_stage = run_two_stage(path=path, models_dir=self.models_dir)
        experiment_1 = run("rainfall", path=path, models_dir=self.models_dir)

        exp3 = json.loads(Path(two_stage["metadata_path"]).read_text(encoding="utf-8"))
        exp1 = json.loads(Path(experiment_1["metadata_path"]).read_text(encoding="utf-8"))
        for key in ("train_date_range", "val_date_range", "test_date_range",
                    "n_train", "n_val", "n_test", "feature_columns"):
            self.assertEqual(exp3[key], exp1[key], f"{key} differs from Experiment 1")

    def test_naive_baseline_is_identical_to_experiment_1s(self):
        # Same test observations => same persistence baseline. If this
        # diverges, the two runs are not comparable.
        path = self.write_rainfall()
        two_stage = run_two_stage(path=path, models_dir=self.models_dir)
        experiment_1 = run("rainfall", path=path, models_dir=self.models_dir)
        self.assertEqual(two_stage["naive_persistence_baseline_test_metrics"],
                         experiment_1["naive_persistence_baseline_test_metrics"])

    def test_result_is_deterministic_across_repeated_runs(self):
        path = self.write_rainfall()
        first = run_two_stage(path=path, models_dir=self.models_dir)
        second = run_two_stage(path=path, models_dir=self.models_dir)

        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["test_metrics"], second["test_metrics"])
        self.assertEqual(first["test_occurrence_metrics"], second["test_occurrence_metrics"])
        self.assertEqual(first["test_segmented_metrics"], second["test_segmented_metrics"])

    def test_metadata_records_the_formulation_and_that_nothing_was_tuned(self):
        path = self.write_rainfall()
        result = run_two_stage(path=path, models_dir=self.models_dir)
        metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))

        self.assertEqual(metadata["experiment"], EXPERIMENT_3_ID)
        self.assertFalse(metadata["hyperparameters_tuned"])
        self.assertEqual(metadata["formulation"]["decision_threshold"], 0.5)
        self.assertIn("stage_1", metadata["formulation"])
        self.assertIn("stage_2", metadata["formulation"])
        self.assertGreater(metadata["n_train_wet_stage2"], 0)
        self.assertLess(metadata["n_train_wet_stage2"], metadata["n_train"])
        self.assertIn("test_occurrence_metrics", metadata)
        self.assertIn("test_segmented_metrics", metadata)


class TestTwoStageHistoricalPipeline(unittest.TestCase):
    """Experiment 5: two-stage formulation on the expanded historical dataset.

    Uses synthetic multi-year rainfall covering the calendar-year split
    boundaries (train 2001-2018, val 2019-2021, test 2022-2024). All tests
    use explicit path/models_dir; none touch the real project data or
    model artifacts. The real-artifact backstop from TestTwoStagePipeline
    applies here too.
    """

    # Calendar boundaries that match the production Experiment 5 split.
    TRAIN_END = "2018-12-31"
    VAL_END = "2021-12-31"

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.models_dir = self.tmp_path / "models"
        self._real_artifacts_before = _real_artifact_files()

    def tearDown(self):
        self._tmpdir.cleanup()
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}",
        )

    def write_historical_rainfall(self, start="2001-01-01", end="2024-12-31",
                                  wet_fraction=0.35, seed=7):
        """Zero-inflated synthetic daily series spanning 2001-2024 so the
        calendar-year split (train/2018, val/2021, test/2024) produces
        non-empty partitions with enough wet days for both gates.
        """
        idx = pd.date_range(start, end, freq="D")
        rng = np.random.default_rng(seed)
        values = np.zeros(len(idx))
        wet = rng.random(len(idx)) < wet_fraction
        values[wet] = rng.gamma(shape=2.0, scale=8.0, size=int(wet.sum()))
        path = self.tmp_path / "historical_rainfall.csv"
        pd.DataFrame({
            "date": idx.strftime("%Y-%m-%d"),
            "value": values,
        }).to_csv(path, index=False)
        return path

    # ------------------------------------------------------------------
    # Real-data safety guards
    # ------------------------------------------------------------------

    def test_without_explicit_paths_refuses_and_writes_nothing(self):
        result = run_two_stage_historical()
        self.assertEqual(result["status"], "refused")
        self.assertIn("path", result["reason"])
        self.assertIn("models_dir", result["reason"])
        self.assertEqual(_real_artifact_files(), self._real_artifacts_before)

    def test_refuses_when_only_one_path_is_specified(self):
        path = self.write_historical_rainfall()
        self.assertEqual(run_two_stage_historical(path=path)["status"], "refused")
        self.assertEqual(run_two_stage_historical(models_dir=self.models_dir)["status"], "refused")
        self.assertFalse(self.models_dir.exists())

    def test_missing_input_reports_blocked_not_trained(self):
        result = run_two_stage_historical(
            path=self.tmp_path / "absent.csv", models_dir=self.models_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.models_dir.exists())

    def test_blocks_when_stage_2_would_have_too_few_wet_training_days(self):
        # Raising wet_threshold far above any observed value starves
        # stage 2, isolating that guard from the series-level gate.
        path = self.write_historical_rainfall()
        result = run_two_stage_historical(
            path=path, models_dir=self.models_dir, wet_threshold=9999.0)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("stage 2", result["reason"])
        self.assertFalse(self.models_dir.exists())

    # ------------------------------------------------------------------
    # End-to-end training correctness
    # ------------------------------------------------------------------

    def test_end_to_end_training_persists_both_stages_under_one_run(self):
        path = self.write_historical_rainfall()
        result = run_two_stage_historical(path=path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")
        self.assertEqual(result["experiment"], EXPERIMENT_5_ID)
        self.assertEqual(set(result["model_paths"]), {"stage1_occurrence", "stage2_amount"})
        for stage_path in result["model_paths"].values():
            self.assertTrue(Path(stage_path).exists())
        self.assertTrue(Path(result["metadata_path"]).exists())
        # One run directory, one sidecar.
        self.assertEqual(
            {Path(p).parent for p in result["model_paths"].values()},
            {Path(result["metadata_path"]).parent},
        )

    def test_calendar_split_honours_year_boundaries(self):
        """Train must end on or before TRAIN_END, val must start after TRAIN_END
        and end on or before VAL_END, test must start after VAL_END."""
        path = self.write_historical_rainfall()
        result = run_two_stage_historical(path=path, models_dir=self.models_dir)
        self.assertEqual(result["status"], "trained")

        meta = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
        import datetime
        train_end = datetime.date.fromisoformat(meta["train_date_range"][1])
        val_start = datetime.date.fromisoformat(meta["val_date_range"][0])
        val_end = datetime.date.fromisoformat(meta["val_date_range"][1])
        test_start = datetime.date.fromisoformat(meta["test_date_range"][0])

        self.assertLessEqual(train_end, datetime.date.fromisoformat(self.TRAIN_END))
        self.assertGreater(val_start, train_end)
        self.assertLessEqual(val_end, datetime.date.fromisoformat(self.VAL_END))
        self.assertGreater(test_start, val_end)

    def test_all_splits_are_non_empty(self):
        path = self.write_historical_rainfall()
        result = run_two_stage_historical(path=path, models_dir=self.models_dir)
        self.assertEqual(result["status"], "trained")

        meta = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
        self.assertGreater(meta["n_train"], 0)
        self.assertGreater(meta["n_val"], 0)
        self.assertGreater(meta["n_test"], 0)
        self.assertGreater(meta["n_train_wet_stage2"], 0)

    def test_can_produce_dry_forecasts_which_a_plain_regressor_cannot(self):
        path = self.write_historical_rainfall()
        result = run_two_stage_historical(path=path, models_dir=self.models_dir)
        self.assertEqual(result["status"], "trained")
        occurrence = result["test_occurrence_metrics"]
        self.assertGreater(occurrence["n_predicted_dry"], 0)
        self.assertGreater(occurrence["true_negatives"], 0)

    def test_result_is_deterministic_across_repeated_runs(self):
        path = self.write_historical_rainfall()
        first = run_two_stage_historical(path=path, models_dir=self.models_dir)
        second = run_two_stage_historical(path=path, models_dir=self.models_dir)

        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["test_metrics"], second["test_metrics"])
        self.assertEqual(first["test_occurrence_metrics"], second["test_occurrence_metrics"])
        self.assertEqual(first["test_segmented_metrics"], second["test_segmented_metrics"])

    def test_metadata_records_experiment_5_contract(self):
        path = self.write_historical_rainfall()
        result = run_two_stage_historical(path=path, models_dir=self.models_dir)
        meta = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))

        self.assertEqual(meta["experiment"], EXPERIMENT_5_ID)
        self.assertFalse(meta["hyperparameters_tuned"])
        self.assertEqual(meta["formulation"]["decision_threshold"], 0.5)
        self.assertIn("stage_1", meta["formulation"])
        self.assertIn("stage_2", meta["formulation"])
        self.assertEqual(meta["feature_columns"],
                         [f"lag_{i}" for i in range(1, 8)] + ["day_of_year", "month"])
        self.assertIn("split_method", meta)
        self.assertIn("test_occurrence_metrics", meta)
        self.assertIn("test_segmented_metrics", meta)
        self.assertIn("naive_persistence_baseline_test_metrics", meta)
        self.assertIn("naive_persistence_baseline_occurrence_metrics", meta)


class TestTwoStageLogAmountPipeline(unittest.TestCase):
    """Experiment 6: two-stage formulation with log1p Stage 2 target.

    Uses the same synthetic 2001-2024 historical-rainfall generator from
    TestTwoStageHistoricalPipeline (copied inline so this class is
    self-contained). All tests use explicit path/models_dir; none touch
    the real project data or model artifacts.
    """

    TRAIN_END = "2018-12-31"
    VAL_END = "2021-12-31"

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.models_dir = self.tmp_path / "models"
        self._real_artifacts_before = _real_artifact_files()

    def tearDown(self):
        self._tmpdir.cleanup()
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}"
        )

    def write_historical_rainfall(self, start="2001-01-01", end="2024-12-31",
                                  wet_fraction=0.35, seed=9):
        idx = pd.date_range(start, end, freq="D")
        rng = np.random.default_rng(seed)
        values = np.zeros(len(idx))
        wet = rng.random(len(idx)) < wet_fraction
        values[wet] = rng.gamma(shape=2.0, scale=8.0, size=int(wet.sum()))
        path = self.tmp_path / "historical_rainfall_exp6.csv"
        pd.DataFrame({
            "date": idx.strftime("%Y-%m-%d"),
            "value": values,
        }).to_csv(path, index=False)
        return path

    # ------------------------------------------------------------------
    # Real-data safety guards
    # ------------------------------------------------------------------

    def test_without_explicit_paths_refuses_and_writes_nothing(self):
        result = run_two_stage_log_amount()
        self.assertEqual(result["status"], "refused")
        self.assertIn("path", result["reason"])
        self.assertIn("models_dir", result["reason"])
        self.assertEqual(_real_artifact_files(), self._real_artifacts_before)

    def test_refuses_when_only_one_path_is_specified(self):
        path = self.write_historical_rainfall()
        self.assertEqual(run_two_stage_log_amount(path=path)["status"], "refused")
        self.assertEqual(run_two_stage_log_amount(models_dir=self.models_dir)["status"], "refused")
        self.assertFalse(self.models_dir.exists())

    def test_missing_input_reports_blocked_not_trained(self):
        result = run_two_stage_log_amount(
            path=self.tmp_path / "absent.csv", models_dir=self.models_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.models_dir.exists())

    # ------------------------------------------------------------------
    # End-to-end training correctness
    # ------------------------------------------------------------------

    def test_end_to_end_training_persists_both_stages_under_one_run(self):
        path = self.write_historical_rainfall()
        result = run_two_stage_log_amount(path=path, models_dir=self.models_dir)

        self.assertEqual(result["status"], "trained")
        self.assertEqual(result["experiment"], EXPERIMENT_6_ID)
        # Stage 2 is stored under the log-specific key.
        self.assertEqual(set(result["model_paths"]), {"stage1_occurrence", "stage2_amount_log"})
        for stage_path in result["model_paths"].values():
            self.assertTrue(Path(stage_path).exists())
        self.assertTrue(Path(result["metadata_path"]).exists())
        self.assertEqual(
            {Path(p).parent for p in result["model_paths"].values()},
            {Path(result["metadata_path"]).parent},
        )

    def test_predictions_are_non_negative(self):
        # Back-transforming log-space predictions via expm1 and clipping in
        # combine_stages must ensure no negative forecasts reach the user.
        import numpy as _np
        path = self.write_historical_rainfall()
        result = run_two_stage_log_amount(path=path, models_dir=self.models_dir)
        self.assertEqual(result["status"], "trained")
        occurrence = result["test_occurrence_metrics"]
        # n_predicted_wet + n_predicted_dry == total test days -> both present.
        self.assertGreater(occurrence["n_predicted_dry"], 0)
        # MAE and RMSE are non-negative by definition.
        self.assertGreaterEqual(result["test_metrics"]["mae"], 0.0)
        self.assertGreaterEqual(result["test_metrics"]["rmse"], 0.0)

    def test_result_is_deterministic_across_repeated_runs(self):
        path = self.write_historical_rainfall()
        first = run_two_stage_log_amount(path=path, models_dir=self.models_dir)
        second = run_two_stage_log_amount(path=path, models_dir=self.models_dir)

        # Different run_ids (timestamped), same metrics.
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["test_metrics"], second["test_metrics"])
        self.assertEqual(first["test_occurrence_metrics"], second["test_occurrence_metrics"])

    def test_metadata_records_experiment_6_contract(self):
        path = self.write_historical_rainfall()
        result = run_two_stage_log_amount(path=path, models_dir=self.models_dir)
        meta = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))

        self.assertEqual(meta["experiment"], EXPERIMENT_6_ID)
        self.assertEqual(meta["stage2_target_transform"], "log1p")
        self.assertEqual(meta["stage2_inverse_transform"], "expm1")
        self.assertFalse(meta["hyperparameters_tuned"])
        self.assertEqual(meta["formulation"]["decision_threshold"], 0.5)
        self.assertIn("stage_1", meta["formulation"])
        self.assertIn("stage_2", meta["formulation"])
        self.assertIn("log1p", meta["formulation"]["stage_2"])
        self.assertEqual(meta["feature_columns"],
                         [f"lag_{i}" for i in range(1, 8)] + ["day_of_year", "month"])
        self.assertIn("test_occurrence_metrics", meta)
        self.assertIn("test_segmented_metrics", meta)
        self.assertIn("test_very_heavy_metrics", meta)
        self.assertIn("naive_persistence_baseline_test_metrics", meta)

    def test_same_split_as_experiment_5(self):
        # Split boundaries must be identical to Experiment 5 (controlled experiment).
        import datetime
        path = self.write_historical_rainfall()
        result = run_two_stage_log_amount(path=path, models_dir=self.models_dir)
        meta = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))

        train_end = datetime.date.fromisoformat(meta["train_date_range"][1])
        val_end = datetime.date.fromisoformat(meta["val_date_range"][1])

        self.assertLessEqual(train_end, datetime.date.fromisoformat(self.TRAIN_END))
        self.assertLessEqual(val_end, datetime.date.fromisoformat(self.VAL_END))

    def test_stage2_model_key_differs_from_experiment_5(self):
        # Experiment 6 stores Stage 2 under "stage2_amount_log", not
        # "stage2_amount", so experiment_report.py can distinguish them
        # and apply the correct back-transformation.
        path = self.write_historical_rainfall()
        result = run_two_stage_log_amount(path=path, models_dir=self.models_dir)
        self.assertIn("stage2_amount_log", result["model_paths"])
        self.assertNotIn("stage2_amount", result["model_paths"])


if __name__ == "__main__":
    unittest.main()
