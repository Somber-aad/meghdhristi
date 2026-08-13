import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.dataset import MIN_OBSERVATIONS
from ml.persistence import MODELS_DIR
from ml.pipeline import report_status, run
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


if __name__ == "__main__":
    unittest.main()
