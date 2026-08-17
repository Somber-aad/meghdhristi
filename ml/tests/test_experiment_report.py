"""Cross-experiment comparison tests.

The comparison is what the final verdict is read off, so its own
guarantees matter: it must reproduce what each run actually scored, and
it must refuse to tabulate runs that were scored on different test
windows. Everything runs against synthetic runs in a temp directory.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.experiment_report import compare_runs, default_run_dirs, score, test_predictions
from ml.persistence import MODELS_DIR
from ml.pipeline import EXPERIMENT_2_ID, EXPERIMENT_3_ID, run, run_multivariate, run_two_stage
from ml.tests.synthetic_fixtures import write_synthetic_csv


def _real_artifact_files() -> set:
    return set(MODELS_DIR.rglob("*")) if MODELS_DIR.exists() else set()


class TestExperimentReport(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.timeseries_dir = self.tmp_path / "timeseries"
        self.models_dir = self.tmp_path / "models"
        self._real_artifacts_before = _real_artifact_files()
        self.write_sources()

    def tearDown(self):
        self._tmpdir.cleanup()
        created = _real_artifact_files() - self._real_artifacts_before
        self.assertEqual(
            created, set(),
            f"test created real model artifact(s) under {MODELS_DIR}: {sorted(map(str, created))}",
        )

    def write_sources(self, n_days=730, start="2022-01-01"):
        index = pd.date_range(start, periods=n_days, freq="D")
        rng = np.random.default_rng(5)
        values = np.zeros(n_days)
        wet = rng.random(n_days) < 0.35
        values[wet] = rng.gamma(shape=2.0, scale=8.0, size=int(wet.sum()))
        self.timeseries_dir.mkdir(parents=True, exist_ok=True)
        self.rainfall_path = self.timeseries_dir / "rainfall.csv"
        pd.DataFrame({"date": index.strftime("%Y-%m-%d"), "value": values}).to_csv(
            self.rainfall_path, index=False)
        write_synthetic_csv(self.timeseries_dir / "maximum_temperature.csv",
                            n_days=n_days, start=start, seed=11)
        write_synthetic_csv(self.timeseries_dir / "humidity.csv",
                            n_days=n_days, start=start, seed=12)

    def train_all(self):
        experiment_1 = run("rainfall", path=self.rainfall_path, models_dir=self.models_dir)
        experiment_2 = run_multivariate(timeseries_dir=self.timeseries_dir, models_dir=self.models_dir)
        experiment_3 = run_two_stage(path=self.rainfall_path, models_dir=self.models_dir)
        for result in (experiment_1, experiment_2, experiment_3):
            self.assertEqual(result["status"], "trained")
        return experiment_1, experiment_2, experiment_3

    def run_dir(self, result):
        return self.models_dir / "rainfall" / result["run_id"]

    def test_regenerated_predictions_reproduce_each_runs_recorded_metrics(self):
        # The comparison rebuilds predictions from the saved boosters
        # rather than trusting the metrics written at training time. If
        # these disagree, one of the two is wrong and the comparison must
        # surface it — so this is the test that makes the whole report
        # trustworthy.
        for result in self.train_all():
            regenerated = test_predictions(self.run_dir(result), timeseries_dir=self.timeseries_dir)
            reproduced = score(regenerated["y_true"], regenerated["y_pred"])["aggregate"]
            self.assertEqual(reproduced["mae"], result["test_metrics"]["mae"])
            self.assertEqual(reproduced["rmse"], result["test_metrics"]["rmse"])

    def test_two_stage_run_is_reloaded_through_both_stages(self):
        _, _, experiment_3 = self.train_all()
        regenerated = test_predictions(self.run_dir(experiment_3), timeseries_dir=self.timeseries_dir)
        self.assertEqual(regenerated["experiment"], EXPERIMENT_3_ID)
        # A single-stage reload would not be able to emit exact zeros.
        self.assertGreater(int((regenerated["y_pred"] == 0.0).sum()), 0)

    def test_all_runs_are_scored_on_the_same_observations(self):
        results = self.train_all()
        report = compare_runs([self.run_dir(r) for r in results],
                              models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)

        self.assertEqual(report["status"], "compared")
        self.assertEqual(len(report["runs"]), 3)
        self.assertIn(EXPERIMENT_2_ID, report["runs"])
        self.assertIn(EXPERIMENT_3_ID, report["runs"])
        for run_report in report["runs"].values():
            self.assertTrue(run_report["reproduces_recorded_metrics"])
            self.assertEqual(run_report["aggregate"]["n"], report["test_window"]["n"])

    def test_report_includes_segmented_and_occurrence_views_for_every_run(self):
        results = self.train_all()
        report = compare_runs([self.run_dir(r) for r in results],
                              models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        for run_report in list(report["runs"].values()) + [report["naive_persistence"]]:
            self.assertIn("segmented", run_report)
            self.assertIn("occurrence", run_report)
            self.assertIn("dry", run_report["segmented"])
            self.assertIn("csi", run_report["occurrence"])

    def test_naive_baseline_is_computed_once_from_the_shared_test_window(self):
        experiment_1, _, _ = self.train_all()
        report = compare_runs([self.run_dir(experiment_1)],
                              models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        self.assertEqual(report["naive_persistence"]["aggregate"],
                         experiment_1["naive_persistence_baseline_test_metrics"])

    def test_runs_scored_on_different_test_windows_are_refused(self):
        # The single easiest way to report a false improvement is to
        # tabulate metrics from different test windows side by side. The
        # second run below is trained on a shorter series, so it recorded
        # a different window — regenerating it against the full series
        # would score it on days it never saw.
        experiment_1, _, _ = self.train_all()

        shorter_dir = self.tmp_path / "shorter"
        shorter_dir.mkdir()
        full = pd.read_csv(self.rainfall_path)
        short_path = shorter_dir / "rainfall.csv"
        full.iloc[:600].to_csv(short_path, index=False)
        other = run("rainfall", path=short_path, models_dir=self.models_dir)
        self.assertEqual(other["status"], "trained")

        report = compare_runs([self.run_dir(experiment_1), self.run_dir(other)],
                              models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        self.assertEqual(report["status"], "not_comparable")
        self.assertIn("different test windows", report["reason"])

    def test_missing_run_directory_is_reported_not_guessed(self):
        report = compare_runs(["20990101T000000000000Z"],
                              models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        self.assertEqual(report["status"], "unavailable")

    def test_run_ids_resolve_against_the_models_directory(self):
        experiment_1, _, _ = self.train_all()
        report = compare_runs([experiment_1["run_id"]],
                              models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        self.assertEqual(report["status"], "compared")

    def test_default_run_dirs_are_chronological_and_skip_incomplete_runs(self):
        results = self.train_all()
        (self.models_dir / "rainfall" / "not_a_run").mkdir()

        found = default_run_dirs(models_dir=self.models_dir)
        self.assertEqual([d.name for d in found], sorted(r["run_id"] for r in results))

    def test_default_run_dirs_is_empty_when_nothing_is_persisted(self):
        self.assertEqual(default_run_dirs(models_dir=self.tmp_path / "nothing"), [])

    def test_comparison_is_deterministic(self):
        results = self.train_all()
        dirs = [self.run_dir(r) for r in results]
        first = compare_runs(dirs, models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        second = compare_runs(dirs, models_dir=self.models_dir, timeseries_dir=self.timeseries_dir)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
