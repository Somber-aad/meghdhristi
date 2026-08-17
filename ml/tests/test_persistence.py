import json
import tempfile
import unittest
from pathlib import Path

from ml.features import build_supervised_frame
from ml.persistence import save_model_artifact, save_multi_model_artifact
from ml.tests.synthetic_fixtures import make_synthetic_daily_series
from ml.train import train_xgboost_baseline


class TestPersistence(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.models_dir = Path(self._tmpdir.name) / "models"
        series = make_synthetic_daily_series(n_days=60)
        frame, self.feature_columns = build_supervised_frame(series, n_lags=5)
        self.booster = train_xgboost_baseline(
            frame[self.feature_columns], frame["target"], self.feature_columns, num_boost_round=5
        )

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_save_writes_model_and_metadata_sidecar(self):
        artifact = save_model_artifact(
            self.booster, "TEST_FIXTURE_synthetic_variable",
            {"note": "synthetic test artifact, not a real model"},
            models_dir=self.models_dir,
        )
        model_path = Path(artifact["model_path"])
        meta_path = Path(artifact["metadata_path"])
        self.assertTrue(model_path.exists())
        self.assertTrue(meta_path.exists())

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["run_id"], artifact["run_id"])
        self.assertEqual(meta["note"], "synthetic test artifact, not a real model")

    def test_each_run_gets_a_distinct_directory(self):
        first = save_model_artifact(self.booster, "TEST_FIXTURE_synthetic_variable", {}, models_dir=self.models_dir)
        second = save_model_artifact(self.booster, "TEST_FIXTURE_synthetic_variable", {}, models_dir=self.models_dir)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["model_path"], second["model_path"])

    def test_multi_model_run_writes_every_stage_under_one_run_directory(self):
        artifact = save_multi_model_artifact(
            {"stage1_occurrence": self.booster, "stage2_amount": self.booster},
            "TEST_FIXTURE_synthetic_variable",
            {"note": "synthetic test artifact, not a real model"},
            models_dir=self.models_dir,
        )
        meta_path = Path(artifact["metadata_path"])
        self.assertTrue(meta_path.exists())
        self.assertEqual(set(artifact["model_paths"]), {"stage1_occurrence", "stage2_amount"})

        directories = set()
        for stage, stage_path in artifact["model_paths"].items():
            stage_path = Path(stage_path)
            self.assertTrue(stage_path.exists())
            self.assertEqual(stage_path.name, f"{stage}.json")
            directories.add(stage_path.parent)
        # One experiment = one run directory, not one per stage.
        self.assertEqual(directories, {meta_path.parent})

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["run_id"], artifact["run_id"])
        self.assertEqual(meta["model_paths"], artifact["model_paths"])

    def test_multi_model_runs_do_not_collide(self):
        first = save_multi_model_artifact({"a": self.booster}, "TEST_FIXTURE_synthetic_variable",
                                          {}, models_dir=self.models_dir)
        second = save_multi_model_artifact({"a": self.booster}, "TEST_FIXTURE_synthetic_variable",
                                           {}, models_dir=self.models_dir)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertNotEqual(first["model_paths"]["a"], second["model_paths"]["a"])

    def test_multi_model_requires_at_least_one_booster(self):
        with self.assertRaises(ValueError):
            save_multi_model_artifact({}, "TEST_FIXTURE_synthetic_variable", {},
                                      models_dir=self.models_dir)


if __name__ == "__main__":
    unittest.main()
