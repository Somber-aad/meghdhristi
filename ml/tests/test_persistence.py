import json
import tempfile
import unittest
from pathlib import Path

from ml.features import build_supervised_frame
from ml.persistence import save_model_artifact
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


if __name__ == "__main__":
    unittest.main()
