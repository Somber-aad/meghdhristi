import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from ml.features import build_supervised_frame
from ml.persistence import _new_run_dir, save_model_artifact, save_multi_model_artifact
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

    def test_same_microsecond_collision_still_gets_distinct_directories(self):
        """Regression test for a real, intermittently-observed bug: two
        saves whose `datetime.now()` calls land in the exact same
        microsecond used to silently share one run directory (the old
        `mkdir(..., exist_ok=True)` accepted the collision instead of
        rejecting it), so the second save's files landed inside the
        first save's directory rather than getting a directory of its
        own -- the opposite of `_new_run_dir`'s own documented promise.
        Forces the collision directly (not hoping to get lucky on
        timing) by freezing `datetime.now()` to a fixed instant.
        """
        frozen = datetime(2099, 1, 1, tzinfo=timezone.utc)
        with patch("ml.persistence.datetime") as mock_dt:
            mock_dt.now.return_value = frozen
            first_run_id, first_dir = _new_run_dir("TEST_FIXTURE_synthetic_variable", self.models_dir)
            second_run_id, second_dir = _new_run_dir("TEST_FIXTURE_synthetic_variable", self.models_dir)
            third_run_id, third_dir = _new_run_dir("TEST_FIXTURE_synthetic_variable", self.models_dir)

        self.assertEqual(len({first_run_id, second_run_id, third_run_id}), 3)
        self.assertEqual(len({first_dir, second_dir, third_dir}), 3)
        # Disambiguated ids must still sort after the base timestamp, so
        # latest-run resolution (ml.inference.load_latest_model /
        # load_serving_model) keeps picking the most-recently-created one.
        self.assertLess(first_run_id, second_run_id)
        self.assertLess(second_run_id, third_run_id)
        self.assertTrue(second_run_id.startswith(first_run_id))


if __name__ == "__main__":
    unittest.main()
