"""Tests for the dataset/model catalogue routes.

Integration tests run against the REAL processed datasets and persisted
model artifacts on disk (read-only). Unit tests use synthetic fixtures
in a temp directory to exercise malformed/missing-metadata handling
without depending on which real files happen to exist.
"""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.catalog import _build_dataset_entry, _build_model_entry, MODELS_DIR
from backend.app.main import app

client = TestClient(app)


class TestDatasetCatalogRoute(unittest.TestCase):
    def test_discovers_known_real_datasets(self):
        response = client.get("/catalog/datasets")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        ids = {d["dataset_id"] for d in body["datasets"]}
        self.assertIn("rainfall", ids)
        self.assertIn("humidity", ids)
        self.assertIn("temperature", ids)
        self.assertIn("maximum_temperature", ids)
        self.assertEqual(body["count"], len(body["datasets"]))

    def test_rainfall_entry_has_real_metadata(self):
        body = client.get("/catalog/datasets").json()
        rainfall = next(
            d for d in body["datasets"]
            if d["path"] == "data/processed/timeseries/rainfall.csv"
        )
        self.assertEqual(rainfall["variable"], "rainfall")
        self.assertEqual(rainfall["unit_of_measure"], "mm")
        self.assertEqual(rainfall["native_resolution_deg"], 0.25)
        self.assertTrue(rainfall["metadata_available"])
        self.assertIsNone(rainfall["metadata_error"])
        self.assertEqual(rainfall["row_count"], 731)
        self.assertEqual(rainfall["start_date"], "2023-01-01")
        self.assertEqual(rainfall["end_date"], "2024-12-31")

    def test_aoi_level_common_table_has_no_native_resolution(self):
        body = client.get("/catalog/datasets").json()
        common = next(
            d for d in body["datasets"]
            if d["dataset_id"] == "mumbai_climate_daily_2023_2024"
        )
        self.assertIsNone(common["native_resolution_deg"])

    def test_maximum_temperature_distinct_from_era5_temperature(self):
        body = client.get("/catalog/datasets").json()
        maxt = next(d for d in body["datasets"] if d["dataset_id"] == "maximum_temperature")
        era5_temp = next(
            d for d in body["datasets"]
            if d["dataset_id"] == "temperature" and "maximum" not in d["path"]
        )
        self.assertEqual(maxt["variable"], "maximum_temperature")
        self.assertEqual(era5_temp["variable"], "temperature")
        self.assertNotEqual(maxt["variable"], era5_temp["variable"])
        self.assertEqual(maxt["native_resolution_deg"], 1.0)
        self.assertEqual(era5_temp["native_resolution_deg"], 0.1)

    def test_rainfall_historical_expansion_discovered_separately(self):
        body = client.get("/catalog/datasets").json()
        paths = {d["path"] for d in body["datasets"]}
        self.assertIn("data/processed/timeseries/rainfall.csv", paths)
        self.assertIn("data/processed/timeseries/rainfall_historical/rainfall.csv", paths)


class TestDatasetEntryHandlesMalformedMetadata(unittest.TestCase):
    """Unit tests against _build_dataset_entry directly with synthetic
    fixtures, so behavior is verified independent of real project data.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_sidecar_reports_metadata_unavailable_not_fabricated(self):
        csv_path = self.dir / "foo.csv"
        csv_path.write_text("date,value\n2024-01-01,1.0\n2024-01-02,2.0\n", encoding="utf-8")

        entry = _build_dataset_entry(csv_path)

        self.assertEqual(entry.row_count, 2)
        self.assertEqual(entry.start_date, "2024-01-01")
        self.assertEqual(entry.end_date, "2024-01-02")
        self.assertFalse(entry.metadata_available)
        self.assertIsNone(entry.metadata_error)
        self.assertIsNone(entry.variable)
        self.assertIsNone(entry.native_resolution_deg)
        self.assertIsNone(entry.unit_of_measure)
        self.assertEqual(entry.status, "available")

    def test_malformed_sidecar_json_does_not_crash_and_is_reported(self):
        csv_path = self.dir / "bar.csv"
        csv_path.write_text("date,value\n2024-01-01,1.0\n", encoding="utf-8")
        meta_path = self.dir / "bar.csv.meta.json"
        meta_path.write_text("{this is not valid json", encoding="utf-8")

        entry = _build_dataset_entry(csv_path)

        self.assertFalse(entry.metadata_available)
        self.assertIsNotNone(entry.metadata_error)
        self.assertIsNone(entry.variable)
        self.assertEqual(entry.row_count, 1)

    def test_does_not_fabricate_fields_absent_from_a_real_sidecar(self):
        csv_path = self.dir / "baz.csv"
        csv_path.write_text("date,value\n2024-01-01,1.0\n", encoding="utf-8")
        meta_path = self.dir / "baz.csv.meta.json"
        meta_path.write_text(json.dumps({"variable": "baz", "source": "Test Source"}), encoding="utf-8")

        entry = _build_dataset_entry(csv_path)

        self.assertTrue(entry.metadata_available)
        self.assertEqual(entry.variable, "baz")
        self.assertEqual(entry.source, "Test Source")
        # Nothing in the sidecar records these -> must stay null, never guessed.
        self.assertIsNone(entry.native_resolution_deg)
        self.assertIsNone(entry.unit_of_measure)
        self.assertIsNone(entry.processing_method)
        self.assertIsNone(entry.provenance_url)

    def test_empty_csv_is_reported_as_empty_not_available(self):
        csv_path = self.dir / "empty.csv"
        csv_path.write_text("date,value\n", encoding="utf-8")

        entry = _build_dataset_entry(csv_path)

        self.assertEqual(entry.row_count, 0)
        self.assertEqual(entry.status, "empty")


class TestModelCatalogRoute(unittest.TestCase):
    def test_discovers_experiment_5_and_6(self):
        response = client.get("/catalog/models")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        experiments = {m["experiment"] for m in body["models"]}
        self.assertIn("experiment_5_two_stage_historical", experiments)
        self.assertIn("experiment_6_log_amount_stage2", experiments)

    def test_experiment_6_lower_mae_higher_rmse_than_experiment_5(self):
        body = client.get("/catalog/models").json()
        exp6 = next(m for m in body["models"] if m["experiment"] == "experiment_6_log_amount_stage2")
        exp5 = next(m for m in body["models"] if m["experiment"] == "experiment_5_two_stage_historical")
        self.assertLess(exp6["test_mae"], exp5["test_mae"])
        self.assertGreater(exp6["test_rmse"], exp5["test_rmse"])

    def test_occurrence_metrics_present_for_two_stage_models(self):
        body = client.get("/catalog/models").json()
        exp6 = next(m for m in body["models"] if m["experiment"] == "experiment_6_log_amount_stage2")
        self.assertIsNotNone(exp6["occurrence_metrics"])
        self.assertIn("csi", exp6["occurrence_metrics"])

    def test_run_without_experiment_field_reported_honestly_not_fabricated(self):
        # The real repo currently has a stray run whose model.meta.json has
        # no "experiment" key at all (see docs/CURRENT_STATE.md discussion
        # in this task's audit) -- must surface as null, not guessed, and
        # must never be treated as the serving model.
        body = client.get("/catalog/models").json()
        for entry in body["models"]:
            if entry["experiment"] is None:
                self.assertFalse(entry["is_serving_model"])

    def test_at_most_one_model_marked_as_serving(self):
        body = client.get("/catalog/models").json()
        serving = [m for m in body["models"] if m["is_serving_model"]]
        self.assertLessEqual(len(serving), 1)
        if serving:
            self.assertEqual(serving[0]["run_id"], body["serving_run_id"])

    def test_does_not_write_or_modify_any_model_artifact(self):
        before = _snapshot_mtimes(MODELS_DIR)
        client.get("/catalog/models")
        after = _snapshot_mtimes(MODELS_DIR)
        self.assertEqual(before, after)


class TestModelEntryHandlesMalformedMetadata(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmpdir.name) / "rainfall" / "20990101T000000000000Z"
        self.run_dir.mkdir(parents=True)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_metadata_sidecar_reported_not_crashed(self):
        (self.run_dir / "model.json").write_text("{}", encoding="utf-8")

        entry = _build_model_entry("rainfall", self.run_dir, serving_run_id=None)

        self.assertIsNotNone(entry.metadata_error)
        self.assertEqual(entry.artifact_status, "incomplete")
        self.assertIsNone(entry.experiment)
        self.assertFalse(entry.is_serving_model)

    def test_malformed_metadata_json_does_not_crash(self):
        (self.run_dir / "model.meta.json").write_text("{not json", encoding="utf-8")

        entry = _build_model_entry("rainfall", self.run_dir, serving_run_id=None)

        self.assertIsNotNone(entry.metadata_error)
        self.assertEqual(entry.artifact_status, "incomplete")

    def test_missing_artifact_file_referenced_by_metadata_is_incomplete(self):
        meta = {
            "run_id": self.run_dir.name,
            "model_path": str(self.run_dir / "model.json"),
            "variable": "rainfall",
            "test_metrics": {"mae": 1.0, "rmse": 2.0},
        }
        (self.run_dir / "model.meta.json").write_text(json.dumps(meta), encoding="utf-8")
        # Deliberately do NOT write model.json.

        entry = _build_model_entry("rainfall", self.run_dir, serving_run_id=None)

        self.assertEqual(entry.artifact_status, "incomplete")
        self.assertEqual(entry.test_mae, 1.0)


def _snapshot_mtimes(root: Path) -> dict:
    if not root.exists():
        return {}
    return {str(p): p.stat().st_mtime for p in root.rglob("*") if p.is_file()}


if __name__ == "__main__":
    unittest.main()
