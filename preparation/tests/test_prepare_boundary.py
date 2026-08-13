import json
import tempfile
import unittest
from pathlib import Path

from preparation.pipelines import prepare_boundary

FIXTURES = Path(__file__).parent / "fixtures"


class TestPrepareBoundaryPipeline(unittest.TestCase):
    def test_run_produces_processed_output_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            out_dir = Path(d)
            result = prepare_boundary.run(
                raw_path=FIXTURES / "sample_boundary.geojson", out_dir=out_dir
            )
            self.assertEqual(result["status"], "prepared")
            out_path = Path(result["output_path"])
            self.assertTrue(out_path.exists())

            meta_path = Path(str(out_path) + ".meta.json")
            self.assertTrue(meta_path.exists())
            meta = json.loads(meta_path.read_text())
            self.assertEqual(meta["dataset_id"], "study_area_boundary")
            self.assertIn("area_km2", meta)

    def test_run_reports_pending_when_raw_missing(self):
        result = prepare_boundary.run(raw_path=Path("does_not_exist.geojson"))
        self.assertEqual(result["status"], "pending")


if __name__ == "__main__":
    unittest.main()
