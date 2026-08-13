import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ingestion.base import run_source

FIXTURE = Path(__file__).parent / "fixtures" / "nominatim_sample.json"


class TestRunSource(unittest.TestCase):
    def test_disabled_source_short_circuits(self):
        with tempfile.TemporaryDirectory() as d:
            record = run_source("imd_rainfall", data_raw_dir=Path(d))
        self.assertEqual(record["status"], "disabled")

    def test_acquired_source_writes_metadata_sidecar(self):
        response = MagicMock()
        response.read.return_value = FIXTURE.read_bytes()
        response.__enter__.return_value = response

        with tempfile.TemporaryDirectory() as d:
            raw_dir = Path(d)
            with patch("urllib.request.urlopen", return_value=response):
                record = run_source("mumbai_boundary_osm", data_raw_dir=raw_dir)

            self.assertEqual(record["status"], "acquired")
            meta_path = Path(record["local_path"] + ".meta.json")
            self.assertTrue(meta_path.exists())
            meta = json.loads(meta_path.read_text())
            self.assertEqual(meta["source_id"], "mumbai_boundary_osm")
            self.assertIn("acquired_at", meta)


if __name__ == "__main__":
    unittest.main()
