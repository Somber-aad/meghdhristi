import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ingestion.config import load_source_config
from ingestion.providers import osm_boundary

FIXTURE = Path(__file__).parent / "fixtures" / "nominatim_sample.json"


class TestOsmBoundary(unittest.TestCase):
    def _mock_urlopen(self):
        response = MagicMock()
        response.read.return_value = FIXTURE.read_bytes()
        response.__enter__.return_value = response
        return response

    def test_acquire_merges_features_and_writes_geojson(self):
        cfg = load_source_config("mumbai_boundary_osm")
        with tempfile.TemporaryDirectory() as d:
            raw_dir = Path(d)
            with patch("urllib.request.urlopen", return_value=self._mock_urlopen()):
                result = osm_boundary.acquire(cfg, raw_dir)

            self.assertEqual(result["status"], "acquired")
            out_path = Path(result["local_path"])
            self.assertTrue(out_path.exists())

            data = json.loads(out_path.read_text())
            self.assertEqual(data["type"], "FeatureCollection")
            self.assertEqual(len(data["features"]), 2)
            names = [f["properties"]["name"] for f in data["features"]]
            self.assertTrue(all("Mumbai" in n for n in names))


if __name__ == "__main__":
    unittest.main()
