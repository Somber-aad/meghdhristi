import tempfile
import unittest
from pathlib import Path

from ingestion.config import load_source_config
from ingestion.providers import opentopography_dem


class TestOpenTopographyDem(unittest.TestCase):
    def test_missing_credentials_reports_blocked(self):
        cfg = load_source_config("opentopography_dem")
        with tempfile.TemporaryDirectory() as d:
            result = opentopography_dem.acquire(cfg, Path(d))
        self.assertEqual(result["status"], "blocked")
        self.assertIsNone(result["local_path"])
        self.assertIn("AUTH_REQUIRED", result["details"])


if __name__ == "__main__":
    unittest.main()
