import unittest

from ingestion.config import load_source_config
from ingestion.providers import gee_flood_events


class TestGeeFloodEvents(unittest.TestCase):
    def test_check_access_reports_blocked_without_package_or_credentials(self):
        cfg = load_source_config("gee_flood_events")
        result = gee_flood_events.check_access(cfg)
        self.assertEqual(result["status"], "blocked")
        self.assertIn(result["reason"], ("PACKAGE_NOT_INSTALLED", "AUTH_REQUIRED", "AUTH_KEY_MISSING"))

    def test_verify_mumbai_coverage_refuses_without_access(self):
        cfg = load_source_config("gee_flood_events")
        result = gee_flood_events.verify_mumbai_coverage(cfg)
        self.assertEqual(result["status"], "blocked")
        self.assertIsNone(result["mumbai_events"])

    def test_validate_events_refuses_without_access(self):
        cfg = load_source_config("gee_flood_events")
        result = gee_flood_events.validate_events_against_mumbai_polygon(cfg)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["events"], [])


if __name__ == "__main__":
    unittest.main()
