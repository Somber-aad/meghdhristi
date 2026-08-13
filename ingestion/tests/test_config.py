import unittest

from ingestion.config import list_sources, load_source_config
from ingestion.exceptions import ConfigError


class TestConfig(unittest.TestCase):
    def test_load_known_source(self):
        cfg = load_source_config("mumbai_boundary_osm")
        self.assertEqual(cfg["source_id"], "mumbai_boundary_osm")
        self.assertIn("variables", cfg)

    def test_missing_source_raises(self):
        with self.assertRaises(ConfigError):
            load_source_config("does_not_exist")

    def test_list_sources_excludes_template(self):
        sources = list_sources()
        self.assertIn("mumbai_boundary_osm", sources)
        self.assertNotIn("TEMPLATE", sources)


if __name__ == "__main__":
    unittest.main()
