import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from digital_twin.models import APPROVED_VARIABLES
from digital_twin import bootstrap
from digital_twin.study_area import load_aoi_spatial_unit

FIXTURES = Path(__file__).parent / "fixtures"


class TestBootstrap(unittest.TestCase):
    def test_bootstrap_against_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "twin.sqlite"
            fixture_path = FIXTURES / "synthetic_aoi.geojson"

            with patch(
                "digital_twin.bootstrap.load_aoi_spatial_unit",
                return_value=load_aoi_spatial_unit(fixture_path),
            ):
                state = bootstrap.run(db_path=db_path)

            self.assertEqual(state["spatial_unit"]["crs"], "EPSG:4326")
            self.assertIn("area_km2", state["variables"])
            self.assertEqual(state["variables"]["area_km2"]["state_type"], "derived")
            for variable in APPROVED_VARIABLES:
                self.assertIn(variable, state["variables"])
                self.assertEqual(state["variables"][variable]["status"], "pending")
                self.assertIsNone(state["variables"][variable]["value"])


if __name__ == "__main__":
    unittest.main()
