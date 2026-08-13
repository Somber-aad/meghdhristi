import unittest
from pathlib import Path

from digital_twin.study_area import load_aoi_spatial_unit

FIXTURES = Path(__file__).parent / "fixtures"


class TestStudyArea(unittest.TestCase):
    def test_load_synthetic_fixture(self):
        unit = load_aoi_spatial_unit(FIXTURES / "synthetic_aoi.geojson")
        self.assertEqual(unit.kind, "aoi")
        self.assertEqual(unit.crs, "EPSG:4326")
        self.assertAlmostEqual(unit.area_km2, 30.86, places=1)
        self.assertEqual(len(unit.bbox), 4)

    def test_missing_raw_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_aoi_spatial_unit(Path("does_not_exist.geojson"))


if __name__ == "__main__":
    unittest.main()
