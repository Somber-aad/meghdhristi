import unittest
from pathlib import Path

from preparation.boundary import (
    area_km2,
    bounding_box,
    dissolve_boundary,
    load_boundary,
    validate_geometries,
)

FIXTURES = Path(__file__).parent / "fixtures"


class TestBoundary(unittest.TestCase):
    def test_load_sets_crs_when_missing(self):
        gdf = load_boundary(FIXTURES / "sample_boundary.geojson")
        self.assertEqual(str(gdf.crs), "EPSG:4326")
        self.assertEqual(len(gdf), 2)

    def test_validate_geometries_passes_valid_fixture(self):
        gdf = load_boundary(FIXTURES / "sample_boundary.geojson")
        self.assertEqual(validate_geometries(gdf), {})

    def test_validate_geometries_flags_invalid_bowtie(self):
        gdf = load_boundary(FIXTURES / "invalid_boundary.geojson")
        invalid = validate_geometries(gdf)
        self.assertIn(0, invalid)

    def test_dissolve_produces_single_row(self):
        gdf = load_boundary(FIXTURES / "sample_boundary.geojson")
        dissolved = dissolve_boundary(gdf)
        self.assertEqual(len(dissolved), 1)
        self.assertEqual(dissolved.crs, gdf.crs)

    def test_bounding_box_covers_both_features(self):
        gdf = load_boundary(FIXTURES / "sample_boundary.geojson")
        minx, miny, maxx, maxy = bounding_box(gdf)
        self.assertAlmostEqual(minx, 72.80)
        self.assertAlmostEqual(maxx, 72.90)
        self.assertAlmostEqual(miny, 18.90)
        self.assertAlmostEqual(maxy, 19.00)

    def test_area_km2_is_positive_and_reasonable(self):
        gdf = load_boundary(FIXTURES / "sample_boundary.geojson")
        dissolved = dissolve_boundary(gdf)
        area = area_km2(dissolved)
        # two ~5km x 5km-ish squares near the equator — expect a modest positive area
        self.assertGreater(area, 10)
        self.assertLess(area, 200)


if __name__ == "__main__":
    unittest.main()
