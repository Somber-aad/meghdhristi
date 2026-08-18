import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from preparation.pipelines import prepare_opentopography_dem as pipeline


def _write_synthetic_dem(path: Path, nodata=-32768.0):
    # 20x20 raster, 0.01deg pixels (native-like), origin at (72.70, 19.30)
    transform = from_origin(72.70, 19.30, 0.01, 0.01)
    data = np.full((20, 20), 50.0, dtype="int16")
    data[0, 0] = nodata  # one nodata pixel, like a real SRTM tile edge
    with rasterio.open(
        path, "w", driver="GTiff", height=20, width=20, count=1,
        dtype="int16", crs="EPSG:4326", transform=transform, nodata=nodata,
    ) as dst:
        dst.write(data, 1)


def _write_synthetic_aoi(path: Path):
    # Covers only the bottom-right quadrant of the synthetic raster
    poly = box(72.75, 19.10, 72.80, 19.20)
    gdf = gpd.GeoDataFrame({"name": ["TEST_FIXTURE_aoi"]}, geometry=[poly], crs="EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")


class TestPrepareOpenTopographyDem(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.raw_path = self.tmp_path / "raw_dem.tif"
        self.aoi_path = self.tmp_path / "aoi.geojson"
        self.out_dir = self.tmp_path / "out"

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_raw_file_reports_pending(self):
        result = pipeline.run(raw_path=self.raw_path, aoi_path=self.aoi_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_missing_aoi_reports_blocked(self):
        _write_synthetic_dem(self.raw_path)
        result = pipeline.run(raw_path=self.raw_path, aoi_path=self.aoi_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")

    def test_prepares_and_clips_preserving_crs_and_resolution(self):
        _write_synthetic_dem(self.raw_path)
        _write_synthetic_aoi(self.aoi_path)

        result = pipeline.run(raw_path=self.raw_path, aoi_path=self.aoi_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["crs"], "EPSG:4326")
        self.assertLess(result["width"], 20)
        self.assertLess(result["height"], 20)
        self.assertAlmostEqual(result["resolution"][0], 0.01)
        self.assertEqual(result["nodata"], -32768.0)

        out_path = Path(result["output_path"])
        self.assertTrue(out_path.exists())
        meta_path = Path(str(out_path) + ".meta.json")
        self.assertTrue(meta_path.exists())

    def test_out_of_range_elevation_is_rejected(self):
        transform = from_origin(72.70, 19.30, 0.01, 0.01)
        data = np.full((20, 20), 50.0, dtype="int16")
        data[5, 5] = 9000  # implausible for Mumbai
        with rasterio.open(
            self.raw_path, "w", driver="GTiff", height=20, width=20, count=1,
            dtype="int16", crs="EPSG:4326", transform=transform, nodata=-32768.0,
        ) as dst:
            dst.write(data, 1)
        _write_synthetic_aoi(self.aoi_path)

        result = pipeline.run(raw_path=self.raw_path, aoi_path=self.aoi_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("plausible", result["reason"])


if __name__ == "__main__":
    unittest.main()
