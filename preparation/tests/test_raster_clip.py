import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from preparation.raster_clip import clip_raster


class TestRasterClip(unittest.TestCase):
    def test_clip_raster_reduces_extent_to_boundary(self):
        # Synthetic 10x10 raster, 0.01deg pixels, origin at (72.80, 19.00)
        transform = from_origin(72.80, 19.00, 0.01, 0.01)
        data = np.arange(100, dtype="float32").reshape(10, 10)

        with tempfile.TemporaryDirectory() as d:
            src_path = Path(d) / "synthetic.tif"
            with rasterio.open(
                src_path, "w", driver="GTiff", height=10, width=10, count=1,
                dtype="float32", crs="EPSG:4326", transform=transform,
            ) as dst:
                dst.write(data, 1)

            # boundary covers only the top-left quadrant of the raster
            boundary = gpd.GeoDataFrame(
                {"name": ["aoi"]},
                geometry=[box(72.80, 18.95, 72.85, 19.00)],
                crs="EPSG:4326",
            )

            out_path = Path(d) / "clipped.tif"
            clip_raster(src_path, boundary, out_path)

            with rasterio.open(out_path) as clipped:
                self.assertLess(clipped.width, 10)
                self.assertLess(clipped.height, 10)
                self.assertEqual(clipped.crs.to_string(), "EPSG:4326")


if __name__ == "__main__":
    unittest.main()
