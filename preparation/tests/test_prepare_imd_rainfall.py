import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from preparation.pipelines import prepare_imd_rainfall as pipeline

RES = 0.25
CELL_LAT = 19.0
LON_A, LON_B = 72.875, 73.125  # two adjacent 0.25deg cells
MISSING = -999.0


def _write_synthetic_rainfall_nc(path: Path, n_days: int = 10, start: str = "2024-01-01",
                                  a_values=None, b_values=None, units="mm",
                                  lats=None, lons=None, duplicate_last=False, drop_day=False):
    times = pd.date_range(start, periods=n_days, freq="D")
    if duplicate_last:
        times = times.insert(len(times), times[-1])
    if drop_day:
        times = times.delete(3)
    n = len(times)

    if a_values is None:
        a_values = 5.0 + np.arange(n) * 0.1
    if b_values is None:
        b_values = 15.0 + np.arange(n) * 0.1
    a_values = np.asarray(a_values, dtype="float32")
    b_values = np.asarray(b_values, dtype="float32")
    data = np.stack([a_values, b_values], axis=1).reshape(n, 1, 2)

    lats = [CELL_LAT] if lats is None else lats
    lons = [LON_A, LON_B] if lons is None else lons

    ds = xr.Dataset(
        {"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], data, {"units": units, "missing_value": MISSING})},
        coords={"TIME": times, "LATITUDE": lats, "LONGITUDE": lons},
    )
    ds.to_netcdf(path, encoding={"RAINFALL": {"_FillValue": MISSING}})
    return path


def _write_symmetric_boundary(path: Path):
    # Straddles the boundary between the two 0.25deg cells equally, so
    # both get the same overlap fraction (0.4) -> simple average.
    poly = box(LON_A, CELL_LAT - 0.1, LON_B, CELL_LAT + 0.1)
    gdf = gpd.GeoDataFrame({"name": ["TEST_FIXTURE_aoi"]}, geometry=[poly], crs="EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")
    return path


class TestPrepareImdRainfall(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.boundary_path = _write_symmetric_boundary(self.tmp_path / "boundary.geojson")
        self.out_dir = self.tmp_path / "out"

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_raw_file_reports_pending(self):
        result = pipeline.run(raw_path=self.tmp_path / "nope.nc", boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_missing_boundary_reports_pending(self):
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc")
        result = pipeline.run(raw_path=raw_path, boundary_path=self.tmp_path / "nope.geojson", out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_missing_variable_reports_blocked(self):
        raw_path = self.tmp_path / "synthetic.nc"
        times = pd.date_range("2024-01-01", periods=5, freq="D")
        ds = xr.Dataset(
            {"OTHER": (["TIME", "LATITUDE", "LONGITUDE"], np.zeros((5, 1, 2), dtype="float32"), {"units": "mm"})},
            coords={"TIME": times, "LATITUDE": [CELL_LAT], "LONGITUDE": [LON_A, LON_B]},
        )
        ds.to_netcdf(raw_path)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("RAINFALL", result["reason"])

    def test_wrong_units_reports_blocked(self):
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc", units="cm")
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("units", result["reason"])

    def test_no_grid_cell_overlaps_aoi_reports_blocked(self):
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc")
        boundary_path = self.tmp_path / "far_boundary.geojson"
        poly = box(150.0, 60.0, 150.5, 60.5)
        gpd.GeoDataFrame({"name": ["x"]}, geometry=[poly], crs="EPSG:4326").to_file(boundary_path, driver="GeoJSON")
        result = pipeline.run(raw_path=raw_path, boundary_path=boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("overlaps", result["reason"])

    def test_missing_value_at_aoi_cell_reports_blocked(self):
        a_values = np.array([5.0] * 10)
        a_values[3] = MISSING  # one missing day at cell A, which overlaps the AOI
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc", a_values=a_values)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("missing", result["reason"])

    def test_negative_rainfall_reports_blocked(self):
        # Not a real-world scenario (the source dataset has no negative
        # values), but the guard should still fire if it ever occurred.
        a_values = np.array([-1.0] * 10)
        b_values = np.array([-1.0] * 10)
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc", a_values=a_values, b_values=b_values)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("negative", result["reason"])

    def test_duplicate_timestamps_reports_blocked(self):
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc", duplicate_last=True)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")

    def test_gap_in_daily_series_reports_blocked(self):
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc", drop_day=True)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("gap", result["reason"])

    def test_end_to_end_aggregates_weighted_mean_across_two_cells(self):
        n = 10
        a_values = 5.0 + np.arange(n) * 0.1
        b_values = 15.0 + np.arange(n) * 0.1
        raw_path = _write_synthetic_rainfall_nc(self.tmp_path / "synthetic.nc", n_days=n, a_values=a_values, b_values=b_values)

        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_days"], n)
        self.assertEqual(result["aoi_cells_used"], 2)
        self.assertEqual(result["date_range"], ["2024-01-01", f"2024-01-{n:02d}"])

        df = pd.read_csv(result["output"])
        self.assertEqual(len(df), n)
        expected = (a_values + b_values) / 2  # equal overlap weights by construction
        np.testing.assert_allclose(df["value"].to_numpy(), expected, rtol=1e-5)

        import json
        meta = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(meta["variable"], "rainfall")
        self.assertEqual(meta["unit_of_measure"], "mm")
        self.assertEqual(meta["native_spatial_resolution_deg"], 0.25)
        self.assertEqual(len(meta["aoi_cells_considered"]), 2)


if __name__ == "__main__":
    unittest.main()
