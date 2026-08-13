import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from preparation.pipelines import prepare_imd_max_temperature as pipeline

GRID_SHAPE = (pipeline.N_DAYS, pipeline.N_LAT, pipeline.N_LON)


def _write_synthetic_grd(path: Path, fill_value=30.0, override_cell=None, override_values=None):
    arr = np.full(GRID_SHAPE, fill_value, dtype="<f4")
    if override_cell is not None and override_values is not None:
        i, j = override_cell
        arr[:, i, j] = override_values
    arr.tofile(path)
    return arr


def _write_synthetic_boundary(path: Path, lat: float, lon: float, half_size: float = 0.3):
    poly = box(lon - half_size, lat - half_size, lon + half_size, lat + half_size)
    gdf = gpd.GeoDataFrame({"name": ["TEST_FIXTURE_aoi"]}, geometry=[poly], crs="EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")
    return path


class TestPrepareImdMaxTemperature(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.out_dir = self.tmp_path / "out"

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_raw_file_reports_pending(self):
        boundary_path = _write_synthetic_boundary(self.tmp_path / "boundary.geojson", 19.5, 72.5)
        result = pipeline.run(raw_path=self.tmp_path / "nope.GRD", boundary_path=boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_missing_boundary_reports_pending(self):
        raw_path = self.tmp_path / "synthetic.GRD"
        _write_synthetic_grd(raw_path)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.tmp_path / "nope.geojson", out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_wrong_file_size_reports_blocked(self):
        raw_path = self.tmp_path / "synthetic.GRD"
        raw_path.write_bytes(b"\x00" * 100)  # far short of the verified 366x31x31x4 layout
        boundary_path = _write_synthetic_boundary(self.tmp_path / "boundary.geojson", 19.5, 72.5)
        result = pipeline.run(raw_path=raw_path, boundary_path=boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("size", result["reason"])

    def test_no_grid_cell_overlaps_aoi_reports_blocked(self):
        raw_path = self.tmp_path / "synthetic.GRD"
        _write_synthetic_grd(raw_path)
        boundary_path = self.tmp_path / "boundary.geojson"
        # Nowhere near the IMD domain (7.5-37.5N, 67.5-97.5E).
        poly = box(150.0, 60.0, 150.5, 60.5)
        gpd.GeoDataFrame({"name": ["x"]}, geometry=[poly], crs="EPSG:4326").to_file(boundary_path, driver="GeoJSON")
        result = pipeline.run(raw_path=raw_path, boundary_path=boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("overlaps", result["reason"])

    def test_missing_value_at_selected_cell_reports_blocked(self):
        raw_path = self.tmp_path / "synthetic.GRD"
        _write_synthetic_grd(raw_path, fill_value=99.9)  # whole grid missing, including the AOI cell
        boundary_path = _write_synthetic_boundary(self.tmp_path / "boundary.geojson", 19.5, 72.5)
        result = pipeline.run(raw_path=raw_path, boundary_path=boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("missing", result["reason"])

    def test_end_to_end_produces_366_days_with_correct_values_and_cell(self):
        lat_idx, lon_idx = 15, 15  # interior cell, away from domain edges
        lat = pipeline.LAT_START + lat_idx * pipeline.LAT_STEP
        lon = pipeline.LON_START + lon_idx * pipeline.LON_STEP
        day_values = np.array([25.0 + (d % 10) * 0.1 for d in range(pipeline.N_DAYS)], dtype="<f4")

        raw_path = self.tmp_path / "synthetic.GRD"
        _write_synthetic_grd(raw_path, fill_value=99.9, override_cell=(lat_idx, lon_idx), override_values=day_values)
        boundary_path = _write_synthetic_boundary(self.tmp_path / "boundary.geojson", lat, lon, half_size=0.3)

        result = pipeline.run(raw_path=raw_path, boundary_path=boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_days"], 366)
        self.assertEqual(result["date_range"], ["2024-01-01", "2024-12-31"])
        self.assertEqual(result["selected_grid_cell"], {"lat": lat, "lon": lon})

        df = pd.read_csv(result["output"])
        self.assertEqual(len(df), 366)
        self.assertEqual(df["date"].iloc[0], "2024-01-01")
        self.assertEqual(df["date"].iloc[-1], "2024-12-31")
        self.assertFalse(df["date"].duplicated().any())
        np.testing.assert_allclose(df["value"].to_numpy(), day_values, rtol=1e-5)
        self.assertFalse((df["value"] == 99.9).any())

        import json
        meta = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(meta["variable"], "maximum_temperature")
        self.assertEqual(meta["unit_of_measure"], "degC")
        self.assertIn("NOT mean/average temperature", meta["variable_note"])
        self.assertEqual(meta["selected_grid_cell"]["lat"], lat)
        self.assertEqual(meta["selected_grid_cell"]["lon"], lon)
        self.assertEqual(meta["native_spatial_resolution_deg"], 1.0)


if __name__ == "__main__":
    unittest.main()
