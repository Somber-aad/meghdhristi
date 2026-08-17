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


class TestRunMultiYear(unittest.TestCase):
    """Exercises the combine-many-years path Experiment 4's historical
    expansion actually relies on. Mirrors
    test_prepare_era5_land_humidity.TestRunMultiMonth's coverage
    (missing/pending inputs, gaps, duplicates/overlaps, out-of-order
    files, inconsistent grids, absent whole years, discovery) adapted to
    IMD RF25's one-file-per-YEAR shape rather than per-month.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.boundary_path = _write_symmetric_boundary(self.tmp_path / "boundary.geojson")
        self.out_dir = self.tmp_path / "out"

    def tearDown(self):
        self._tmpdir.cleanup()

    def _year_nc(self, name, year, value=5.0):
        n = 366 if pd.Timestamp(year, 1, 1).is_leap_year else 365
        return _write_synthetic_rainfall_nc(
            self.tmp_path / name, n_days=n, start=f"{year}-01-01",
            a_values=np.full(n, value), b_values=np.full(n, value),
        )

    def test_missing_boundary_reports_pending(self):
        result = pipeline.run_multi_year(raw_paths=[], boundary_path=self.tmp_path / "nope.geojson", out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_no_raw_files_reports_pending(self):
        # raw_dir MUST be an explicit empty temp dir here: `raw_paths=[]`
        # is falsy, so run_multi_year() falls back to discovering files
        # under `raw_dir`, which defaults to the REAL project raw
        # directory. Omitting raw_dir would make this test read real
        # production RF25 files instead of exercising the empty-input
        # path it's named for.
        empty = self.tmp_path / "empty_raw"
        empty.mkdir()
        result = pipeline.run_multi_year(raw_paths=[], boundary_path=self.boundary_path, out_dir=self.out_dir, raw_dir=empty)
        self.assertEqual(result["status"], "pending")
        self.assertIn("RF25_ind", result["reason"])

    def test_one_file_failing_validation_reports_blocked_with_filename(self):
        year2023 = self._year_nc("RF25_ind2023_rfp25.nc", 2023)
        bad = self.tmp_path / "RF25_ind2022_rfp25.nc"
        _write_synthetic_rainfall_nc(bad, n_days=365, start="2022-01-01", units="cm")
        result = pipeline.run_multi_year(raw_paths=[year2023, bad], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("RF25_ind2022_rfp25.nc", result["reason"])
        self.assertIn("units", result["reason"])

    def test_gap_between_years_reports_blocked(self):
        year1 = self._year_nc("RF25_ind2022_rfp25.nc", 2022)
        # A real day-level gap WITHIN the combined span (not an absent
        # whole year, which is a separate, earlier-checked failure mode).
        year2 = _write_synthetic_rainfall_nc(
            self.tmp_path / "RF25_ind2023_rfp25.nc", n_days=364, start="2023-01-02",
        )
        result = pipeline.run_multi_year(raw_paths=[year1, year2], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("gap", result["reason"])

    def test_overlapping_years_reports_blocked(self):
        year1 = self._year_nc("RF25_ind2022_rfp25.nc", 2022)
        # Deliberately mislabeled content: this "2023" file actually
        # starts in December 2022, so it overlaps year1's real dates.
        year2 = _write_synthetic_rainfall_nc(
            self.tmp_path / "RF25_ind2023_rfp25.nc", n_days=365, start="2022-12-01",
        )
        result = pipeline.run_multi_year(raw_paths=[year1, year2], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("duplicate", result["reason"])

    def test_missing_calendar_year_within_span_is_named_explicitly(self):
        # 2021 and 2023 acquired, 2022 never acquired: must name the
        # specific absent year rather than reporting an opaque
        # day-count/gap mismatch, and must not silently splice 2021->2023.
        year2021 = self._year_nc("RF25_ind2021_rfp25.nc", 2021, value=1.0)
        year2023 = self._year_nc("RF25_ind2023_rfp25.nc", 2023, value=3.0)

        result = pipeline.run_multi_year(raw_paths=[year2021, year2023], boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "blocked")
        self.assertIn("2022", result["reason"])
        self.assertEqual(result["years_missing"], [2022])
        self.assertFalse((self.out_dir / "rainfall.csv").exists())

    def test_inconsistent_grid_across_years_reports_blocked(self):
        year1 = self._year_nc("RF25_ind2022_rfp25.nc", 2022)
        # A different cell set (only cell A present at all, not both) —
        # the historical record must not silently represent two
        # different spatial footprints as one continuous series.
        n = 365
        times = pd.date_range("2023-01-01", periods=n, freq="D")
        values = np.full((n, 1, 1), 5.0, dtype="float32")
        ds = xr.Dataset(
            {"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], values, {"units": "mm", "missing_value": MISSING})},
            coords={"TIME": times, "LATITUDE": [CELL_LAT], "LONGITUDE": [LON_A]},
        )
        year2 = self.tmp_path / "RF25_ind2023_rfp25.nc"
        ds.to_netcdf(year2, encoding={"RAINFALL": {"_FillValue": MISSING}})

        result = pipeline.run_multi_year(raw_paths=[year1, year2], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("consistent grid", result["reason"])

    def test_combines_out_of_order_years_chronologically_with_correct_values(self):
        year2023 = self._year_nc("RF25_ind2023_rfp25.nc", 2023, value=9.0)
        year2021 = self._year_nc("RF25_ind2021_rfp25.nc", 2021, value=1.0)
        year2022 = self._year_nc("RF25_ind2022_rfp25.nc", 2022, value=5.0)

        # Deliberately passed out of chronological order — real
        # ordering must come from each file's own TIME coordinate.
        result = pipeline.run_multi_year(
            raw_paths=[year2023, year2021, year2022], boundary_path=self.boundary_path, out_dir=self.out_dir,
        )

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["date_range"], ["2021-01-01", "2023-12-31"])
        self.assertEqual(result["source_years"], [2021, 2022, 2023])

        df = pd.read_csv(result["output"]).set_index("date")
        self.assertAlmostEqual(df.loc["2021-06-15", "value"], 1.0, places=6)
        self.assertAlmostEqual(df.loc["2022-06-15", "value"], 5.0, places=6)
        self.assertAlmostEqual(df.loc["2023-06-15", "value"], 9.0, places=6)

        import json
        meta = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(meta["source_years"], [2021, 2022, 2023])
        self.assertEqual(meta["n_source_years"], 3)
        self.assertIn("combined_years_verification", meta)

    def test_leap_day_is_preserved_across_a_year_boundary(self):
        # 2023-12-31 -> 2024-01-01 must stay contiguous, and 2024's own
        # leap day (02-29) must be present — a pipeline assuming a fixed
        # 365-day year would report a false gap in the 2024 file itself.
        year2023 = self._year_nc("RF25_ind2023_rfp25.nc", 2023, value=2.0)
        year2024 = self._year_nc("RF25_ind2024_rfp25.nc", 2024, value=4.0)

        result = pipeline.run_multi_year(raw_paths=[year2023, year2024], boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_days"], 365 + 366)
        dates = pd.read_csv(result["output"])["date"].tolist()
        self.assertIn("2024-02-29", dates)
        # No day-level gap either side of the year boundary.
        boundary_idx = dates.index("2023-12-31")
        self.assertEqual(dates[boundary_idx + 1], "2024-01-01")

    def test_discovery_finds_yearly_rf25_files_and_ignores_other_products(self):
        raw_dir = self.tmp_path / "raw"
        raw_dir.mkdir()
        for name in ("RF25_ind2022_rfp25.nc", "RF25_ind2023_rfp25.nc", "RF25_ind2024_rfp25.nc"):
            (raw_dir / name).write_bytes(b"")
        (raw_dir / "RF25_ind2023_rfp25.nc.json").write_text("{}")   # sidecar, not a source file
        (raw_dir / "Maxtemp_MaxT_2024.GRD").write_bytes(b"")         # different product
        (raw_dir / "era5_land_2024_01.nc").write_bytes(b"")          # different product

        found = [p.name for p in pipeline.discover_raw_files(raw_dir)]

        self.assertEqual(found, ["RF25_ind2022_rfp25.nc", "RF25_ind2023_rfp25.nc", "RF25_ind2024_rfp25.nc"])

    def test_discovery_on_empty_or_absent_dir_returns_nothing(self):
        self.assertEqual(pipeline.discover_raw_files(self.tmp_path / "does_not_exist"), [])
        empty = self.tmp_path / "empty"
        empty.mkdir()
        self.assertEqual(pipeline.discover_raw_files(empty), [])

    def test_ordering_and_gap_checks_come_from_time_coordinate_not_filename(self):
        # The file NAMED "2099" actually contains 2022's real dates —
        # ordering/contiguity must follow the verified TIME coordinate,
        # never the filename, exactly like the single-year path's
        # existing "never trust the filename" convention.
        mislabeled = self._year_nc("RF25_ind2099_rfp25.nc", 2022, value=7.0)
        real_2023 = self._year_nc("RF25_ind2023_rfp25.nc", 2023, value=9.0)

        result = pipeline.run_multi_year(raw_paths=[mislabeled, real_2023], boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["date_range"], ["2022-01-01", "2023-12-31"])


if __name__ == "__main__":
    unittest.main()
