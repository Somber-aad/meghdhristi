import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from preparation.pipelines import prepare_era5_land_humidity as pipeline
from preparation.units import kelvin_to_celsius, relative_humidity_from_dewpoint

# Single grid cell at (lat=19.0, lon=72.9), resolution 0.1deg -> footprint
# [72.85, 72.95] x [18.95, 19.05]. Boundary fully inside it.
CELL_LAT, CELL_LON, RES = 19.0, 72.9, 0.1
T2M_K, D2M_K = 300.0, 290.0


def _write_synthetic_nc(path: Path, n_hours: int = 48, t2m_k=T2M_K, d2m_k=D2M_K,
                         t2m_units="K", d2m_units="K", duplicate_last=False, drop_hour=False,
                         start="2024-01-01"):
    times = pd.date_range(start, periods=n_hours, freq="h")
    if duplicate_last:
        times = times.insert(len(times), times[-1])
    if drop_hour:
        times = times.delete(5)

    n = len(times)
    t2m = np.full((n, 1, 1), t2m_k, dtype="float32")
    d2m = np.full((n, 1, 1), d2m_k, dtype="float32")

    ds = xr.Dataset(
        {
            "t2m": (["valid_time", "latitude", "longitude"], t2m, {"units": t2m_units}),
            "d2m": (["valid_time", "latitude", "longitude"], d2m, {"units": d2m_units}),
        },
        coords={"valid_time": times, "latitude": [CELL_LAT], "longitude": [CELL_LON]},
    )
    ds.to_netcdf(path)
    return path


def _write_synthetic_boundary(path: Path):
    poly = box(CELL_LON - 0.03, CELL_LAT - 0.03, CELL_LON + 0.03, CELL_LAT + 0.03)
    gdf = gpd.GeoDataFrame({"name": ["TEST_FIXTURE_aoi"]}, geometry=[poly], crs="EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")
    return path


class TestPrepareEra5LandHumidity(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.boundary_path = _write_synthetic_boundary(self.tmp_path / "boundary.geojson")
        self.out_dir = self.tmp_path / "out"

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_raw_file_reports_pending(self):
        result = pipeline.run(raw_path=self.tmp_path / "nope.nc", boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_missing_boundary_reports_pending(self):
        raw_path = _write_synthetic_nc(self.tmp_path / "synthetic.nc")
        result = pipeline.run(raw_path=raw_path, boundary_path=self.tmp_path / "nope.geojson", out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_missing_variable_reports_blocked(self):
        raw_path = self.tmp_path / "synthetic.nc"
        times = pd.date_range("2024-01-01", periods=24, freq="h")
        ds = xr.Dataset(
            {"t2m": (["valid_time", "latitude", "longitude"], np.full((24, 1, 1), T2M_K, dtype="float32"), {"units": "K"})},
            coords={"valid_time": times, "latitude": [CELL_LAT], "longitude": [CELL_LON]},
        )
        ds.to_netcdf(raw_path)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("d2m", result["reason"])

    def test_wrong_units_reports_blocked(self):
        raw_path = _write_synthetic_nc(self.tmp_path / "synthetic.nc", t2m_units="degC")
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("units", result["reason"])

    def test_duplicate_timestamps_reports_blocked(self):
        raw_path = _write_synthetic_nc(self.tmp_path / "synthetic.nc", duplicate_last=True)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("duplicate", result["reason"])

    def test_time_gap_reports_blocked(self):
        raw_path = _write_synthetic_nc(self.tmp_path / "synthetic.nc", drop_hour=True)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("gaps", result["reason"])

    def test_no_grid_cell_overlaps_aoi_reports_blocked(self):
        raw_path = self.tmp_path / "synthetic.nc"
        times = pd.date_range("2024-01-01", periods=24, freq="h")
        ds = xr.Dataset(
            {
                "t2m": (["valid_time", "latitude", "longitude"], np.full((24, 1, 1), T2M_K, dtype="float32"), {"units": "K"}),
                "d2m": (["valid_time", "latitude", "longitude"], np.full((24, 1, 1), D2M_K, dtype="float32"), {"units": "K"}),
            },
            # Grid nowhere near the synthetic boundary at (19.0, 72.9).
            coords={"valid_time": times, "latitude": [0.0], "longitude": [0.0]},
        )
        ds.to_netcdf(raw_path)
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("overlaps", result["reason"])

    def test_end_to_end_produces_expected_daily_values_and_metadata(self):
        raw_path = _write_synthetic_nc(self.tmp_path / "synthetic.nc", n_hours=48)  # 2 full days
        result = pipeline.run(raw_path=raw_path, boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_days"], 2)

        temp_df = pd.read_csv(result["outputs"]["temperature"])
        hum_df = pd.read_csv(result["outputs"]["humidity"])
        self.assertEqual(len(temp_df), 2)
        self.assertEqual(len(hum_df), 2)

        expected_temp_c = kelvin_to_celsius(T2M_K)
        expected_rh = relative_humidity_from_dewpoint(kelvin_to_celsius(T2M_K), kelvin_to_celsius(D2M_K))
        for v in temp_df["value"]:
            self.assertAlmostEqual(v, expected_temp_c, places=6)
        for v in hum_df["value"]:
            self.assertAlmostEqual(v, expected_rh, places=6)

        import json
        temp_meta = json.loads(Path(result["outputs"]["temperature"] + ".meta.json").read_text())
        self.assertEqual(temp_meta["variable"], "temperature")
        self.assertEqual(temp_meta["unit_of_measure"], "degC")
        self.assertIn("aoi_cells_considered", temp_meta)
        self.assertIn(f"{CELL_LAT},{CELL_LON}", temp_meta["aoi_cells_considered"])

        hum_meta = json.loads(Path(result["outputs"]["humidity"] + ".meta.json").read_text())
        self.assertEqual(hum_meta["variable"], "humidity")
        self.assertEqual(hum_meta["unit_of_measure"], "percent (relative humidity)")


class TestRunMultiMonth(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.boundary_path = _write_synthetic_boundary(self.tmp_path / "boundary.geojson")
        self.out_dir = self.tmp_path / "out"

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_boundary_reports_pending(self):
        result = pipeline.run_multi_month(raw_paths=[], boundary_path=self.tmp_path / "nope.geojson", out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_one_missing_file_reports_pending_with_filename(self):
        jan = _write_synthetic_nc(self.tmp_path / "jan.nc", n_hours=24, start="2024-01-01")
        result = pipeline.run_multi_month(raw_paths=[jan, self.tmp_path / "nope.nc"], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")
        self.assertIn("nope.nc", result["reason"])

    def test_one_file_failing_validation_reports_blocked_with_filename(self):
        jan = _write_synthetic_nc(self.tmp_path / "jan.nc", n_hours=24, start="2024-01-01")
        bad = _write_synthetic_nc(self.tmp_path / "bad.nc", n_hours=24, start="2024-01-02", t2m_units="degC")
        result = pipeline.run_multi_month(raw_paths=[jan, bad], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("bad.nc", result["reason"])
        self.assertIn("units", result["reason"])

    def test_gap_between_months_reports_blocked(self):
        month1 = _write_synthetic_nc(self.tmp_path / "m1.nc", n_hours=24 * 3, start="2024-01-01")
        # Leaves a 24h gap: month1 ends 2024-01-03 23:00, month2 starts 2024-01-05 00:00.
        month2 = _write_synthetic_nc(self.tmp_path / "m2.nc", n_hours=24 * 3, start="2024-01-05")
        result = pipeline.run_multi_month(raw_paths=[month1, month2], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("gap", result["reason"])

    def test_overlapping_months_reports_blocked(self):
        month1 = _write_synthetic_nc(self.tmp_path / "m1.nc", n_hours=24 * 3, start="2024-01-01")
        # Overlaps: month1 covers Jan1-3, month2 starts Jan2 (overlapping timestamps).
        month2 = _write_synthetic_nc(self.tmp_path / "m2.nc", n_hours=24 * 3, start="2024-01-02")
        result = pipeline.run_multi_month(raw_paths=[month1, month2], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("duplicate", result["reason"])

    def test_combines_out_of_order_files_chronologically_with_correct_values(self):
        jan = _write_synthetic_nc(self.tmp_path / "jan.nc", n_hours=24 * 3, start="2024-01-01", t2m_k=290.0, d2m_k=280.0)
        feb = _write_synthetic_nc(self.tmp_path / "feb.nc", n_hours=24 * 3, start="2024-01-04", t2m_k=295.0, d2m_k=285.0)
        mar = _write_synthetic_nc(self.tmp_path / "mar.nc", n_hours=24 * 3, start="2024-01-07", t2m_k=300.0, d2m_k=290.0)

        # Deliberately passed out of chronological order.
        result = pipeline.run_multi_month(raw_paths=[mar, jan, feb], boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_days"], 9)

        temp_df = pd.read_csv(result["outputs"]["temperature"]).set_index("date")
        self.assertAlmostEqual(temp_df.loc["2024-01-01", "value"], kelvin_to_celsius(290.0), places=6)
        self.assertAlmostEqual(temp_df.loc["2024-01-04", "value"], kelvin_to_celsius(295.0), places=6)
        self.assertAlmostEqual(temp_df.loc["2024-01-07", "value"], kelvin_to_celsius(300.0), places=6)

        import json
        meta = json.loads(Path(result["outputs"]["temperature"] + ".meta.json").read_text())
        self.assertEqual(len(meta["raw_input_paths"]), 3)
        self.assertIn("combined_months_verification", meta)

    def test_discovery_finds_monthly_files_and_ignores_other_files(self):
        # Discovery must scale to the eventual ~120-month history without
        # a per-month code edit, and must not sweep up sibling metadata
        # sidecars or unrelated products (the real raw dir also holds
        # IMD .GRD/.nc files).
        raw_dir = self.tmp_path / "raw"
        raw_dir.mkdir()
        for name in ("era5_land_2019_07.nc", "era5_land_2024_01.nc", "era5_land_2024_02.nc"):
            (raw_dir / name).write_bytes(b"")
        (raw_dir / "era5_land_2024_01.json").write_text("{}")      # sidecar, not a source file
        (raw_dir / "Maxtemp_MaxT_2024.GRD").write_bytes(b"")        # different product
        (raw_dir / "RF25_ind2024_rfp25.nc").write_bytes(b"")        # different product

        found = [p.name for p in pipeline.discover_raw_files(raw_dir)]

        self.assertEqual(found, ["era5_land_2019_07.nc", "era5_land_2024_01.nc", "era5_land_2024_02.nc"])

    def test_discovery_on_empty_or_absent_dir_returns_nothing(self):
        self.assertEqual(pipeline.discover_raw_files(self.tmp_path / "does_not_exist"), [])
        empty = self.tmp_path / "empty"
        empty.mkdir()
        self.assertEqual(pipeline.discover_raw_files(empty), [])

    def test_run_multi_month_reports_pending_when_no_files_discovered(self):
        empty = self.tmp_path / "empty_raw"
        empty.mkdir()
        result = pipeline.run_multi_month(boundary_path=self.boundary_path, out_dir=self.out_dir, raw_dir=empty)
        self.assertEqual(result["status"], "pending")
        self.assertIn("no ERA5-Land raw files", result["reason"])

    def test_sidecar_path_is_associated_by_exact_stem(self):
        self.assertEqual(
            pipeline.sidecar_path(Path("data/raw/x/era5_land_2024_02.nc")).name,
            "era5_land_2024_02.json",
        )

    def test_missing_months_reports_absences_within_span_only(self):
        # Gaps inside the acquired span are reported...
        self.assertEqual(
            pipeline.missing_months(["2024-01", "2024-02", "2024-05"]),
            ["2024-03", "2024-04"],
        )
        # ...and a contiguous run has none.
        self.assertEqual(pipeline.missing_months(["2024-01", "2024-02", "2024-03"]), [])
        # No span, nothing to report — never invents an expected start.
        self.assertEqual(pipeline.missing_months([]), [])
        self.assertEqual(pipeline.missing_months(["2024-06"]), [])
        # Spans a year boundary and a leap February.
        self.assertEqual(pipeline.missing_months(["2023-12", "2024-03"]), ["2024-01", "2024-02"])

    def test_absent_month_blocks_with_the_specific_month_named(self):
        # Jan + Mar acquired, Feb never acquired: must name 2024-02
        # rather than reporting an opaque hour-count mismatch, and must
        # not silently produce a spliced Jan->Mar series.
        jan = _write_synthetic_nc(self.tmp_path / "a.nc", n_hours=72, t2m_k=290.0, start="2024-01-01")
        mar = _write_synthetic_nc(self.tmp_path / "b.nc", n_hours=72, t2m_k=300.0, start="2024-03-01")

        result = pipeline.run_multi_month(raw_paths=[jan, mar], boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "blocked")
        self.assertIn("2024-02", result["reason"])
        self.assertEqual(result["months_missing"], ["2024-02"])
        self.assertFalse((self.out_dir / "humidity.csv").exists())

    def test_leap_day_is_preserved_across_a_february_boundary(self):
        # 2024-02-28 -> 02-29 -> 03-01 must stay contiguous: a pipeline
        # assuming a 28-day February would drop the leap day or report a
        # false gap here.
        feb = _write_synthetic_nc(self.tmp_path / "feb.nc", n_hours=48, t2m_k=290.0, start="2024-02-28")
        mar = _write_synthetic_nc(self.tmp_path / "mar.nc", n_hours=24, t2m_k=300.0, start="2024-03-01")

        result = pipeline.run_multi_month(raw_paths=[feb, mar], boundary_path=self.boundary_path, out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_days"], 3)
        dates = pd.read_csv(result["outputs"]["humidity"])["date"].tolist()
        self.assertEqual(dates, ["2024-02-28", "2024-02-29", "2024-03-01"])

    def test_metadata_records_sidecar_association_and_absences(self):
        # Full calendar months (Jan 744h, Feb 696h — 2024 is a leap year)
        # so the series is genuinely contiguous and the run reaches the
        # metadata-writing stage.
        jan = _write_synthetic_nc(self.tmp_path / "jan.nc", n_hours=744, start="2024-01-01")
        feb = _write_synthetic_nc(self.tmp_path / "feb.nc", n_hours=696, start="2024-02-01")
        pipeline.sidecar_path(jan).write_text("{}")  # only jan has one

        result = pipeline.run_multi_month(raw_paths=[jan, feb], boundary_path=self.boundary_path, out_dir=self.out_dir)
        self.assertEqual(result["status"], "prepared")

        import json
        meta = json.loads(Path(result["outputs"]["humidity"] + ".meta.json").read_text())
        self.assertEqual(meta["source_months"], ["2024-01", "2024-02"])
        self.assertEqual(meta["n_source_months"], 2)
        self.assertIsNotNone(meta["raw_file_metadata_sidecars"]["jan.nc"])
        self.assertIsNone(meta["raw_file_metadata_sidecars"]["feb.nc"])
        self.assertEqual(meta["raw_files_without_metadata_sidecar"], ["feb.nc"])


if __name__ == "__main__":
    unittest.main()
