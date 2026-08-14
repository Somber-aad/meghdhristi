import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ingestion.providers import era5_land_humidity as era5

T2M_K, D2M_K = 300.0, 290.0
# Matches the real requested bbox exactly (preparation.pipelines.prepare_era5_land_humidity.REQUESTED_BBOX).
LAT, LON = 19.0, 72.9


def _write_month_nc(path: Path, year: int, month: int, n_hours: int = None,
                     t2m_units="K", d2m_units="K", offset_hours: int = 0,
                     lat=LAT, lon=LON):
    import calendar
    if n_hours is None:
        n_hours = calendar.monthrange(year, month)[1] * 24
    start = pd.Timestamp(year=year, month=month, day=1) + pd.Timedelta(hours=offset_hours)
    times = pd.date_range(start, periods=n_hours, freq="h")
    t2m = np.full((n_hours, 1, 1), T2M_K, dtype="float32")
    d2m = np.full((n_hours, 1, 1), D2M_K, dtype="float32")
    ds = xr.Dataset(
        {
            "t2m": (["valid_time", "latitude", "longitude"], t2m, {"units": t2m_units}),
            "d2m": (["valid_time", "latitude", "longitude"], d2m, {"units": d2m_units}),
        },
        coords={"valid_time": times, "latitude": [lat], "longitude": [lon]},
    )
    ds.to_netcdf(path)
    return path


class TestBuildRequest(unittest.TestCase):
    def test_field_names_and_area_order(self):
        req = era5.build_request(2023, 2)
        self.assertEqual(set(req.keys()), {"variable", "year", "month", "day", "time", "area", "data_format", "download_format"})
        self.assertEqual(req["area"], [19.3, 72.7, 18.9, 73.0])  # N, W, S, E
        self.assertEqual(req["data_format"], "netcdf")
        self.assertEqual(req["download_format"], "unarchived")

    def test_variables_match_required_vars_order(self):
        req = era5.build_request(2023, 1)
        self.assertEqual(req["variable"], ["2m_temperature", "2m_dewpoint_temperature"])

    def test_day_count_accounts_for_calendar(self):
        self.assertEqual(len(era5.build_request(2023, 2)["day"]), 28)  # 2023 not a leap year
        self.assertEqual(len(era5.build_request(2024, 2)["day"]), 29)  # 2024 is a leap year
        self.assertEqual(len(era5.build_request(2024, 4)["day"]), 30)
        self.assertEqual(len(era5.build_request(2024, 1)["day"]), 31)

    def test_time_covers_all_24_hours(self):
        self.assertEqual(len(era5.build_request(2023, 6)["time"]), 24)


class TestExpectedHourlyCount(unittest.TestCase):
    def test_leap_vs_non_leap_february(self):
        self.assertEqual(era5.expected_hourly_count(2023, 2), 28 * 24)
        self.assertEqual(era5.expected_hourly_count(2024, 2), 29 * 24)

    def test_30_and_31_day_months(self):
        self.assertEqual(era5.expected_hourly_count(2023, 4), 30 * 24)
        self.assertEqual(era5.expected_hourly_count(2023, 1), 31 * 24)


class TestValidateMonthFile(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_file_is_invalid(self):
        result = era5.validate_month_file(self.tmp_path / "nope.nc", 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("missing", result["reason"])

    def test_unreadable_file_is_invalid(self):
        path = self.tmp_path / "garbage.nc"
        path.write_bytes(b"not a netcdf file")
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("not readable", result["reason"])

    def test_complete_correct_month_is_valid(self):
        path = _write_month_nc(self.tmp_path / "jan.nc", 2023, 1)
        result = era5.validate_month_file(path, 2023, 1)
        self.assertTrue(result["valid"], result["reason"])

    def test_leap_february_is_valid_with_29_days(self):
        path = _write_month_nc(self.tmp_path / "feb.nc", 2024, 2)
        result = era5.validate_month_file(path, 2024, 2)
        self.assertTrue(result["valid"], result["reason"])

    def test_non_leap_february_rejects_29_days(self):
        # File actually has 29 days of hourly data but is being validated
        # against 2023 (not a leap year) -> incomplete/gap, must be caught.
        path = _write_month_nc(self.tmp_path / "feb.nc", 2024, 2, n_hours=29 * 24)
        result = era5.validate_month_file(path, 2023, 2)
        self.assertFalse(result["valid"])

    def test_incomplete_month_is_invalid(self):
        path = _write_month_nc(self.tmp_path / "jan.nc", 2023, 1, n_hours=100)  # far short of 31*24
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("744", result["reason"])

    def test_filename_content_mismatch_is_detected(self):
        # A file genuinely containing February data, checked against a
        # January request -- exactly the real Feb/Mar 2024 mismatch class
        # of bug documented in docs/DEVELOPMENT_LOG.md. Must not be
        # accepted just because the caller *asked* for January.
        path = _write_month_nc(self.tmp_path / "mislabeled.nc", 2023, 2)
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("outside the requested", result["reason"])

    def test_wrong_units_is_invalid(self):
        path = _write_month_nc(self.tmp_path / "jan.nc", 2023, 1, t2m_units="degC")
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("units", result["reason"])

    def test_gap_within_month_is_invalid(self):
        import calendar
        n_hours = calendar.monthrange(2023, 1)[1] * 24
        start = pd.Timestamp(2023, 1, 1)
        times = pd.date_range(start, periods=n_hours, freq="h").delete(5)  # drop one hour -> a real gap
        ds = xr.Dataset(
            {
                "t2m": (["valid_time", "latitude", "longitude"], np.full((len(times), 1, 1), T2M_K, dtype="float32"), {"units": "K"}),
                "d2m": (["valid_time", "latitude", "longitude"], np.full((len(times), 1, 1), D2M_K, dtype="float32"), {"units": "K"}),
            },
            coords={"valid_time": times, "latitude": [LAT], "longitude": [LON]},
        )
        path = self.tmp_path / "jan.nc"
        ds.to_netcdf(path)
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])

    def test_spatial_coverage_outside_bbox_is_invalid(self):
        # Grid nowhere near the requested Greater Mumbai bbox.
        path = _write_month_nc(self.tmp_path / "jan.nc", 2023, 1, lat=0.0, lon=0.0)
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("bbox", result["reason"])

    def test_all_nan_variable_is_invalid(self):
        import calendar
        n_hours = calendar.monthrange(2023, 1)[1] * 24
        times = pd.date_range("2023-01-01", periods=n_hours, freq="h")
        ds = xr.Dataset(
            {
                "t2m": (["valid_time", "latitude", "longitude"], np.full((n_hours, 1, 1), np.nan, dtype="float32"), {"units": "K"}),
                "d2m": (["valid_time", "latitude", "longitude"], np.full((n_hours, 1, 1), D2M_K, dtype="float32"), {"units": "K"}),
            },
            coords={"valid_time": times, "latitude": [LAT], "longitude": [LON]},
        )
        path = self.tmp_path / "jan.nc"
        ds.to_netcdf(path)
        result = era5.validate_month_file(path, 2023, 1)
        self.assertFalse(result["valid"])
        self.assertIn("no actual data", result["reason"])


if __name__ == "__main__":
    unittest.main()
