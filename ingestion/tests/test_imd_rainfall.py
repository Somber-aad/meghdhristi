import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from ingestion.providers import imd_rainfall

MISSING = -999.0


def _write_year_nc(path: Path, year: int, n_days: int = None, units="mm",
                    lat=19.0, lon=72.875, offset_days: int = 0):
    import calendar
    if n_days is None:
        n_days = 366 if calendar.isleap(year) else 365
    start = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=offset_days)
    times = pd.date_range(start, periods=n_days, freq="D")
    values = np.full((n_days, 1, 1), 5.0, dtype="float32")
    ds = xr.Dataset(
        {"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], values, {"units": units, "missing_value": MISSING})},
        coords={"TIME": times, "LATITUDE": [lat], "LONGITUDE": [lon]},
    )
    ds.to_netcdf(path, encoding={"RAINFALL": {"_FillValue": MISSING}})
    return path


class TestValidateYearFile(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_file_is_invalid(self):
        result = imd_rainfall.validate_year_file(self.tmp_path / "nope.nc", 2023)
        self.assertFalse(result["valid"])

    def test_unreadable_file_is_invalid(self):
        path = self.tmp_path / "garbage.nc"
        path.write_bytes(b"not netcdf")
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])

    def test_complete_non_leap_year_is_valid(self):
        path = _write_year_nc(self.tmp_path / "2023.nc", 2023)
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertTrue(result["valid"], result["reason"])

    def test_complete_leap_year_is_valid_with_366_days(self):
        path = _write_year_nc(self.tmp_path / "2024.nc", 2024)
        result = imd_rainfall.validate_year_file(path, 2024)
        self.assertTrue(result["valid"], result["reason"])

    def test_leap_year_file_checked_against_non_leap_year_is_invalid(self):
        # 366 real days, but requested/named as 2023 (non-leap) -> count mismatch.
        path = _write_year_nc(self.tmp_path / "mislabeled.nc", 2024, n_days=366)
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])

    def test_wrong_units_is_invalid(self):
        path = _write_year_nc(self.tmp_path / "2023.nc", 2023, units="cm")
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])
        self.assertIn("units", result["reason"])

    def test_incomplete_year_is_invalid(self):
        path = _write_year_nc(self.tmp_path / "2023.nc", 2023, n_days=100)
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])

    def test_content_from_a_different_year_is_detected(self):
        # File genuinely contains 2022 data but is validated as if it were
        # the 2023 file -- filename/content mismatch protection.
        path = _write_year_nc(self.tmp_path / "mislabeled.nc", 2022)
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])
        self.assertIn("outside calendar year", result["reason"])

    def test_all_missing_is_invalid(self):
        n_days = 365
        times = pd.date_range("2023-01-01", periods=n_days, freq="D")
        values = np.full((n_days, 1, 1), MISSING, dtype="float32")
        ds = xr.Dataset(
            {"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], values, {"units": "mm", "missing_value": MISSING})},
            coords={"TIME": times, "LATITUDE": [19.0], "LONGITUDE": [72.875]},
        )
        path = self.tmp_path / "2023.nc"
        ds.to_netcdf(path, encoding={"RAINFALL": {"_FillValue": MISSING}})
        result = imd_rainfall.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])
        self.assertIn("no actual data", result["reason"])


class TestRawFilename(unittest.TestCase):
    def test_matches_existing_convention(self):
        self.assertEqual(imd_rainfall.raw_filename(2024), "RF25_ind2024_rfp25.nc")
        self.assertEqual(imd_rainfall.raw_filename(2023), "RF25_ind2023_rfp25.nc")


if __name__ == "__main__":
    unittest.main()
