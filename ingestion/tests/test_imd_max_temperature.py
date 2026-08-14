import tempfile
import unittest
from pathlib import Path

import numpy as np

from ingestion.providers import imd_max_temperature

N_LAT, N_LON = imd_max_temperature.N_LAT, imd_max_temperature.N_LON


def _write_grd(path: Path, n_days: int, fill_value: float = 25.0):
    arr = np.full((n_days, N_LAT, N_LON), fill_value, dtype="<f4")
    arr.tofile(path)
    return arr


class TestValidateYearFile(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_file_is_invalid(self):
        result = imd_max_temperature.validate_year_file(self.tmp_path / "nope.GRD", 2023)
        self.assertFalse(result["valid"])

    def test_correct_non_leap_year_size_is_valid(self):
        path = self.tmp_path / "2023.GRD"
        _write_grd(path, 365)
        result = imd_max_temperature.validate_year_file(path, 2023)
        self.assertTrue(result["valid"], result["reason"])

    def test_correct_leap_year_size_is_valid(self):
        path = self.tmp_path / "2024.GRD"
        _write_grd(path, 366)
        result = imd_max_temperature.validate_year_file(path, 2024)
        self.assertTrue(result["valid"], result["reason"])

    def test_leap_year_sized_file_checked_against_non_leap_year_is_invalid(self):
        # Real byte-size mismatch protection: a 366-day file must not
        # silently pass as a 365-day (non-leap) year.
        path = self.tmp_path / "mislabeled.GRD"
        _write_grd(path, 366)
        result = imd_max_temperature.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])

    def test_truncated_file_is_invalid(self):
        path = self.tmp_path / "2023.GRD"
        path.write_bytes(b"\x00" * 100)
        result = imd_max_temperature.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])

    def test_all_missing_is_invalid(self):
        path = self.tmp_path / "2023.GRD"
        _write_grd(path, 365, fill_value=99.9)  # IMD's documented UNDEF sentinel
        result = imd_max_temperature.validate_year_file(path, 2023)
        self.assertFalse(result["valid"])
        self.assertIn("no actual data", result["reason"])


class TestRawFilename(unittest.TestCase):
    def test_matches_existing_convention(self):
        self.assertEqual(imd_max_temperature.raw_filename(2024), "Maxtemp_MaxT_2024.GRD")
        self.assertEqual(imd_max_temperature.raw_filename(2023), "Maxtemp_MaxT_2023.GRD")


if __name__ == "__main__":
    unittest.main()
