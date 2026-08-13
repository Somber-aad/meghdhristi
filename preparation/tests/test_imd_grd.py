import tempfile
import unittest
from pathlib import Path

import numpy as np

from preparation.imd_grd import read_grd


class TestReadGrd(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_reads_correct_shape_and_values(self):
        n_days, n_lat, n_lon = 3, 2, 4
        values = np.arange(n_days * n_lat * n_lon, dtype="<f4").reshape(n_days, n_lat, n_lon)
        path = self.tmp_path / "synthetic.GRD"
        values.tofile(path)

        arr = read_grd(path, n_days=n_days, n_lat=n_lat, n_lon=n_lon)
        self.assertEqual(arr.shape, (n_days, n_lat, n_lon))
        np.testing.assert_allclose(arr, values)

    def test_missing_value_converted_to_nan(self):
        n_days, n_lat, n_lon = 1, 2, 2
        values = np.array([[[99.9, 25.0], [30.0, 99.9]]], dtype="<f4")
        path = self.tmp_path / "synthetic.GRD"
        values.tofile(path)

        arr = read_grd(path, n_days=n_days, n_lat=n_lat, n_lon=n_lon, missing_value=99.9)
        self.assertTrue(np.isnan(arr[0, 0, 0]))
        self.assertEqual(arr[0, 0, 1], 25.0)
        self.assertEqual(arr[0, 1, 0], 30.0)
        self.assertTrue(np.isnan(arr[0, 1, 1]))

    def test_little_endian_explicit(self):
        # Bytes for 99.9 as little-endian float32 (verified during
        # inspection: LE decodes to 99.9 exactly; BE decodes to a
        # physically nonsensical huge negative number).
        le_bytes = bytes([0xcd, 0xcc, 0xc7, 0x42])
        path = self.tmp_path / "synthetic.GRD"
        path.write_bytes(le_bytes)

        arr = read_grd(path, n_days=1, n_lat=1, n_lon=1, missing_value=99.9)
        # Correctly parsed as LE and recognized as the missing sentinel.
        self.assertTrue(np.isnan(arr[0, 0, 0]))

    def test_wrong_file_size_raises(self):
        path = self.tmp_path / "short.GRD"
        path.write_bytes(b"\x00" * 10)  # nowhere near 1*2*2*4 bytes
        with self.assertRaises(ValueError):
            read_grd(path, n_days=1, n_lat=2, n_lon=2)

    def test_leap_year_day_count_round_trips(self):
        n_days, n_lat, n_lon = 366, 1, 1
        values = np.full((n_days, n_lat, n_lon), 30.0, dtype="<f4")
        path = self.tmp_path / "synthetic_year.GRD"
        values.tofile(path)

        arr = read_grd(path, n_days=n_days, n_lat=n_lat, n_lon=n_lon)
        self.assertEqual(arr.shape[0], 366)


if __name__ == "__main__":
    unittest.main()
