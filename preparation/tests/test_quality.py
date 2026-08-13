import unittest

import numpy as np

from preparation.quality import (
    detect_duplicate_timestamps,
    flag_outliers_iqr,
    invalid_coordinates,
    missing_value_report,
)


class TestQuality(unittest.TestCase):
    def test_missing_value_report_counts_nan(self):
        arr = np.array([1.0, np.nan, 3.0, np.nan])
        report = missing_value_report(arr)
        self.assertEqual(report["missing_cells"], 2)
        self.assertEqual(report["total_cells"], 4)
        self.assertEqual(report["missing_pct"], 50.0)

    def test_missing_value_report_counts_nodata_sentinel(self):
        arr = np.array([1.0, -9999.0, 3.0])
        report = missing_value_report(arr, nodata=-9999.0)
        self.assertEqual(report["missing_cells"], 1)

    def test_detect_duplicate_timestamps(self):
        ts = ["2020-01-01", "2020-01-02", "2020-01-01"]
        self.assertEqual(detect_duplicate_timestamps(ts), ["2020-01-01"])

    def test_flag_outliers_iqr_marks_but_does_not_remove(self):
        values = [10, 11, 9, 10, 12, 500]
        mask = flag_outliers_iqr(values)
        self.assertEqual(len(mask), len(values))
        self.assertTrue(mask[-1])
        self.assertFalse(mask[0])

    def test_invalid_coordinates_detects_out_of_range(self):
        lon = [72.8, 200.0, -72.8]
        lat = [19.0, 19.0, 95.0]
        bad = invalid_coordinates(lon, lat)
        self.assertEqual(bad, [1, 2])


if __name__ == "__main__":
    unittest.main()
