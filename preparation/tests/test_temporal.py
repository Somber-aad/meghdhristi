import unittest

import pandas as pd

from preparation.temporal import align_to_daily


class TestTemporal(unittest.TestCase):
    def test_align_to_daily_mean_on_synthetic_hourly_series(self):
        idx = pd.date_range("2020-07-01", periods=48, freq="h")
        series = pd.Series(range(48), index=idx)
        daily = align_to_daily(series, method="mean")
        self.assertEqual(len(daily), 2)
        self.assertAlmostEqual(daily.iloc[0], sum(range(24)) / 24)

    def test_align_to_daily_sum(self):
        idx = pd.date_range("2020-07-01", periods=24, freq="h")
        series = pd.Series([1.0] * 24, index=idx)
        daily = align_to_daily(series, method="sum")
        self.assertEqual(daily.iloc[0], 24.0)

    def test_rejects_non_datetime_index(self):
        series = pd.Series([1, 2, 3])
        with self.assertRaises(TypeError):
            align_to_daily(series)


if __name__ == "__main__":
    unittest.main()
