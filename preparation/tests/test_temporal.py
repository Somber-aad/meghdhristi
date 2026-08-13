import unittest

import pandas as pd

from preparation.temporal import align_to_daily, contiguous_periods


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

    def test_contiguous_periods_collapses_a_single_run(self):
        dates = pd.date_range("2024-04-01", "2024-12-31", freq="D")
        self.assertEqual(contiguous_periods(dates), [["2024-04-01", "2024-12-31"]])

    def test_contiguous_periods_splits_on_gaps(self):
        dates = list(pd.date_range("2024-01-01", "2024-01-05", freq="D")) + \
                list(pd.date_range("2024-03-10", "2024-03-12", freq="D"))
        self.assertEqual(
            contiguous_periods(dates),
            [["2024-01-01", "2024-01-05"], ["2024-03-10", "2024-03-12"]],
        )

    def test_contiguous_periods_handles_empty_single_and_unsorted_input(self):
        self.assertEqual(contiguous_periods([]), [])
        self.assertEqual(contiguous_periods(pd.to_datetime(["2024-05-05"])), [["2024-05-05", "2024-05-05"]])
        unsorted_with_dupes = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-01"])
        self.assertEqual(contiguous_periods(unsorted_with_dupes), [["2024-01-01", "2024-01-03"]])

    def test_contiguous_periods_spans_leap_day_without_splitting(self):
        # Feb 28 -> Feb 29 -> Mar 1 in 2024 is contiguous; a helper
        # assuming a 28-day February would wrongly split here.
        dates = pd.date_range("2024-02-28", "2024-03-01", freq="D")
        self.assertEqual(contiguous_periods(dates), [["2024-02-28", "2024-03-01"]])


if __name__ == "__main__":
    unittest.main()
