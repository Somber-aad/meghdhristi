import unittest

import numpy as np
import pandas as pd

from ml.rainfall_profile import (
    MIN_WET_DAYS_TEST,
    WET_DAY_THRESHOLD_MM,
    assess_training_readiness,
    monthly_rainfall_summary,
    rainfall_distribution,
)


def _series(values, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(np.asarray(values, dtype="float64"), index=idx)


def _monsoon_like(n_years: int = 2, start_year: int = 2023) -> pd.Series:
    """Synthetic rainfall with Mumbai-like seasonality: dry most of the
    year, concentrated June-September rain. Deliberately synthetic — the
    real series is never read by tests.
    """
    idx = pd.date_range(f"{start_year}-01-01", periods=365 * n_years, freq="D")
    rng = np.random.default_rng(7)
    values = np.zeros(len(idx))
    monsoon = idx.month.isin([6, 7, 8, 9])
    values[monsoon] = rng.gamma(shape=2.0, scale=8.0, size=monsoon.sum())
    return pd.Series(values, index=idx)


class TestRainfallDistribution(unittest.TestCase):
    def test_separates_zero_mass_from_positive_tail(self):
        # 8 dry days + 2 wet: the overall median is 0 while the wet-day
        # mean is large — reporting only one of them would mislead.
        profile = rainfall_distribution(_series([0, 0, 0, 0, 0, 0, 0, 0, 10.0, 30.0]))

        self.assertEqual(profile["n_days"], 10)
        self.assertEqual(profile["n_wet_days"], 2)
        self.assertEqual(profile["n_dry_days"], 8)
        self.assertEqual(profile["dry_day_fraction"], 0.8)
        self.assertEqual(profile["median_mm"], 0.0)
        self.assertEqual(profile["mean_mm"], 4.0)
        self.assertEqual(profile["wet_day_mean_mm"], 20.0)
        self.assertEqual(profile["max_mm"], 30.0)
        self.assertEqual(profile["total_mm"], 40.0)

    def test_trace_values_count_as_dry(self):
        # Values at/below the trace threshold are measurement noise, not
        # rainfall events to forecast.
        profile = rainfall_distribution(_series([0.0, WET_DAY_THRESHOLD_MM, 0.05, 5.0]))
        self.assertEqual(profile["n_wet_days"], 1)
        self.assertEqual(profile["n_dry_days"], 3)

    def test_all_dry_series_reports_no_wet_day_statistics(self):
        profile = rainfall_distribution(_series([0.0] * 30))
        self.assertEqual(profile["n_wet_days"], 0)
        self.assertIsNone(profile["wet_day_mean_mm"])
        self.assertIsNone(profile["wet_day_median_mm"])
        self.assertEqual(profile["max_mm"], 0.0)

    def test_empty_series_raises(self):
        with self.assertRaises(ValueError):
            rainfall_distribution(pd.Series([], dtype="float64"))

    def test_monthly_summary_reports_totals_and_wet_days(self):
        values = [0.0] * 31 + [10.0] * 29  # dry January, wet February 2024 (leap)
        summary = monthly_rainfall_summary(_series(values))

        self.assertEqual(summary["2024-01"]["total_mm"], 0.0)
        self.assertEqual(summary["2024-01"]["n_wet_days"], 0)
        self.assertEqual(summary["2024-02"]["total_mm"], 290.0)
        self.assertEqual(summary["2024-02"]["n_wet_days"], 29)

    def test_monthly_summary_requires_datetime_index(self):
        with self.assertRaises(TypeError):
            monthly_rainfall_summary(pd.Series([1.0, 2.0]))


class TestTrainingReadiness(unittest.TestCase):
    def test_dry_test_window_is_not_ready_even_with_ample_rows(self):
        # THE case that blocks this project: a full year of data whose
        # chronological test window lands in the dry season. Row count is
        # generous (365) and the series has plenty of total rainfall, but
        # the window it would be judged on has no rain in it.
        one_year = _monsoon_like(n_years=1, start_year=2024)
        verdict = assess_training_readiness(one_year)

        self.assertFalse(verdict["ready"])
        self.assertIn("test window", verdict["reason"])
        self.assertEqual(verdict["splits"]["test"]["n_wet_days"], 0)
        # Not a row-count problem — the training window is rich.
        self.assertGreater(verdict["splits"]["train"]["n_wet_days"], 60)

    def test_two_monsoon_cycles_are_ready(self):
        # Two years puts a complete monsoon in training and a real
        # monsoon tail in the test window.
        verdict = assess_training_readiness(_monsoon_like(n_years=2))

        self.assertTrue(verdict["ready"], verdict["reason"])
        self.assertGreaterEqual(verdict["splits"]["test"]["n_wet_days"], MIN_WET_DAYS_TEST)
        self.assertGreater(verdict["splits"]["train"]["n_wet_days"], 60)

    def test_all_dry_series_is_not_ready(self):
        verdict = assess_training_readiness(_series([0.0] * 400))
        self.assertFalse(verdict["ready"])
        self.assertEqual(verdict["splits"]["test"]["n_wet_days"], 0)

    def test_too_short_for_a_split_is_not_ready(self):
        verdict = assess_training_readiness(_series([5.0] * 3))
        self.assertFalse(verdict["ready"])
        self.assertIn("split", verdict["reason"])

    def test_split_windows_are_chronological_and_non_overlapping(self):
        # The verdict must describe the same ordering ml.split produces,
        # otherwise it would be vouching for a different experiment.
        verdict = assess_training_readiness(_monsoon_like(n_years=2))
        train, val, test = (verdict["splits"][k]["date_range"] for k in ("train", "val", "test"))

        self.assertLess(train[1], val[0])
        self.assertLess(val[1], test[0])
        total = sum(verdict["splits"][k]["n_days"] for k in ("train", "val", "test"))
        self.assertEqual(total, verdict["n_days"])

    def test_requires_datetime_index(self):
        with self.assertRaises(TypeError):
            assess_training_readiness(pd.Series([1.0] * 100))


if __name__ == "__main__":
    unittest.main()
