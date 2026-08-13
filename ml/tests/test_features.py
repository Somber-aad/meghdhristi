import unittest

import pandas as pd

from ml.exceptions import DataUnavailableError
from ml.features import build_supervised_frame
from ml.tests.synthetic_fixtures import make_synthetic_daily_series


class TestFeatures(unittest.TestCase):
    def test_frame_shape_and_feature_columns(self):
        series = make_synthetic_daily_series(n_days=50)
        frame, feature_columns = build_supervised_frame(series, n_lags=5)
        self.assertEqual(feature_columns, ["lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "day_of_year", "month"])
        self.assertEqual(len(frame), 50 - 5)
        for col in ["target"] + feature_columns:
            self.assertIn(col, frame.columns)

    def test_lag_1_equals_previous_days_value(self):
        series = make_synthetic_daily_series(n_days=30)
        frame, _ = build_supervised_frame(series, n_lags=3)
        some_date = frame.index[10]
        previous_date = some_date - pd.Timedelta(days=1)
        self.assertAlmostEqual(frame.loc[some_date, "lag_1"], series.loc[previous_date], places=9)

    def test_target_equals_series_value_at_same_date(self):
        series = make_synthetic_daily_series(n_days=30)
        frame, _ = build_supervised_frame(series, n_lags=3)
        for date in frame.index[:5]:
            self.assertAlmostEqual(frame.loc[date, "target"], series.loc[date], places=9)

    def test_no_feature_depends_on_a_future_value(self):
        # The definitive leakage check: perturbing a value at date D must
        # not change any feature row dated at or before D. If a feature
        # ever reached forward in time, an earlier row would shift.
        series = make_synthetic_daily_series(n_days=60)
        frame, feature_columns = build_supervised_frame(series, n_lags=7)

        perturb_at = series.index[40]
        tampered = series.copy()
        tampered.loc[perturb_at] += 1000.0
        tampered_frame, _ = build_supervised_frame(tampered, n_lags=7)

        unaffected = frame.index[frame.index <= perturb_at]
        pd.testing.assert_frame_equal(
            frame.loc[unaffected, feature_columns],
            tampered_frame.loc[unaffected, feature_columns],
        )
        # Sanity: the perturbation *is* visible later, so the test isn't
        # vacuously passing on an inert change.
        later = frame.index[frame.index > perturb_at]
        self.assertFalse(
            frame.loc[later, feature_columns].equals(tampered_frame.loc[later, feature_columns])
        )

    def test_lags_reference_strictly_past_dates(self):
        # Values equal their day offset, so each lag_k must read exactly
        # k days back — verified by value, not just by shape.
        idx = pd.date_range("2024-01-01", periods=20, freq="D")
        series = pd.Series(range(20), index=idx, dtype="float64")
        frame, _ = build_supervised_frame(series, n_lags=3)

        for date, row in frame.iterrows():
            offset = (date - idx[0]).days
            self.assertEqual(row["target"], float(offset))
            for lag in (1, 2, 3):
                self.assertEqual(row[f"lag_{lag}"], float(offset - lag))

    def test_series_too_short_for_lags_raises(self):
        series = make_synthetic_daily_series(n_days=3)
        with self.assertRaises(DataUnavailableError):
            build_supervised_frame(series, n_lags=7)

    def test_non_datetime_index_raises(self):
        series = pd.Series([1.0, 2.0, 3.0])
        with self.assertRaises(TypeError):
            build_supervised_frame(series, n_lags=1)

    def test_invalid_n_lags_raises(self):
        series = make_synthetic_daily_series(n_days=30)
        with self.assertRaises(ValueError):
            build_supervised_frame(series, n_lags=0)


if __name__ == "__main__":
    unittest.main()
