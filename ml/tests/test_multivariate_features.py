"""Experiment 2 framing tests: lag alignment, T+1 target alignment,
absence of future leakage, and feature-column construction.

Everything here runs on synthetic series (ml/tests/synthetic_fixtures.py)
— never on data/processed/ — so the suite proves the mechanics without
depending on, or writing to, real project artifacts.
"""
import unittest

import pandas as pd

from ml.dataset import align_daily_series
from ml.exceptions import DataUnavailableError
from ml.multivariate_features import build_multivariate_supervised_frame
from ml.tests.synthetic_fixtures import make_synthetic_daily_series


def counting_frame(n_days: int = 40, start: str = "2024-01-01") -> pd.DataFrame:
    """Frame whose values encode their own day offset, per variable, so a
    misaligned lag is visible as a wrong NUMBER rather than only a wrong
    shape. rainfall[i] = i, maximum_temperature[i] = 1000+i,
    humidity[i] = 2000+i.
    """
    index = pd.DatetimeIndex(pd.date_range(start, periods=n_days, freq="D"))
    return pd.DataFrame(
        {
            "rainfall": [float(i) for i in range(n_days)],
            "maximum_temperature": [1000.0 + i for i in range(n_days)],
            "humidity": [2000.0 + i for i in range(n_days)],
        },
        index=index,
    )


def synthetic_aligned(n_days: int = 120, start: str = "2024-01-01") -> pd.DataFrame:
    return pd.DataFrame({
        name: make_synthetic_daily_series(n_days=n_days, start=start, seed=seed)
        for seed, name in ((1, "rainfall"), (2, "maximum_temperature"), (3, "humidity"))
    })


class TestFeatureColumnConstruction(unittest.TestCase):
    def test_columns_are_variable_major_with_target_variable_first(self):
        frame, feature_columns = build_multivariate_supervised_frame(counting_frame(), n_lags=3)
        self.assertEqual(feature_columns, [
            "rainfall_lag_1", "rainfall_lag_2", "rainfall_lag_3",
            "maximum_temperature_lag_1", "maximum_temperature_lag_2", "maximum_temperature_lag_3",
            "humidity_lag_1", "humidity_lag_2", "humidity_lag_3",
            "day_of_year", "month",
        ])
        for column in ["target"] + feature_columns:
            self.assertIn(column, frame.columns)

    def test_feature_count_is_n_variables_times_n_lags_plus_calendar(self):
        _, feature_columns = build_multivariate_supervised_frame(counting_frame(), n_lags=7)
        self.assertEqual(len(feature_columns), 3 * 7 + 2)

    def test_no_covariate_appears_at_its_own_forecast_date(self):
        # A same-date covariate column (e.g. plain "humidity") would be
        # humidity(T+1) — future information. Only lag columns and
        # calendar columns may exist alongside the target.
        frame, feature_columns = build_multivariate_supervised_frame(counting_frame(), n_lags=3)
        self.assertEqual(set(frame.columns) - {"target"}, set(feature_columns))
        for variable in ("rainfall", "maximum_temperature", "humidity"):
            self.assertNotIn(variable, feature_columns)

    def test_row_count_loses_exactly_n_lags_rows(self):
        frame, _ = build_multivariate_supervised_frame(counting_frame(n_days=40), n_lags=7)
        self.assertEqual(len(frame), 40 - 7)

    def test_target_variable_must_exist(self):
        with self.assertRaises(ValueError):
            build_multivariate_supervised_frame(counting_frame(), target_column="soil_moisture")

    def test_invalid_n_lags_raises(self):
        with self.assertRaises(ValueError):
            build_multivariate_supervised_frame(counting_frame(), n_lags=0)

    def test_non_datetime_index_raises(self):
        frame = counting_frame().reset_index(drop=True)
        with self.assertRaises(TypeError):
            build_multivariate_supervised_frame(frame, n_lags=1)

    def test_unsorted_frame_raises_rather_than_lagging_wrongly(self):
        frame = counting_frame().iloc[::-1]
        with self.assertRaises(ValueError):
            build_multivariate_supervised_frame(frame, n_lags=1)

    def test_too_short_for_lags_raises(self):
        with self.assertRaises(DataUnavailableError):
            build_multivariate_supervised_frame(counting_frame(n_days=5), n_lags=7)


class TestLagAndTargetAlignment(unittest.TestCase):
    def test_every_lag_reads_exactly_k_days_back_for_every_variable(self):
        source = counting_frame(n_days=40)
        frame, _ = build_multivariate_supervised_frame(source, n_lags=7)
        start = source.index[0]

        for date, row in frame.iterrows():
            offset = (date - start).days
            for variable, base in (("rainfall", 0.0), ("maximum_temperature", 1000.0),
                                   ("humidity", 2000.0)):
                for lag in range(1, 8):
                    self.assertEqual(
                        row[f"{variable}_lag_{lag}"], base + offset - lag,
                        f"{variable}_lag_{lag} misaligned at {date.date()}",
                    )

    def test_lag_k_equals_source_value_k_calendar_days_earlier(self):
        source = synthetic_aligned(n_days=90)
        frame, _ = build_multivariate_supervised_frame(source, n_lags=7)
        date = frame.index[30]
        for variable in source.columns:
            for lag in range(1, 8):
                self.assertAlmostEqual(
                    frame.loc[date, f"{variable}_lag_{lag}"],
                    source.loc[date - pd.Timedelta(days=lag), variable],
                    places=9,
                )

    def test_target_is_rainfall_at_the_forecast_date(self):
        # The row is indexed by the forecast date T+1, so target ==
        # rainfall at the row's own date, and rainfall_lag_1 == rainfall
        # on T (one day earlier). Together these pin down the T+1 target
        # framing exactly.
        source = synthetic_aligned(n_days=90)
        frame, _ = build_multivariate_supervised_frame(source, n_lags=7)
        for date in frame.index[:10]:
            self.assertAlmostEqual(frame.loc[date, "target"], source.loc[date, "rainfall"], places=9)
            self.assertAlmostEqual(
                frame.loc[date, "rainfall_lag_1"],
                source.loc[date - pd.Timedelta(days=1), "rainfall"],
                places=9,
            )

    def test_target_uses_no_covariate_from_the_forecast_date(self):
        # Perturbing the covariates ONLY on the forecast date must leave
        # that row's features untouched — the covariate value at T+1 is
        # not admissible information.
        source = counting_frame(n_days=40)
        frame, feature_columns = build_multivariate_supervised_frame(source, n_lags=7)

        date = frame.index[20]
        tampered = source.copy()
        tampered.loc[date, ["maximum_temperature", "humidity"]] += 5000.0
        tampered_frame, _ = build_multivariate_supervised_frame(tampered, n_lags=7)

        pd.testing.assert_series_equal(
            frame.loc[date, feature_columns], tampered_frame.loc[date, feature_columns]
        )

    def test_calendar_features_come_from_the_row_date(self):
        source = counting_frame(n_days=40, start="2024-02-25")
        frame, _ = build_multivariate_supervised_frame(source, n_lags=7)
        for date, row in frame.iterrows():
            self.assertEqual(row["day_of_year"], date.dayofyear)
            self.assertEqual(row["month"], date.month)


class TestNoFutureLeakage(unittest.TestCase):
    def test_perturbing_a_future_value_changes_no_earlier_feature_row(self):
        # The definitive leakage check, applied to every variable at
        # once: if any feature reached forward in time, an earlier row's
        # features would move.
        source = synthetic_aligned(n_days=120)
        frame, feature_columns = build_multivariate_supervised_frame(source, n_lags=7)

        perturb_at = source.index[80]
        tampered = source.copy()
        tampered.loc[perturb_at, :] += 1000.0
        tampered_frame, _ = build_multivariate_supervised_frame(tampered, n_lags=7)

        unaffected = frame.index[frame.index <= perturb_at]
        pd.testing.assert_frame_equal(
            frame.loc[unaffected, feature_columns],
            tampered_frame.loc[unaffected, feature_columns],
        )
        # Sanity: the perturbation IS visible afterwards, so the
        # assertion above is not passing vacuously on an inert change.
        later = frame.index[frame.index > perturb_at]
        self.assertFalse(
            frame.loc[later, feature_columns].equals(tampered_frame.loc[later, feature_columns])
        )

    def test_leakage_check_per_variable(self):
        source = synthetic_aligned(n_days=120)
        frame, feature_columns = build_multivariate_supervised_frame(source, n_lags=7)
        perturb_at = source.index[80]

        for variable in source.columns:
            tampered = source.copy()
            tampered.loc[perturb_at, variable] += 1000.0
            tampered_frame, _ = build_multivariate_supervised_frame(tampered, n_lags=7)
            unaffected = frame.index[frame.index <= perturb_at]
            pd.testing.assert_frame_equal(
                frame.loc[unaffected, feature_columns],
                tampered_frame.loc[unaffected, feature_columns],
                obj=f"features at/before {perturb_at.date()} after perturbing {variable}",
            )


class TestMissingValueHandling(unittest.TestCase):
    def test_rows_depending_on_a_missing_covariate_are_dropped_not_filled(self):
        source = counting_frame(n_days=40)
        source.loc[source.index[10], "humidity"] = float("nan")
        frame, _ = build_multivariate_supervised_frame(source, n_lags=7)

        # A humidity gap at position 10 is read by the rows whose lag
        # window covers it — positions 11..17 — which are dropped rather
        # than imputed. Position 10 itself is unaffected: a row never
        # reads any covariate at its own (forecast) date, which is the
        # timing contract restated as a null-handling consequence.
        for date in source.index[11:18]:
            self.assertNotIn(date, frame.index)
        self.assertIn(source.index[10], frame.index)
        self.assertIn(source.index[18], frame.index)
        self.assertFalse(frame.isna().any().any())

    def test_no_nan_survives_into_the_feature_matrix(self):
        source = synthetic_aligned(n_days=90)
        source.loc[source.index[40], "maximum_temperature"] = float("nan")
        source.loc[source.index[55], "rainfall"] = float("nan")
        frame, feature_columns = build_multivariate_supervised_frame(source, n_lags=7)
        self.assertFalse(frame[feature_columns + ["target"]].isna().any().any())


class TestExperiment1Comparability(unittest.TestCase):
    def test_same_index_and_targets_as_the_single_variable_framing(self):
        # Experiment 2 must be evaluated on exactly the same observations
        # as Experiment 1. With the same lag depth and the same gapless
        # calendar, both framings must produce an identical index and
        # identical targets — otherwise the two runs' metrics are not
        # comparable and any reported delta is meaningless.
        from ml.features import build_supervised_frame

        source = synthetic_aligned(n_days=200)
        univariate, _ = build_supervised_frame(source["rainfall"], n_lags=7)
        multivariate, _ = build_multivariate_supervised_frame(source, n_lags=7)

        pd.testing.assert_index_equal(univariate.index, multivariate.index)
        pd.testing.assert_series_equal(
            univariate["target"], multivariate["target"], check_names=False
        )
        for lag in range(1, 8):
            pd.testing.assert_series_equal(
                univariate[f"lag_{lag}"], multivariate[f"rainfall_lag_{lag}"], check_names=False
            )


class TestAlignedFramePreconditions(unittest.TestCase):
    def test_align_then_frame_round_trip(self):
        # The real path: three independently-loaded series -> aligned
        # frame -> supervised frame.
        series = {
            "rainfall": make_synthetic_daily_series(n_days=120, seed=1),
            "maximum_temperature": make_synthetic_daily_series(n_days=120, seed=2),
            "humidity": make_synthetic_daily_series(n_days=120, seed=3),
        }
        aligned = align_daily_series(series)
        frame, feature_columns = build_multivariate_supervised_frame(aligned, n_lags=7)
        self.assertEqual(len(frame), 120 - 7)
        self.assertEqual(len(feature_columns), 3 * 7 + 2)


if __name__ == "__main__":
    unittest.main()
