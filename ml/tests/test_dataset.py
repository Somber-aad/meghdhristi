import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml.dataset import (
    MIN_OBSERVATIONS,
    align_daily_series,
    load_covariate_timeseries,
    load_variable_timeseries,
    timeseries_path,
)
from ml.exceptions import DataUnavailableError
from ml.tests.synthetic_fixtures import make_synthetic_daily_series, write_synthetic_csv


class TestDataset(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_unsupported_variable_rejected(self):
        with self.assertRaises(ValueError):
            load_variable_timeseries("population")  # static raster, not a daily series

    def test_missing_file_raises_data_unavailable(self):
        with self.assertRaises(DataUnavailableError):
            load_variable_timeseries("rainfall", path=self.tmp_path / "nope.csv")

    def test_mixed_availability_resolved_per_variable_in_synthetic_dir(self):
        # Exercises the contract's per-variable availability logic (some
        # variables prepared, some absent) against a synthetic directory.
        #
        # Deliberately NOT asserted against data/processed/: a test that
        # encodes "which real files currently exist" has to be edited
        # every time real data lands, and the edit is easy to get wrong
        # in a dangerous direction — that exact coupling is what let an
        # earlier version of the suite train a real model by accident
        # (see ml/pipeline.py's REAL-DATA TRAINING SAFETY note). The
        # project's real coverage is reported by `python -m ml.cli
        # status` and recorded in docs/CURRENT_STATE.md, not asserted
        # here.
        base_dir = self.tmp_path / "timeseries"
        for variable in ("temperature", "humidity"):
            write_synthetic_csv(timeseries_path(variable, base_dir), n_days=MIN_OBSERVATIONS + 31)

        for variable in ("temperature", "humidity"):
            series = load_variable_timeseries(variable, path=timeseries_path(variable, base_dir))
            self.assertGreaterEqual(len(series), MIN_OBSERVATIONS)

        for variable in ("rainfall", "soil_moisture"):
            with self.assertRaises(DataUnavailableError):
                load_variable_timeseries(variable, path=timeseries_path(variable, base_dir))

    def test_timeseries_path_honors_base_dir_override(self):
        # The override that lets every other test stay off real data.
        self.assertEqual(
            timeseries_path("rainfall", self.tmp_path),
            self.tmp_path / "rainfall.csv",
        )

    def test_malformed_columns_raises(self):
        path = self.tmp_path / "bad.csv"
        pd.DataFrame({"day": ["2020-01-01"], "amount": [1.0]}).to_csv(path, index=False)
        with self.assertRaises(DataUnavailableError):
            load_variable_timeseries("rainfall", path=path)

    def test_duplicate_dates_raises(self):
        path = self.tmp_path / "dupes.csv"
        pd.DataFrame({"date": ["2020-01-01", "2020-01-01"], "value": [1.0, 2.0]}).to_csv(path, index=False)
        with self.assertRaises(DataUnavailableError):
            load_variable_timeseries("rainfall", path=path)

    def test_missing_values_raises(self):
        path = self.tmp_path / "gappy.csv"
        write_synthetic_csv(path, n_days=MIN_OBSERVATIONS + 10)
        df = pd.read_csv(path)
        df.loc[5, "value"] = None
        df.to_csv(path, index=False)
        with self.assertRaises(DataUnavailableError):
            load_variable_timeseries("rainfall", path=path)

    def test_too_short_series_raises(self):
        path = self.tmp_path / "short.csv"
        write_synthetic_csv(path, n_days=MIN_OBSERVATIONS - 1)
        with self.assertRaises(DataUnavailableError):
            load_variable_timeseries("rainfall", path=path)

    def test_valid_synthetic_csv_loads_sorted_and_indexed(self):
        path = self.tmp_path / "ok.csv"
        expected = write_synthetic_csv(path, n_days=MIN_OBSERVATIONS + 20)
        series = load_variable_timeseries("rainfall", path=path)
        self.assertEqual(len(series), len(expected))
        self.assertTrue(series.index.is_monotonic_increasing)
        self.assertAlmostEqual(series.iloc[0], expected.iloc[0], places=6)


class TestCovariateLoader(unittest.TestCase):
    """maximum_temperature is a valid PREDICTOR but not a forecasting
    target — the two accepted-variable sets must stay distinct.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_maximum_temperature_loads_as_covariate(self):
        path = timeseries_path("maximum_temperature", self.tmp_path)
        write_synthetic_csv(path, n_days=MIN_OBSERVATIONS + 10)
        series = load_covariate_timeseries("maximum_temperature", path=path)
        self.assertEqual(len(series), MIN_OBSERVATIONS + 10)

    def test_maximum_temperature_is_not_a_forecasting_target(self):
        with self.assertRaises(ValueError):
            load_variable_timeseries("maximum_temperature")

    def test_covariate_loader_applies_the_same_validation(self):
        path = self.tmp_path / "dupes.csv"
        pd.DataFrame({"date": ["2020-01-01", "2020-01-01"], "value": [1.0, 2.0]}).to_csv(path, index=False)
        with self.assertRaises(DataUnavailableError):
            load_covariate_timeseries("humidity", path=path)

    def test_unknown_covariate_rejected(self):
        with self.assertRaises(ValueError):
            load_covariate_timeseries("population")


class TestAlignDailySeries(unittest.TestCase):
    def make(self, n_days=120, start="2024-01-01", seed=1):
        return make_synthetic_daily_series(n_days=n_days, start=start, seed=seed)

    def test_identical_calendars_align_to_one_frame(self):
        series = {name: self.make(seed=seed)
                  for seed, name in ((1, "rainfall"), (2, "maximum_temperature"), (3, "humidity"))}
        frame = align_daily_series(series)
        self.assertEqual(list(frame.columns), ["rainfall", "maximum_temperature", "humidity"])
        self.assertEqual(len(frame), 120)
        self.assertTrue(frame.index.is_monotonic_increasing)
        for name, original in series.items():
            pd.testing.assert_series_equal(frame[name], original, check_names=False)

    def test_alignment_is_intersection_not_union(self):
        # Offsetting one variable's window must shrink the aligned frame
        # to the overlap — never pad the non-overlapping days.
        series = {
            "rainfall": self.make(n_days=120, start="2024-01-01", seed=1),
            "maximum_temperature": self.make(n_days=120, start="2024-01-11", seed=2),
            "humidity": self.make(n_days=120, start="2024-01-01", seed=3),
        }
        frame = align_daily_series(series)
        self.assertEqual(str(frame.index.min().date()), "2024-01-11")
        self.assertEqual(str(frame.index.max().date()), "2024-04-29")
        self.assertEqual(len(frame), 110)
        self.assertFalse(frame.isna().any().any())

    def test_disjoint_calendars_raise(self):
        series = {
            "rainfall": self.make(n_days=90, start="2024-01-01", seed=1),
            "humidity": self.make(n_days=90, start="2025-01-01", seed=2),
        }
        with self.assertRaises(DataUnavailableError):
            align_daily_series(series)

    def test_hole_in_the_common_calendar_raises_rather_than_mis_dating_lags(self):
        # A positional shift() across a hole would silently mis-date
        # every lag after it, so a non-gapless intersection is refused.
        rainfall = self.make(n_days=120, seed=1)
        humidity = self.make(n_days=120, seed=2).drop(index=pd.Timestamp("2024-02-15"))
        with self.assertRaises(DataUnavailableError) as ctx:
            align_daily_series({"rainfall": rainfall, "humidity": humidity})
        self.assertIn("2024-02-15", str(ctx.exception))

    def test_overlap_shorter_than_minimum_raises(self):
        series = {
            "rainfall": self.make(n_days=120, start="2024-01-01", seed=1),
            "humidity": self.make(n_days=120, start="2024-04-10", seed=2),
        }
        with self.assertRaises(DataUnavailableError):
            align_daily_series(series)

    def test_non_datetime_index_raises(self):
        with self.assertRaises(TypeError):
            align_daily_series({"rainfall": pd.Series([1.0, 2.0, 3.0])})

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            align_daily_series({})


if __name__ == "__main__":
    unittest.main()
