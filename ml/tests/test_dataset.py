import tempfile
import unittest
from pathlib import Path

import pandas as pd

from ml.dataset import MIN_OBSERVATIONS, load_variable_timeseries, timeseries_path
from ml.exceptions import DataUnavailableError
from ml.tests.synthetic_fixtures import write_synthetic_csv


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


if __name__ == "__main__":
    unittest.main()
