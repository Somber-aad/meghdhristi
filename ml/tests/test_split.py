import unittest

import pandas as pd

from ml.exceptions import DataUnavailableError
from ml.split import chronological_split


def _make_frame(n=100):
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"value": range(n)}, index=idx)


class TestSplit(unittest.TestCase):
    def test_split_sizes_approximate_fractions(self):
        frame = _make_frame(100)
        train, val, test = chronological_split(frame, train_frac=0.7, val_frac=0.15)
        self.assertEqual(len(train), 70)
        self.assertEqual(len(val), 15)
        self.assertEqual(len(test), 15)

    def test_split_is_strictly_time_ordered(self):
        frame = _make_frame(50)
        train, val, test = chronological_split(frame, train_frac=0.6, val_frac=0.2)
        self.assertLess(train.index.max(), val.index.min())
        self.assertLess(val.index.max(), test.index.min())

    def test_no_row_overlap_and_full_coverage(self):
        frame = _make_frame(50)
        train, val, test = chronological_split(frame, train_frac=0.6, val_frac=0.2)
        self.assertEqual(len(train) + len(val) + len(test), len(frame))

    def test_invalid_fractions_raise(self):
        frame = _make_frame(50)
        with self.assertRaises(ValueError):
            chronological_split(frame, train_frac=0.8, val_frac=0.3)  # sums >= 1
        with self.assertRaises(ValueError):
            chronological_split(frame, train_frac=0, val_frac=0.2)

    def test_unsorted_index_raises(self):
        frame = _make_frame(50).iloc[::-1]
        with self.assertRaises(ValueError):
            chronological_split(frame)

    def test_too_few_observations_raises(self):
        frame = _make_frame(3)
        with self.assertRaises(DataUnavailableError):
            chronological_split(frame, train_frac=0.7, val_frac=0.15)


if __name__ == "__main__":
    unittest.main()
