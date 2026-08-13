import unittest

from ml.evaluate import naive_persistence_metrics, regression_metrics


class TestEvaluate(unittest.TestCase):
    def test_perfect_prediction_has_zero_error(self):
        y = [1.0, 2.0, 3.0]
        metrics = regression_metrics(y, y)
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(metrics["rmse"], 0.0)
        self.assertEqual(metrics["n"], 3)

    def test_known_constant_offset(self):
        y_true = [0.0, 0.0, 0.0, 0.0]
        y_pred = [1.0, -1.0, 1.0, -1.0]
        metrics = regression_metrics(y_true, y_pred)
        self.assertEqual(metrics["mae"], 1.0)
        self.assertEqual(metrics["rmse"], 1.0)

    def test_mismatched_shapes_raise(self):
        with self.assertRaises(ValueError):
            regression_metrics([1.0, 2.0], [1.0])

    def test_naive_persistence_metrics_matches_regression_metrics(self):
        lag_1 = [5.0, 6.0, 7.0]
        y_true = [5.0, 6.0, 9.0]
        naive = naive_persistence_metrics(lag_1, y_true)
        direct = regression_metrics(y_true, lag_1)
        self.assertEqual(naive, direct)


if __name__ == "__main__":
    unittest.main()
