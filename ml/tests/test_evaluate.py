import unittest

from ml.evaluate import (
    naive_persistence_metrics,
    occurrence_metrics,
    regression_metrics,
    segmented_regression_metrics,
)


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


class TestSegmentedMetrics(unittest.TestCase):
    # 4 dry days, 2 wet-moderate, 2 heavy (>=10mm).
    Y_TRUE = [0.0, 0.0, 0.05, 0.1, 2.0, 5.0, 20.0, 40.0]

    def test_segments_are_defined_by_the_actual_value_not_the_prediction(self):
        # A model predicting 100mm everywhere must not thereby move
        # observations into the "heavy" segment.
        report = segmented_regression_metrics(self.Y_TRUE, [100.0] * 8)
        self.assertEqual(report["dry"]["n"], 4)
        self.assertEqual(report["wet"]["n"], 4)
        self.assertEqual(report["wet_moderate"]["n"], 2)
        self.assertEqual(report["heavy"]["n"], 2)

    def test_dry_wet_moderate_and_heavy_partition_the_observations(self):
        report = segmented_regression_metrics(self.Y_TRUE, [0.0] * 8)
        self.assertEqual(
            report["dry"]["n"] + report["wet_moderate"]["n"] + report["heavy"]["n"],
            report["all"]["n"],
        )

    def test_trace_day_at_the_threshold_counts_as_dry(self):
        report = segmented_regression_metrics([0.1, 0.11], [0.0, 0.0])
        self.assertEqual(report["dry"]["n"], 1)
        self.assertEqual(report["wet"]["n"], 1)

    def test_bias_sign_distinguishes_over_from_under_prediction(self):
        over = segmented_regression_metrics([0.0, 0.0], [3.0, 3.0])
        under = segmented_regression_metrics([20.0, 20.0], [5.0, 5.0])
        self.assertEqual(over["dry"]["bias"], 3.0)
        self.assertEqual(under["heavy"]["bias"], -15.0)

    def test_segment_metrics_match_a_hand_computed_case(self):
        report = segmented_regression_metrics([0.0, 0.0, 20.0], [1.0, 3.0, 12.0])
        # dry: errors +1 and +3 -> MAE 2, RMSE sqrt((1+9)/2) = 2.2361, bias +2
        self.assertEqual(report["dry"], {
            "n": 2, "mae": 2.0, "rmse": 2.2361, "bias": 2.0,
            "mean_actual_mm": 0.0, "mean_predicted_mm": 2.0,
        })
        self.assertEqual(report["heavy"]["mae"], 8.0)
        self.assertEqual(report["heavy"]["bias"], -8.0)

    def test_mae_contribution_shares_sum_to_one(self):
        report = segmented_regression_metrics(self.Y_TRUE, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        shares = report["mae_contribution_share"]
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=3)

    def test_empty_segment_is_reported_as_empty_not_as_zero_error(self):
        # An all-dry window has no heavy segment; reporting mae 0.0 there
        # would read as a perfect score on heavy rain.
        report = segmented_regression_metrics([0.0, 0.0], [1.0, 1.0])
        self.assertEqual(report["heavy"]["n"], 0)
        self.assertNotIn("mae", report["heavy"])

    def test_mismatched_shapes_raise(self):
        with self.assertRaises(ValueError):
            segmented_regression_metrics([1.0, 2.0], [1.0])


class TestOccurrenceMetrics(unittest.TestCase):
    def test_counts_match_a_hand_worked_confusion_matrix(self):
        y_true = [0.0, 0.0, 5.0, 5.0]
        y_pred = [1.0, 0.0, 5.0, 0.0]  # FP, TN, TP, FN
        metrics = occurrence_metrics(y_true, y_pred)
        self.assertEqual((metrics["true_positives"], metrics["false_positives"],
                          metrics["false_negatives"], metrics["true_negatives"]), (1, 1, 1, 1))
        self.assertEqual(metrics["pod"], 0.5)
        self.assertEqual(metrics["far"], 0.5)
        self.assertEqual(metrics["csi"], round(1 / 3, 4))
        self.assertEqual(metrics["accuracy"], 0.5)

    def test_always_wet_forecast_scores_perfect_pod_but_is_exposed_by_far_and_csi(self):
        # Exactly the Experiment 1/2 failure this metric exists to catch.
        y_true = [0.0] * 7 + [5.0] * 3
        metrics = occurrence_metrics(y_true, [2.0] * 10)
        self.assertEqual(metrics["pod"], 1.0)
        self.assertEqual(metrics["true_negatives"], 0)
        self.assertEqual(metrics["far"], 0.7)
        self.assertEqual(metrics["csi"], 0.3)

    def test_perfect_forecast_scores_perfectly(self):
        y_true = [0.0, 12.0, 0.0, 3.0]
        metrics = occurrence_metrics(y_true, y_true)
        self.assertEqual(metrics["pod"], 1.0)
        self.assertEqual(metrics["far"], 0.0)
        self.assertEqual(metrics["csi"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_undefined_ratios_are_none_rather_than_zero(self):
        # An all-dry window with an all-dry forecast has no wet events;
        # POD/FAR/CSI are undefined and must not be reported as 0.0,
        # which would read as a real (bad, or perfect) score.
        metrics = occurrence_metrics([0.0, 0.0], [0.0, 0.0])
        self.assertIsNone(metrics["pod"])
        self.assertIsNone(metrics["far"])
        self.assertIsNone(metrics["csi"])
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_frequency_bias_reports_over_and_under_forecasting(self):
        y_true = [0.0, 0.0, 5.0, 5.0]
        self.assertEqual(occurrence_metrics(y_true, [1.0] * 4)["frequency_bias"], 2.0)
        self.assertEqual(occurrence_metrics(y_true, [0.0] * 4)["frequency_bias"], 0.0)

    def test_threshold_is_strict_on_both_sides(self):
        metrics = occurrence_metrics([0.1], [0.1])
        self.assertEqual(metrics["true_negatives"], 1)
        self.assertEqual(metrics["n_actual_wet"], 0)

    def test_mismatched_shapes_raise(self):
        with self.assertRaises(ValueError):
            occurrence_metrics([1.0, 2.0], [1.0])


if __name__ == "__main__":
    unittest.main()
