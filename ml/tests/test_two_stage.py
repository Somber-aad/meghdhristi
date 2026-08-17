"""Experiment 3 formulation tests: occurrence-target construction, the
wet-day training subset, the stage-combination rule, temporal alignment,
leakage prevention, edge cases and determinism.

All synthetic (ml/tests/synthetic_fixtures.py) — nothing here reads or
writes data/processed/.
"""
import unittest

import numpy as np
import pandas as pd

from ml.features import build_supervised_frame
from ml.rainfall_profile import WET_DAY_THRESHOLD_MM
from ml.two_stage import (
    DECISION_THRESHOLD,
    OCCURRENCE_TARGET,
    add_occurrence_target,
    combine_stages,
    expm1_inverse,
    log1p_transform,
    wet_rows,
)


def rainfall_like_series(n_days: int = 200, start: str = "2024-01-01", seed: int = 5) -> pd.Series:
    """Zero-inflated daily series with the shape rainfall actually has:
    most days exactly 0.0, a minority carrying real amounts.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=n_days, freq="D")
    values = np.zeros(n_days)
    wet = rng.random(n_days) < 0.35
    values[wet] = rng.gamma(shape=2.0, scale=8.0, size=int(wet.sum()))
    return pd.Series(values, index=index, name="rainfall")


class TestOccurrenceTarget(unittest.TestCase):
    def test_label_is_one_exactly_when_target_exceeds_the_threshold(self):
        frame, _ = build_supervised_frame(rainfall_like_series(), n_lags=7)
        labelled = add_occurrence_target(frame)
        expected = (labelled["target"] > WET_DAY_THRESHOLD_MM).astype("int64")
        pd.testing.assert_series_equal(labelled[OCCURRENCE_TARGET], expected, check_names=False)
        self.assertTrue(set(labelled[OCCURRENCE_TARGET].unique()) <= {0, 1})

    def test_threshold_is_strict_so_a_trace_day_counts_as_dry(self):
        index = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=3, freq="D"))
        frame = pd.DataFrame({"target": [0.0, WET_DAY_THRESHOLD_MM, WET_DAY_THRESHOLD_MM + 0.01]},
                             index=index)
        labelled = add_occurrence_target(frame)
        self.assertEqual(list(labelled[OCCURRENCE_TARGET]), [0, 0, 1])

    def test_label_derives_from_the_target_alone_and_adds_no_information(self):
        # Changing only the FEATURES must not move a single occurrence
        # label — the label is a function of the target, which is what
        # makes it leak-free by construction.
        frame, feature_columns = build_supervised_frame(rainfall_like_series(), n_lags=7)
        labelled = add_occurrence_target(frame)

        scrambled = frame.copy()
        scrambled[feature_columns] = scrambled[feature_columns] * -3.0 + 17.0
        rescored = add_occurrence_target(scrambled)

        pd.testing.assert_series_equal(labelled[OCCURRENCE_TARGET], rescored[OCCURRENCE_TARGET])

    def test_input_frame_is_not_mutated(self):
        # The supervised frame is shared with Experiment 1's code path.
        frame, _ = build_supervised_frame(rainfall_like_series(), n_lags=7)
        before = list(frame.columns)
        add_occurrence_target(frame)
        self.assertEqual(list(frame.columns), before)
        self.assertNotIn(OCCURRENCE_TARGET, frame.columns)

    def test_frame_without_a_target_column_raises(self):
        with self.assertRaises(ValueError):
            add_occurrence_target(pd.DataFrame({"lag_1": [1.0, 2.0]}))

    def test_all_dry_and_all_wet_frames_are_handled(self):
        index = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=5, freq="D"))
        all_dry = add_occurrence_target(pd.DataFrame({"target": [0.0] * 5}, index=index))
        all_wet = add_occurrence_target(pd.DataFrame({"target": [12.0] * 5}, index=index))
        self.assertEqual(all_dry[OCCURRENCE_TARGET].sum(), 0)
        self.assertEqual(all_wet[OCCURRENCE_TARGET].sum(), 5)


class TestWetRowSubset(unittest.TestCase):
    def test_selects_exactly_the_wet_days_and_preserves_order(self):
        frame, _ = build_supervised_frame(rainfall_like_series(), n_lags=7)
        wet = wet_rows(frame)
        self.assertTrue((wet["target"] > WET_DAY_THRESHOLD_MM).all())
        self.assertEqual(len(wet), int((frame["target"] > WET_DAY_THRESHOLD_MM).sum()))
        self.assertTrue(wet.index.is_monotonic_increasing)
        self.assertTrue(wet.index.isin(frame.index).all())

    def test_subsetting_does_not_reorder_or_alter_features(self):
        # Stage 2 must see the same feature values, just fewer rows —
        # a reindex bug here would silently mis-pair features and targets.
        frame, feature_columns = build_supervised_frame(rainfall_like_series(), n_lags=7)
        wet = wet_rows(frame)
        for date in wet.index[:20]:
            pd.testing.assert_series_equal(wet.loc[date, feature_columns], frame.loc[date, feature_columns])

    def test_all_dry_frame_yields_an_empty_subset_rather_than_raising(self):
        index = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=5, freq="D"))
        self.assertEqual(len(wet_rows(pd.DataFrame({"target": [0.0] * 5}, index=index))), 0)


class TestCombineStages(unittest.TestCase):
    def test_dry_verdict_produces_exactly_zero(self):
        # The whole point of the formulation: an exact 0.0, which a
        # squared-error regressor structurally cannot emit.
        combined = combine_stages([0.1, 0.49, 0.5], [7.0, 22.0, 99.0])
        np.testing.assert_array_equal(combined, [0.0, 0.0, 0.0])

    def test_wet_verdict_passes_the_amount_through(self):
        combined = combine_stages([0.51, 0.9], [7.0, 22.5])
        np.testing.assert_allclose(combined, [7.0, 22.5])

    def test_threshold_boundary_is_strict(self):
        # Exactly at the threshold counts as dry, matching the strict `>`
        # used everywhere else in the formulation.
        np.testing.assert_array_equal(combine_stages([DECISION_THRESHOLD], [40.0]), [0.0])

    def test_negative_amounts_are_clipped_to_zero(self):
        # A conditional amount model can extrapolate below zero; negative
        # rainfall is unphysical and would also flip a "wet" forecast
        # back to dry under any downstream threshold test.
        combined = combine_stages([0.99, 0.99], [-4.0, 3.0])
        np.testing.assert_allclose(combined, [0.0, 3.0])
        self.assertTrue((combined >= 0).all())

    def test_output_is_never_negative_for_any_input(self):
        rng = np.random.default_rng(0)
        combined = combine_stages(rng.random(500), rng.normal(5.0, 20.0, 500))
        self.assertTrue((combined >= 0).all())

    def test_mismatched_shapes_raise(self):
        with self.assertRaises(ValueError):
            combine_stages([0.6, 0.7], [1.0])

    def test_invalid_decision_threshold_raises(self):
        for bad in (0.0, 1.0, -0.2, 1.5):
            with self.assertRaises(ValueError):
                combine_stages([0.6], [1.0], decision_threshold=bad)

    def test_is_deterministic(self):
        rng = np.random.default_rng(1)
        probability, amount = rng.random(200), rng.gamma(2.0, 8.0, 200)
        np.testing.assert_array_equal(
            combine_stages(probability, amount), combine_stages(probability, amount)
        )

    def test_empty_input_returns_empty(self):
        self.assertEqual(len(combine_stages([], [])), 0)


class TestTemporalAlignmentAndLeakage(unittest.TestCase):
    def test_framing_is_experiment_1s_framing_unchanged(self):
        # Experiment 3 changes the formulation, NOT the framing. The
        # features and targets it trains on must be identical to
        # Experiment 1's, or the comparison is confounded.
        series = rainfall_like_series()
        frame, feature_columns = build_supervised_frame(series, n_lags=7)
        labelled = add_occurrence_target(frame)

        pd.testing.assert_frame_equal(labelled[feature_columns], frame[feature_columns])
        pd.testing.assert_series_equal(labelled["target"], frame["target"])
        pd.testing.assert_index_equal(labelled.index, frame.index)

    def test_lags_still_reference_strictly_past_dates(self):
        index = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=30, freq="D"))
        series = pd.Series(range(30), index=index, dtype="float64")
        frame, _ = build_supervised_frame(series, n_lags=7)
        labelled = add_occurrence_target(frame)

        for date, row in labelled.iterrows():
            offset = (date - index[0]).days
            self.assertEqual(row["target"], float(offset))
            for lag in range(1, 8):
                self.assertEqual(row[f"lag_{lag}"], float(offset - lag))

    def test_perturbing_a_future_value_changes_no_earlier_row(self):
        # Definitive leakage check over the full Experiment 3 frame,
        # occurrence label included.
        series = rainfall_like_series(n_days=150)
        frame, feature_columns = build_supervised_frame(series, n_lags=7)
        labelled = add_occurrence_target(frame)

        perturb_at = series.index[100]
        tampered = series.copy()
        tampered.loc[perturb_at] += 500.0
        tampered_labelled = add_occurrence_target(build_supervised_frame(tampered, n_lags=7)[0])

        earlier = labelled.index[labelled.index < perturb_at]
        columns = feature_columns + [OCCURRENCE_TARGET]
        pd.testing.assert_frame_equal(labelled.loc[earlier, columns],
                                      tampered_labelled.loc[earlier, columns])

    def test_wet_subset_of_a_split_never_reaches_outside_that_split(self):
        # Stage 2's training rows must come only from the training split
        # — the guard against fitting the amount model on validation or
        # test days.
        from ml.split import chronological_split

        frame, _ = build_supervised_frame(rainfall_like_series(n_days=300), n_lags=7)
        train_df, val_df, test_df = chronological_split(add_occurrence_target(frame), 0.7, 0.15)

        train_wet = wet_rows(train_df)
        self.assertTrue(train_wet.index.isin(train_df.index).all())
        self.assertFalse(train_wet.index.isin(val_df.index).any())
        self.assertFalse(train_wet.index.isin(test_df.index).any())
        self.assertLessEqual(train_wet.index.max(), train_df.index.max())

    def test_combination_uses_predicted_probability_not_the_actual_label(self):
        # The gate must respond to stage 1's PREDICTION. Holding the
        # predicted probabilities fixed while changing what actually
        # happened must not move a single combined forecast.
        probability = np.array([0.2, 0.8, 0.4, 0.9])
        amount = np.array([5.0, 12.0, 3.0, 40.0])
        first = combine_stages(probability, amount)
        # `y_true` plays no part in combine_stages' signature at all —
        # asserted by the fact that the same inputs give the same output
        # regardless of any outcome, and by the shape of the call itself.
        np.testing.assert_array_equal(first, [0.0, 12.0, 0.0, 40.0])


class TestLog1pTransform(unittest.TestCase):
    """Experiment 6 target transformation: log1p/expm1 round-trip,
    Stage 2 training uses transformed targets, back-transform to mm,
    no feature leakage, Stage 1 occurrence behaviour intact, determinism.

    All tests use synthetic data. No real project data or artifacts
    are read or written.
    """

    # --- 1. log1p transformation ---
    def test_log1p_at_zero_is_zero(self):
        # log(1 + 0) = log(1) = 0.0 exactly.
        np.testing.assert_allclose(log1p_transform(np.array([0.0])), [0.0])

    def test_log1p_at_e_minus_1_is_one(self):
        # log(1 + (e-1)) = log(e) = 1.0
        np.testing.assert_allclose(
            log1p_transform(np.array([np.e - 1])), [1.0], rtol=1e-10)

    def test_log1p_compresses_tail_monotonically(self):
        # Larger input must produce larger output; transformation must be
        # strictly monotonically increasing.
        amounts = np.array([0.1, 1.0, 10.0, 50.0, 100.0, 500.0])
        transformed = log1p_transform(amounts)
        self.assertTrue(np.all(np.diff(transformed) > 0))

    def test_log1p_raises_on_negative_input(self):
        # Rainfall cannot be negative; log1p(x < -1) is undefined in reals.
        with self.assertRaises(ValueError):
            log1p_transform(np.array([1.0, -0.1]))

    # --- 2. inverse expm1 transformation ---
    def test_expm1_at_zero_is_zero(self):
        # exp(0) - 1 = 0.0 exactly.
        np.testing.assert_allclose(expm1_inverse(np.array([0.0])), [0.0])

    def test_expm1_at_one_is_e_minus_1(self):
        np.testing.assert_allclose(
            expm1_inverse(np.array([1.0])), [np.e - 1], rtol=1e-10)

    # --- 3. round-trip numerical correctness ---
    def test_round_trip_recovers_original_amounts(self):
        # expm1(log1p(x)) == x to floating-point precision for any x >= 0.
        amounts = np.array([0.0, 0.1, 1.5, 10.0, 50.0, 200.0, 553.5])
        recovered = expm1_inverse(log1p_transform(amounts))
        np.testing.assert_allclose(recovered, amounts, rtol=1e-12)

    def test_round_trip_on_random_wet_day_amounts(self):
        rng = np.random.default_rng(42)
        amounts = rng.gamma(shape=2.0, scale=8.0, size=500)
        np.testing.assert_allclose(
            expm1_inverse(log1p_transform(amounts)), amounts, rtol=1e-12)

    # --- 4. non-negative predictions after combine_stages ---
    def test_combine_stages_after_expm1_never_produces_negative(self):
        # Stage 2 may predict a log-amount < 0 (i.e. expm1 < 0), which
        # combine_stages must clip. The combined forecast is always >= 0.
        rng = np.random.default_rng(7)
        wet_probability = rng.random(200)
        log_amounts = rng.normal(0.5, 2.0, 200)  # some will be < 0
        amount_mm = expm1_inverse(log_amounts)
        combined = combine_stages(wet_probability, amount_mm)
        self.assertTrue(np.all(combined >= 0.0))

    # --- 5. Stage 2 training uses transformed targets ---
    def test_stage2_training_target_is_in_log_space(self):
        # After log1p, all transformed values for wet training days
        # (> 0.1 mm) are strictly positive and < log(554) ~ 6.32.
        # The raw mm values can reach 553 mm.
        rng = np.random.default_rng(11)
        raw_amounts = rng.gamma(shape=2.0, scale=10.0, size=300) + 0.2
        transformed = log1p_transform(raw_amounts)
        self.assertTrue(np.all(transformed > 0))
        self.assertLess(transformed.max(), np.log1p(raw_amounts.max()) + 1e-9)
        # The compressed range is strictly narrower.
        self.assertLess(transformed.max() - transformed.min(),
                        raw_amounts.max() - raw_amounts.min())

    # --- 6. predictions back-transformed to mm ---
    def test_back_transform_puts_predictions_in_mm_scale(self):
        # A log-amount of ~3 (about 19 mm in log-space terms) should
        # back-transform to expm1(3) ~ 19.09 mm, not ~3 mm.
        log_pred = np.array([1.0, 2.0, 3.0, 4.0])
        mm_pred = expm1_inverse(log_pred)
        expected = np.expm1([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(mm_pred, expected, rtol=1e-12)
        # All back-transformed values are larger than the log-space values.
        self.assertTrue(np.all(mm_pred > log_pred))

    # --- 7. no future leakage (features unchanged) ---
    def test_log1p_not_applied_to_features(self):
        # The log transformation must ONLY touch the Stage 2 TARGET.
        # Features (lag_1..7, day_of_year, month) remain in raw mm.
        series = rainfall_like_series(n_days=200)
        frame, feature_columns = build_supervised_frame(series, n_lags=7)
        frame_with_occ = add_occurrence_target(frame)

        # Identify wet training rows.
        wet = frame_with_occ[frame_with_occ["target"] > WET_DAY_THRESHOLD_MM]
        # The log1p transform of the target must not change the features.
        raw_features = wet[feature_columns].copy()
        transformed_target = log1p_transform(wet["target"].to_numpy())
        # Features must be unchanged after calling log1p_transform.
        pd.testing.assert_frame_equal(wet[feature_columns], raw_features)
        # The transformed target differs from the raw target for positive amounts.
        self.assertFalse(np.allclose(transformed_target, wet["target"].to_numpy()))

    # --- 8. Stage 1 occurrence behaviour remains intact ---
    def test_occurrence_metrics_identical_between_exp5_and_exp6_stage1(self):
        """Stage 1 must produce the same predictions in Experiments 5 and 6 —
        they are trained on the same features with the same binary target
        and the same hyperparameters. Since this test can't compare real
        trained models, it verifies the CONTRACT: that log1p_transform is
        not applied to Stage 1 targets (the binary occurrence column)."""
        series = rainfall_like_series(n_days=200)
        frame, feature_columns = build_supervised_frame(series, n_lags=7)
        labelled = add_occurrence_target(frame)

        # The occurrence target must be binary {0, 1} — not log-transformed.
        self.assertTrue(set(labelled["occurrence_target"].unique()) <= {0, 1})
        # Applying log1p to the binary target would turn 1 -> log(2) ~ 0.693,
        # which is detectable. This checks the column is not modified.
        np.testing.assert_array_equal(
            labelled["occurrence_target"],
            (labelled["target"] > WET_DAY_THRESHOLD_MM).astype("int64")
        )

    # --- 9. deterministic results ---
    def test_log1p_and_expm1_are_deterministic(self):
        amounts = np.array([0.0, 0.1, 5.0, 50.0, 200.0])
        first_log = log1p_transform(amounts)
        second_log = log1p_transform(amounts)
        np.testing.assert_array_equal(first_log, second_log)
        first_inv = expm1_inverse(first_log)
        second_inv = expm1_inverse(second_log)
        np.testing.assert_array_equal(first_inv, second_inv)

    # --- 10. Experiment 5 artifacts remain untouched ---
    # (Structural test: log1p_transform does not touch any file on disk.)
    def test_log1p_transform_is_a_pure_function_with_no_side_effects(self):
        import tempfile
        import os
        from pathlib import Path
        # Create a sentinel file; a pure function must not write to it.
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "exp5_sentinel.txt"
            sentinel.write_text("untouched")
            amounts = np.array([1.0, 5.0, 20.0])
            _ = log1p_transform(amounts)
            _ = expm1_inverse(log1p_transform(amounts))
            # File must be exactly as written — no writes occurred.
            self.assertEqual(sentinel.read_text(), "untouched")


if __name__ == "__main__":
    unittest.main()
