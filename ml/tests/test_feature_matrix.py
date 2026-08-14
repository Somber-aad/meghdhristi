import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.exceptions import DataUnavailableError
from ml.feature_matrix import (
    HUMIDITY_COL,
    LAGS,
    MAX_LOOKBACK,
    RAINFALL_COL,
    TARGET_COL,
    TEMPERATURE_COL,
    all_columns,
    build_feature_matrix,
    classify_rows,
    days_in_year,
    feature_columns,
    run,
    supervised_matrix,
)

FEATURE_COLUMNS = feature_columns()


def differing_positions(left: pd.Series, right: pd.Series) -> list:
    """Positions where two series genuinely differ, treating NaN == NaN.

    A plain `left != right` reports every NaN pair as differing (NaN never
    equals itself), which would make a leakage assertion falsely fail on
    warm-up rows that are NaN in both frames.
    """
    both_nan = left.isna().to_numpy() & right.isna().to_numpy()
    unequal = ~left.eq(right).to_numpy()
    return np.flatnonzero(unequal & ~both_nan).tolist()


def make_synthetic_daily(n_days: int = 40, start: str = "2023-01-01",
                         rainfall=None, temperature=None, humidity=None) -> pd.DataFrame:
    """TEST FIXTURE ONLY — never real project data. Values are distinct
    per day so every lag/rolling assertion can be checked by value rather
    than merely by shape.
    """
    dates = pd.date_range(start, periods=n_days, freq="D")
    if rainfall is None:
        rainfall = [float(i) for i in range(n_days)]
    if temperature is None:
        temperature = [100.0 + i for i in range(n_days)]
    if humidity is None:
        humidity = [50.0 + i * 0.1 for i in range(n_days)]
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        RAINFALL_COL: rainfall,
        TEMPERATURE_COL: temperature,
        HUMIDITY_COL: humidity,
    })


class TestLagCorrectness(unittest.TestCase):
    """Part 11.1-11.4 — each lag_k must read exactly k days back."""

    def setUp(self):
        self.df = make_synthetic_daily(n_days=40)
        self.matrix = build_feature_matrix(self.df)

    def _assert_lag(self, prefix, source_col, lag):
        source = self.df.set_index(pd.to_datetime(self.df["date"]))[source_col]
        for position in range(lag, len(self.matrix)):
            date = self.matrix["date"].iloc[position]
            expected = source.loc[date - pd.Timedelta(days=lag)]
            actual = self.matrix[f"{prefix}_lag_{lag}"].iloc[position]
            self.assertAlmostEqual(actual, expected, places=9,
                                   msg=f"{prefix}_lag_{lag} wrong at {date.date()}")

    def test_lag_1_correctness(self):
        for prefix, col in (("rainfall", RAINFALL_COL), ("temperature", TEMPERATURE_COL), ("humidity", HUMIDITY_COL)):
            self._assert_lag(prefix, col, 1)

    def test_lag_2_correctness(self):
        for prefix, col in (("rainfall", RAINFALL_COL), ("temperature", TEMPERATURE_COL), ("humidity", HUMIDITY_COL)):
            self._assert_lag(prefix, col, 2)

    def test_lag_3_correctness(self):
        for prefix, col in (("rainfall", RAINFALL_COL), ("temperature", TEMPERATURE_COL), ("humidity", HUMIDITY_COL)):
            self._assert_lag(prefix, col, 3)

    def test_lag_7_correctness(self):
        for prefix, col in (("rainfall", RAINFALL_COL), ("temperature", TEMPERATURE_COL), ("humidity", HUMIDITY_COL)):
            self._assert_lag(prefix, col, 7)

    def test_lags_are_nan_before_enough_history(self):
        for lag in LAGS:
            head = self.matrix[f"rainfall_lag_{lag}"].iloc[:lag]
            self.assertTrue(head.isna().all(), f"rainfall_lag_{lag} should be NaN for the first {lag} rows")
            self.assertFalse(pd.isna(self.matrix[f"rainfall_lag_{lag}"].iloc[lag]))


class TestRollingFeatures(unittest.TestCase):
    """Part 11.5-11.8 — trailing windows ending at and including T."""

    def setUp(self):
        self.df = make_synthetic_daily(n_days=30)
        self.matrix = build_feature_matrix(self.df)
        self.rain = self.df[RAINFALL_COL].to_numpy()

    def test_rolling_sum_3_is_trailing_and_inclusive_of_T(self):
        for position in range(2, len(self.matrix)):
            expected = self.rain[position - 2] + self.rain[position - 1] + self.rain[position]
            self.assertAlmostEqual(self.matrix["rainfall_rolling_sum_3"].iloc[position], expected, places=9)

    def test_rolling_sum_7_is_trailing_and_inclusive_of_T(self):
        for position in range(6, len(self.matrix)):
            expected = self.rain[position - 6:position + 1].sum()
            self.assertAlmostEqual(self.matrix["rainfall_rolling_sum_7"].iloc[position], expected, places=9)

    def test_rolling_mean_3_is_trailing_and_inclusive_of_T(self):
        for position in range(2, len(self.matrix)):
            expected = self.rain[position - 2:position + 1].mean()
            self.assertAlmostEqual(self.matrix["rainfall_rolling_mean_3"].iloc[position], expected, places=9)

    def test_rolling_mean_7_is_trailing_and_inclusive_of_T(self):
        for position in range(6, len(self.matrix)):
            expected = self.rain[position - 6:position + 1].mean()
            self.assertAlmostEqual(self.matrix["rainfall_rolling_mean_7"].iloc[position], expected, places=9)

    def test_rolling_windows_are_not_centered(self):
        # A centered 3-day window at T would include T+1. Values increase
        # by exactly 1/day, so a centered mean at T equals rain[T] while a
        # trailing mean equals rain[T] - 1. Distinguishes the two directly.
        position = 10
        trailing_mean = self.matrix["rainfall_rolling_mean_3"].iloc[position]
        self.assertAlmostEqual(trailing_mean, self.rain[position] - 1.0, places=9)
        self.assertNotAlmostEqual(trailing_mean, self.rain[position], places=9)

    def test_partial_warmup_window_is_nan_not_short(self):
        # min_periods == window: a 3-day sum must not be computed from 2 days.
        self.assertTrue(self.matrix["rainfall_rolling_sum_3"].iloc[:2].isna().all())
        self.assertFalse(pd.isna(self.matrix["rainfall_rolling_sum_3"].iloc[2]))
        self.assertTrue(self.matrix["rainfall_rolling_sum_7"].iloc[:6].isna().all())
        self.assertFalse(pd.isna(self.matrix["rainfall_rolling_sum_7"].iloc[6]))


class TestCalendarFeatures(unittest.TestCase):
    """Part 11.9-11.11 — verified against the actual mathematics."""

    def test_day_of_year_and_month(self):
        df = make_synthetic_daily(n_days=40, start="2023-01-01")
        matrix = build_feature_matrix(df)
        self.assertEqual(matrix["day_of_year"].iloc[0], 1)
        self.assertEqual(matrix["month"].iloc[0], 1)
        self.assertEqual(matrix["day_of_year"].iloc[31], 32)   # 2023-02-01
        self.assertEqual(matrix["month"].iloc[31], 2)

    def test_sin_day_of_year_matches_formula_non_leap(self):
        df = make_synthetic_daily(n_days=10, start="2023-01-01")
        matrix = build_feature_matrix(df)
        for position in range(len(matrix)):
            doy = position + 1
            expected = math.sin(2 * math.pi * doy / 365)
            self.assertAlmostEqual(matrix["sin_day_of_year"].iloc[position], expected, places=12)

    def test_cos_day_of_year_matches_formula_non_leap(self):
        df = make_synthetic_daily(n_days=10, start="2023-01-01")
        matrix = build_feature_matrix(df)
        for position in range(len(matrix)):
            doy = position + 1
            expected = math.cos(2 * math.pi * doy / 365)
            self.assertAlmostEqual(matrix["cos_day_of_year"].iloc[position], expected, places=12)

    def test_leap_year_uses_366_day_period(self):
        df = make_synthetic_daily(n_days=10, start="2024-01-01")
        matrix = build_feature_matrix(df)
        expected = math.sin(2 * math.pi * 1 / 366)
        self.assertAlmostEqual(matrix["sin_day_of_year"].iloc[0], expected, places=12)
        # And is genuinely different from the 365-day encoding.
        self.assertNotAlmostEqual(matrix["sin_day_of_year"].iloc[0], math.sin(2 * math.pi * 1 / 365), places=12)

    def test_leap_day_366_does_not_collide_with_day_1(self):
        # The reason the period is the row's own year length: with a fixed
        # 365 period, 2024-12-31 (day 366) would land on exactly day 1's
        # phase. With 366 it lands on the cycle's end instead.
        df = make_synthetic_daily(n_days=3, start="2024-12-30")
        matrix = build_feature_matrix(df)
        dec31 = matrix.loc[matrix["date"] == pd.Timestamp("2024-12-31")].iloc[0]
        self.assertEqual(dec31["day_of_year"], 366)
        self.assertAlmostEqual(dec31["sin_day_of_year"], math.sin(2 * math.pi * 366 / 366), places=12)
        self.assertAlmostEqual(dec31["cos_day_of_year"], math.cos(2 * math.pi * 366 / 366), places=12)

    def test_cyclical_features_lie_on_the_unit_circle(self):
        df = make_synthetic_daily(n_days=40, start="2023-06-01")
        matrix = build_feature_matrix(df)
        radius = matrix["sin_day_of_year"] ** 2 + matrix["cos_day_of_year"] ** 2
        np.testing.assert_allclose(radius.to_numpy(), np.ones(len(matrix)), rtol=1e-12)

    def test_days_in_year_helper(self):
        self.assertEqual(days_in_year(2023), 365)
        self.assertEqual(days_in_year(2024), 366)
        self.assertEqual(days_in_year(1900), 365)  # century non-leap
        self.assertEqual(days_in_year(2000), 366)  # divisible by 400

    def test_calendar_features_come_from_T_not_T_plus_1(self):
        # Row dated T must carry T's calendar position. If it carried
        # T+1's, day_of_year on the first row would be 2, not 1.
        df = make_synthetic_daily(n_days=10, start="2023-01-01")
        matrix = build_feature_matrix(df)
        self.assertEqual(matrix["date"].iloc[0], pd.Timestamp("2023-01-01"))
        self.assertEqual(matrix["day_of_year"].iloc[0], 1)


class TestTarget(unittest.TestCase):
    """Part 11.12 — target_rainfall_t1(T) == rainfall(T+1)."""

    def test_target_is_next_day_rainfall(self):
        df = make_synthetic_daily(n_days=30)
        matrix = build_feature_matrix(df)
        rain = df[RAINFALL_COL].to_numpy()
        for position in range(len(matrix) - 1):
            self.assertAlmostEqual(matrix[TARGET_COL].iloc[position], rain[position + 1], places=9)

    def test_final_row_has_no_target(self):
        df = make_synthetic_daily(n_days=30)
        matrix = build_feature_matrix(df)
        self.assertTrue(pd.isna(matrix[TARGET_COL].iloc[-1]))

    def test_target_matches_a_hand_checked_date(self):
        rainfall = [0.0] * 20
        rainfall[15] = 42.5
        df = make_synthetic_daily(n_days=20, start="2024-06-01", rainfall=rainfall)
        matrix = build_feature_matrix(df)
        # 2024-06-16 is index 15, so the row for 2024-06-15 must target 42.5.
        row = matrix.loc[matrix["date"] == pd.Timestamp("2024-06-15")].iloc[0]
        self.assertAlmostEqual(row[TARGET_COL], 42.5, places=9)

    def test_target_is_not_a_feature(self):
        self.assertNotIn(TARGET_COL, FEATURE_COLUMNS)


class TestChronologicalOrdering(unittest.TestCase):
    """Part 11.13 — shuffled input must not produce forward-reaching lags."""

    def test_shuffled_input_is_sorted_before_shifting(self):
        df = make_synthetic_daily(n_days=30)
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

        ordered_matrix = build_feature_matrix(df)
        shuffled_matrix = build_feature_matrix(shuffled)

        pd.testing.assert_frame_equal(ordered_matrix, shuffled_matrix)

    def test_output_dates_are_strictly_increasing(self):
        df = make_synthetic_daily(n_days=30).sample(frac=1.0, random_state=3).reset_index(drop=True)
        matrix = build_feature_matrix(df)
        self.assertTrue(matrix["date"].is_monotonic_increasing)
        self.assertTrue((matrix["date"].diff().dropna() == pd.Timedelta(days=1)).all())

    def test_duplicate_dates_raise(self):
        df = make_synthetic_daily(n_days=10)
        df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
        with self.assertRaises(DataUnavailableError):
            build_feature_matrix(df)

    def test_calendar_gap_raises_rather_than_shifting_across_it(self):
        # A positional shift() across a missing date would silently mis-date
        # every lag, so a gapped calendar must be refused outright.
        df = make_synthetic_daily(n_days=10).drop(index=4).reset_index(drop=True)
        with self.assertRaises(DataUnavailableError):
            build_feature_matrix(df)

    def test_missing_required_column_raises(self):
        df = make_synthetic_daily(n_days=10).drop(columns=[HUMIDITY_COL])
        with self.assertRaises(DataUnavailableError):
            build_feature_matrix(df)


class TestStructuralNullHandling(unittest.TestCase):
    """Part 11.14 — warm-up rows and the final target row."""

    def test_structural_rows_are_first_lookback_plus_final(self):
        df = make_synthetic_daily(n_days=30)
        matrix = build_feature_matrix(df)
        classification = classify_rows(matrix)

        self.assertEqual(classification["n_structural"], MAX_LOOKBACK + 1)
        self.assertEqual(classification["structural_index"], list(range(MAX_LOOKBACK)) + [len(matrix) - 1])
        self.assertEqual(classification["n_genuine_gap"], 0)
        self.assertEqual(classification["n_usable"], 30 - MAX_LOOKBACK - 1)

    def test_supervised_matrix_drops_exactly_the_structural_rows(self):
        df = make_synthetic_daily(n_days=30, start="2023-01-01")
        matrix = build_feature_matrix(df)
        usable, _ = supervised_matrix(matrix)

        self.assertEqual(len(usable), 30 - MAX_LOOKBACK - 1)
        self.assertEqual(usable["date"].iloc[0], pd.Timestamp("2023-01-08"))
        self.assertEqual(usable["date"].iloc[-1], pd.Timestamp("2023-01-29"))
        self.assertFalse(usable[FEATURE_COLUMNS + [TARGET_COL]].isna().any().any())

    def test_first_usable_row_has_every_lag_and_window_populated(self):
        df = make_synthetic_daily(n_days=30)
        usable, _ = supervised_matrix(build_feature_matrix(df))
        first = usable.iloc[0]
        for column in FEATURE_COLUMNS + [TARGET_COL]:
            self.assertFalse(pd.isna(first[column]), f"{column} unexpectedly NaN on the first usable row")


class TestGenuineMissingDataHandling(unittest.TestCase):
    """Part 11.15 — real source gaps are excluded AND reported, never filled."""

    def test_genuine_gap_is_classified_separately_from_structural(self):
        rainfall = [float(i) for i in range(30)]
        rainfall[15] = float("nan")  # a real missing observation
        df = make_synthetic_daily(n_days=30, rainfall=rainfall)
        matrix = build_feature_matrix(df)
        classification = classify_rows(matrix)

        self.assertGreater(classification["n_genuine_gap"], 0)
        # Structural count is unchanged — the gap is not miscounted as warm-up.
        self.assertEqual(classification["n_structural"], MAX_LOOKBACK + 1)
        self.assertIn("2023-01-16", classification["genuine_gaps"])  # index 15

    def test_gap_affects_every_row_that_depends_on_it(self):
        rainfall = [float(i) for i in range(30)]
        rainfall[15] = float("nan")
        df = make_synthetic_daily(n_days=30, rainfall=rainfall)
        classification = classify_rows(build_feature_matrix(df))

        # The missing day at index 15 is used by rows 15..22 (lag_7 reach)
        # and by row 14 as its T+1 target.
        affected = set(classification["genuine_gap_index"])
        for position in range(15, 23):
            self.assertIn(position, affected, f"row {position} depends on the missing day but was not flagged")
        self.assertIn(14, affected, "row 14's target is the missing day but was not flagged")

    def test_gap_rows_are_excluded_from_the_supervised_matrix(self):
        rainfall = [float(i) for i in range(30)]
        rainfall[15] = float("nan")
        df = make_synthetic_daily(n_days=30, rainfall=rainfall)
        usable, classification = supervised_matrix(build_feature_matrix(df))

        self.assertFalse(usable[FEATURE_COLUMNS + [TARGET_COL]].isna().any().any())
        self.assertNotIn(pd.Timestamp("2023-01-16"), set(usable["date"]))
        self.assertEqual(len(usable), classification["n_usable"])

    def test_gap_report_names_the_variable_and_dates(self):
        humidity = [50.0 + i * 0.1 for i in range(30)]
        humidity[20] = float("nan")
        df = make_synthetic_daily(n_days=30, humidity=humidity)
        classification = classify_rows(build_feature_matrix(df))

        reported = classification["genuine_gaps"]
        self.assertTrue(reported, "a genuine humidity gap must be reported")
        some_entry = reported[sorted(reported)[0]]
        self.assertIn(HUMIDITY_COL, some_entry)

    def test_no_interpolation_or_filling_occurs(self):
        rainfall = [float(i) for i in range(30)]
        rainfall[15] = float("nan")
        df = make_synthetic_daily(n_days=30, rainfall=rainfall)
        matrix = build_feature_matrix(df)
        # The NaN must survive into the matrix untouched, not be filled.
        self.assertTrue(pd.isna(matrix[RAINFALL_COL].iloc[15]))
        self.assertTrue(pd.isna(matrix["rainfall_lag_1"].iloc[16]))
        self.assertTrue(pd.isna(matrix[TARGET_COL].iloc[14]))


class TestFutureLeakage(unittest.TestCase):
    """PART 10 (mandatory) — the definitive temporal-leakage regression."""

    def _perturb_and_compare(self, df, perturb_position, column):
        matrix = build_feature_matrix(df)

        tampered_df = df.copy()
        tampered_df.loc[perturb_position, column] += 1000.0
        tampered_matrix = build_feature_matrix(tampered_df)

        perturbed_date = pd.to_datetime(df["date"].iloc[perturb_position])
        return matrix, tampered_matrix, perturbed_date

    def test_no_feature_row_before_the_change_is_affected(self):
        df = make_synthetic_daily(n_days=60)
        perturb_position = 40
        matrix, tampered, perturbed_date = self._perturb_and_compare(df, perturb_position, RAINFALL_COL)

        # Every FEATURE row strictly before the perturbed date must be
        # byte-identical: no feature may reach forward in time.
        earlier = matrix["date"] < perturbed_date
        pd.testing.assert_frame_equal(
            matrix.loc[earlier, FEATURE_COLUMNS].reset_index(drop=True),
            tampered.loc[earlier, FEATURE_COLUMNS].reset_index(drop=True),
        )

    def test_target_before_the_change_is_unaffected_except_the_legitimate_T_minus_1(self):
        df = make_synthetic_daily(n_days=60)
        perturb_position = 40
        matrix, tampered, perturbed_date = self._perturb_and_compare(df, perturb_position, RAINFALL_COL)

        # target(T) == rainfall(T+1), so exactly ONE earlier row's target
        # legitimately changes: the row dated one day before the change.
        changed = differing_positions(matrix[TARGET_COL], tampered[TARGET_COL])
        changed_dates = set(matrix["date"].iloc[changed])
        self.assertEqual(changed_dates, {perturbed_date - pd.Timedelta(days=1)})

    def test_lag_features_change_only_at_or_after_the_expected_offsets(self):
        df = make_synthetic_daily(n_days=60)
        perturb_position = 40
        matrix, tampered, _ = self._perturb_and_compare(df, perturb_position, RAINFALL_COL)

        for lag in LAGS:
            column = f"rainfall_lag_{lag}"
            differing = differing_positions(matrix[column], tampered[column])
            self.assertEqual(differing, [perturb_position + lag],
                             f"{column} should differ at exactly one row, {lag} day(s) after the change")

    def test_rolling_features_change_only_within_the_trailing_window(self):
        df = make_synthetic_daily(n_days=60)
        perturb_position = 40
        matrix, tampered, _ = self._perturb_and_compare(df, perturb_position, RAINFALL_COL)

        for window in (3, 7):
            for column in (f"rainfall_rolling_sum_{window}", f"rainfall_rolling_mean_{window}"):
                differing = differing_positions(matrix[column], tampered[column])
                expected = list(range(perturb_position, perturb_position + window))
                self.assertEqual(differing, expected,
                                 f"{column} must change only for the {window} rows whose trailing "
                                 "window contains the changed day — never earlier")

    def test_temperature_and_humidity_features_are_also_leak_free(self):
        for column, prefix in ((TEMPERATURE_COL, "temperature"), (HUMIDITY_COL, "humidity")):
            df = make_synthetic_daily(n_days=60)
            perturb_position = 35
            matrix, tampered, perturbed_date = self._perturb_and_compare(df, perturb_position, column)

            earlier = matrix["date"] < perturbed_date
            pd.testing.assert_frame_equal(
                matrix.loc[earlier, FEATURE_COLUMNS].reset_index(drop=True),
                tampered.loc[earlier, FEATURE_COLUMNS].reset_index(drop=True),
            )
            for lag in LAGS:
                lag_column = f"{prefix}_lag_{lag}"
                differing = differing_positions(matrix[lag_column], tampered[lag_column])
                self.assertEqual(differing, [perturb_position + lag])

    def test_later_rows_do_change_so_the_assertion_is_not_vacuous(self):
        df = make_synthetic_daily(n_days=60)
        perturb_position = 40
        matrix, tampered, perturbed_date = self._perturb_and_compare(df, perturb_position, RAINFALL_COL)

        later = matrix["date"] > perturbed_date
        self.assertFalse(
            matrix.loc[later, FEATURE_COLUMNS].equals(tampered.loc[later, FEATURE_COLUMNS]),
            "later rows must reflect the change — otherwise the leakage test proves nothing",
        )

    def test_leakage_holds_on_the_final_supervised_matrix_too(self):
        # The same guarantee must survive structural-null removal, since
        # that is the frame a model would actually consume.
        df = make_synthetic_daily(n_days=60)
        perturb_position = 40
        perturbed_date = pd.to_datetime(df["date"].iloc[perturb_position])

        usable, _ = supervised_matrix(build_feature_matrix(df))
        tampered_df = df.copy()
        tampered_df.loc[perturb_position, RAINFALL_COL] += 1000.0
        tampered_usable, _ = supervised_matrix(build_feature_matrix(tampered_df))

        earlier = usable["date"] < perturbed_date
        pd.testing.assert_frame_equal(
            usable.loc[earlier, FEATURE_COLUMNS].reset_index(drop=True),
            tampered_usable.loc[earlier, FEATURE_COLUMNS].reset_index(drop=True),
        )


class TestColumnContract(unittest.TestCase):
    def test_column_order_is_deterministic_and_complete(self):
        df = make_synthetic_daily(n_days=30)
        matrix = build_feature_matrix(df)
        self.assertEqual(list(matrix.columns), all_columns())
        # Rebuilding gives the identical order.
        self.assertEqual(list(build_feature_matrix(df).columns), all_columns())

    def test_no_source_filename_or_metadata_columns_leak_in(self):
        df = make_synthetic_daily(n_days=30)
        df["source_file"] = "should_not_appear.nc"
        matrix = build_feature_matrix(df)
        self.assertNotIn("source_file", matrix.columns)

    def test_expected_feature_groups_present(self):
        columns = set(feature_columns())
        for lag in LAGS:
            self.assertIn(f"rainfall_lag_{lag}", columns)
            self.assertIn(f"temperature_lag_{lag}", columns)
            self.assertIn(f"humidity_lag_{lag}", columns)
        for window in (3, 7):
            self.assertIn(f"rainfall_rolling_sum_{window}", columns)
            self.assertIn(f"rainfall_rolling_mean_{window}", columns)
        for column in ("month", "day_of_year", "sin_day_of_year", "cos_day_of_year"):
            self.assertIn(column, columns)


class TestRunWritesOnlyItsOwnArtifacts(unittest.TestCase):
    """Guards the Part 12 boundary: this builder must never write a model."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_run_end_to_end_on_synthetic_input(self):
        df = make_synthetic_daily(n_days=40)
        input_path = self.tmp_path / "unified.csv"
        df.to_csv(input_path, index=False)
        output_path = self.tmp_path / "features.csv"

        result = run(input_path=input_path, output_path=output_path)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["rows_before_null_handling"], 40)
        self.assertEqual(result["rows_after_structural_null_removal"], 40 - MAX_LOOKBACK - 1)
        self.assertTrue(output_path.exists())

        written = pd.read_csv(output_path)
        self.assertEqual(list(written.columns), all_columns())
        self.assertFalse(written.isna().any().any())

        # Only the features CSV and its sidecar — no model artifacts.
        produced = sorted(p.name for p in self.tmp_path.iterdir())
        self.assertEqual(produced, ["features.csv", "features.csv.meta.json", "unified.csv"])

    def test_missing_input_reports_pending(self):
        result = run(input_path=self.tmp_path / "nope.csv", output_path=self.tmp_path / "out.csv")
        self.assertEqual(result["status"], "pending")

    def test_gapped_input_reports_blocked(self):
        df = make_synthetic_daily(n_days=20).drop(index=5).reset_index(drop=True)
        input_path = self.tmp_path / "gapped.csv"
        df.to_csv(input_path, index=False)
        result = run(input_path=input_path, output_path=self.tmp_path / "out.csv")
        self.assertEqual(result["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
