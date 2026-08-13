import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from preparation.pipelines import build_mumbai_climate_daily as pipeline


def _write_series_csv(path: Path, dates, values):
    pd.DataFrame({"date": dates, "value": values}).to_csv(path, index=False)


class TestBuildMumbaiClimateDaily(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.out_dir = self.tmp_path / "out"
        self.rainfall_path = self.tmp_path / "rainfall.csv"
        self.maxt_path = self.tmp_path / "maximum_temperature.csv"
        self.humidity_path = self.tmp_path / "humidity.csv"

        self.sources_patch = {
            "rainfall_mm": ("rainfall", self.rainfall_path),
            "maximum_temperature_c": ("maximum_temperature", self.maxt_path),
            "relative_humidity_pct": ("humidity", self.humidity_path),
        }
        self._orig_sources = pipeline.SOURCES
        pipeline.SOURCES = self.sources_patch

    def tearDown(self):
        pipeline.SOURCES = self._orig_sources
        self._tmpdir.cleanup()

    def test_missing_source_file_reports_pending(self):
        result = pipeline.run(out_dir=self.out_dir)
        self.assertEqual(result["status"], "pending")

    def test_common_dates_across_differing_coverage(self):
        # Full-year rainfall/temperature, Q1-only humidity -> common range = Q1.
        full_year_dates = pd.date_range("2024-01-01", "2024-12-31", freq="D").strftime("%Y-%m-%d")
        q1_dates = pd.date_range("2024-01-01", "2024-03-31", freq="D").strftime("%Y-%m-%d")

        _write_series_csv(self.rainfall_path, full_year_dates, [1.0] * len(full_year_dates))
        _write_series_csv(self.maxt_path, full_year_dates, [30.0] * len(full_year_dates))
        _write_series_csv(self.humidity_path, q1_dates, [60.0] * len(q1_dates))

        result = pipeline.run(out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["n_rows"], len(q1_dates))
        self.assertEqual(result["date_range"], ["2024-01-01", "2024-03-31"])

        df = pd.read_csv(result["output"])
        self.assertEqual(len(df), len(q1_dates))
        self.assertFalse(df.isna().any().any())
        self.assertListEqual(list(df.columns), ["date", "rainfall_mm", "maximum_temperature_c", "relative_humidity_pct"])

        meta = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(meta["n_rows"], len(q1_dates))
        self.assertIn("AOI-level", meta["assembly_note"])

    def test_coverage_report_names_the_limiting_variable_and_discarded_periods(self):
        # Full-year rainfall/temperature vs Q1-only humidity: the 275
        # days dropped from each wider variable must be reported, not
        # silently discarded, and the limiting variable derived from the
        # data rather than assumed.
        full_year = pd.date_range("2024-01-01", "2024-12-31", freq="D").strftime("%Y-%m-%d")
        q1 = pd.date_range("2024-01-01", "2024-03-31", freq="D").strftime("%Y-%m-%d")

        _write_series_csv(self.rainfall_path, full_year, [1.0] * len(full_year))
        _write_series_csv(self.maxt_path, full_year, [30.0] * len(full_year))
        _write_series_csv(self.humidity_path, q1, [60.0] * len(q1))

        result = pipeline.run(out_dir=self.out_dir)

        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["limiting_variable"], "relative_humidity_pct")

        coverage = result["coverage_by_variable"]
        self.assertEqual(coverage["relative_humidity_pct"]["n_days_excluded_by_intersection"], 0)
        for wider in ("rainfall_mm", "maximum_temperature_c"):
            self.assertEqual(coverage[wider]["own_n_days"], 366)
            self.assertEqual(coverage[wider]["n_days_excluded_by_intersection"], 366 - 91)
            # Summarized as one contiguous discarded period, not 275 rows.
            self.assertEqual(
                coverage[wider]["periods_excluded_by_intersection"],
                [["2024-04-01", "2024-12-31"]],
            )

        meta = json.loads(Path(result["metadata_path"]).read_text())
        self.assertEqual(meta["limiting_variable"], "relative_humidity_pct")
        self.assertIn("coverage_by_variable", meta)

    def test_coverage_reported_even_when_no_dates_overlap(self):
        # The blocked path must still explain what each variable held —
        # otherwise a total mismatch gives no clue which to fix.
        _write_series_csv(self.rainfall_path, ["2024-01-01", "2024-01-02"], [1.0, 2.0])
        _write_series_csv(self.maxt_path, ["2024-06-01", "2024-06-02"], [30.0, 31.0])
        _write_series_csv(self.humidity_path, ["2024-01-01", "2024-01-02"], [60.0, 61.0])

        result = pipeline.run(out_dir=self.out_dir)

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(
            result["coverage_by_variable"]["maximum_temperature_c"]["own_date_range"],
            ["2024-06-01", "2024-06-02"],
        )

    def test_discarded_periods_are_split_when_non_contiguous(self):
        # Humidity present in Jan and Mar but not Feb: the wider
        # variables' discarded coverage must report two separate periods,
        # not one range spanning a month that was actually kept.
        jan_mar = list(pd.date_range("2024-01-01", "2024-01-31", freq="D").strftime("%Y-%m-%d")) + \
                  list(pd.date_range("2024-03-01", "2024-03-31", freq="D").strftime("%Y-%m-%d"))
        full = pd.date_range("2024-01-01", "2024-03-31", freq="D").strftime("%Y-%m-%d")

        _write_series_csv(self.rainfall_path, full, [1.0] * len(full))
        _write_series_csv(self.maxt_path, full, [30.0] * len(full))
        _write_series_csv(self.humidity_path, jan_mar, [60.0] * len(jan_mar))

        result = pipeline.run(out_dir=self.out_dir)

        # A February hole in the common dates is a gap -> blocked, and
        # the excluded-period report localizes it to February.
        self.assertEqual(result["status"], "blocked")
        self.assertIn("gap", result["reason"])
        self.assertEqual(
            result["coverage_by_variable"]["rainfall_mm"]["periods_excluded_by_intersection"],
            [["2024-02-01", "2024-02-29"]],
        )

    def test_duplicate_dates_in_source_reports_blocked(self):
        dates = ["2024-01-01", "2024-01-01", "2024-01-02"]
        _write_series_csv(self.rainfall_path, dates, [1.0, 1.0, 2.0])
        _write_series_csv(self.maxt_path, dates, [30.0, 30.0, 31.0])
        _write_series_csv(self.humidity_path, dates, [60.0, 60.0, 61.0])

        result = pipeline.run(out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("duplicate", result["reason"])

    def test_no_overlap_reports_blocked(self):
        _write_series_csv(self.rainfall_path, ["2024-01-01", "2024-01-02"], [1.0, 2.0])
        _write_series_csv(self.maxt_path, ["2024-06-01", "2024-06-02"], [30.0, 31.0])
        _write_series_csv(self.humidity_path, ["2024-01-01", "2024-01-02"], [60.0, 61.0])

        result = pipeline.run(out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("overlap", result["reason"])

    def test_gap_in_common_dates_reports_blocked(self):
        # rainfall/temperature skip 2024-01-02 entirely -> common dates
        # have a gap even though each individual source is internally
        # contiguous over its own range.
        dates_with_gap = ["2024-01-01", "2024-01-03"]
        full_dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        _write_series_csv(self.rainfall_path, dates_with_gap, [1.0, 2.0])
        _write_series_csv(self.maxt_path, dates_with_gap, [30.0, 31.0])
        _write_series_csv(self.humidity_path, full_dates, [60.0, 61.0, 62.0])

        result = pipeline.run(out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("gap", result["reason"])

    def test_out_of_range_humidity_reports_blocked(self):
        dates = ["2024-01-01", "2024-01-02"]
        _write_series_csv(self.rainfall_path, dates, [1.0, 2.0])
        _write_series_csv(self.maxt_path, dates, [30.0, 31.0])
        _write_series_csv(self.humidity_path, dates, [60.0, 150.0])

        result = pipeline.run(out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("humidity", result["reason"])

    def test_negative_rainfall_reports_blocked(self):
        dates = ["2024-01-01", "2024-01-02"]
        _write_series_csv(self.rainfall_path, dates, [-1.0, 2.0])
        _write_series_csv(self.maxt_path, dates, [30.0, 31.0])
        _write_series_csv(self.humidity_path, dates, [60.0, 61.0])

        result = pipeline.run(out_dir=self.out_dir)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("rainfall", result["reason"])


if __name__ == "__main__":
    unittest.main()
