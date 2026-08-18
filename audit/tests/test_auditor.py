"""Unit tests for the Historical Dataset Integrity Auditor using synthetic fixtures.

Tests never read or modify real active ERA5 acquisition files or production datasets.
Tests never train models.
"""
import calendar
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from audit.imd_audit import (
    audit_single_imd_year,
    audit_imd_rainfall,
    imd_rainfall_filename,
)
from audit.era5_audit import (
    audit_single_era5_month,
    audit_era5_land,
    CANONICAL_8_VARIABLES,
    SHORT_TO_CANON,
    CANON_TO_SHORT,
    EXPECTED_UNITS,
)
from audit.processed_audit import (
    audit_single_processed_csv,
    audit_processed_timeseries,
)
from audit.matrix import (
    generate_coverage_matrix,
    coverage_matrix_to_csv,
    format_summary_report,
)


def _create_synthetic_imd_nc(
    target_path: Path,
    year: int,
    n_days: int = None,
    units: str = "mm",
    missing_value: float = -999.0,
    fill_value: float = 5.0,
    duplicate_dates: bool = False,
    offset_days: int = 0,
    wrong_grid_step: bool = False,
    lat_bounds: tuple = (6.5, 38.5),
    lon_bounds: tuple = (66.5, 100.0),
    include_nan: bool = False,
) -> Path:
    """Helper creating a synthetic IMD RF25 NetCDF fixture."""
    is_leap = calendar.isleap(year)
    total_days = (366 if is_leap else 365) if n_days is None else n_days

    start_date = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=offset_days)
    times = pd.date_range(start_date, periods=total_days, freq="D")
    if duplicate_dates and len(times) > 1:
        times = times.insert(1, times[0])[:total_days]

    step = 0.5 if wrong_grid_step else 0.25
    lats = np.arange(18.75, 19.5, step)
    lons = np.arange(72.75, 73.25, step)

    arr = np.full((len(times), len(lats), len(lons)), fill_value, dtype="float32")
    if include_nan:
        arr[0, 0, 0] = np.nan

    ds = xr.Dataset(
        {
            "RAINFALL": (
                ["TIME", "LATITUDE", "LONGITUDE"],
                arr,
                {"units": units, "missing_value": missing_value},
            )
        },
        coords={"TIME": times, "LATITUDE": lats, "LONGITUDE": lons},
    )
    ds.to_netcdf(target_path, encoding={"RAINFALL": {"_FillValue": missing_value}})
    ds.close()
    return target_path


def _create_synthetic_era5_nc(
    target_path: Path,
    year: int,
    month: int,
    variables: list = None,
    n_hours: int = None,
    units_dict: dict = None,
    lat_points: int = 5,
    lon_points: int = 4,
    duplicate_hour: bool = False,
    missing_hour: bool = False,
    offset_hours: int = 0,
) -> Path:
    """Helper creating a synthetic ERA5-Land monthly NetCDF fixture."""
    total_hours = calendar.monthrange(year, month)[1] * 24 if n_hours is None else n_hours
    start_t = pd.Timestamp(year, month, 1, 0, 0) + pd.Timedelta(hours=offset_hours)
    times = pd.date_range(start_t, periods=total_hours, freq="h")

    if duplicate_hour and len(times) > 1:
        times = times.insert(1, times[0])[:total_hours]
    if missing_hour and len(times) > 5:
        times = times.delete(3)

    lats = np.linspace(19.3, 18.9, lat_points)  # descending
    lons = np.linspace(72.7, 73.0, lon_points)  # ascending

    vars_to_include = variables if variables is not None else list(CANON_TO_SHORT.keys())
    data_vars = {}
    for var in vars_to_include:
        short_name = CANON_TO_SHORT.get(var, var)
        unit = (units_dict or {}).get(short_name, EXPECTED_UNITS.get(short_name, "K"))
        arr = np.full((len(times), len(lats), len(lons)), 295.0, dtype="float32")
        data_vars[short_name] = (["valid_time", "latitude", "longitude"], arr, {"units": unit})

    ds = xr.Dataset(data_vars, coords={"valid_time": times, "latitude": lats, "longitude": lons})
    ds.to_netcdf(target_path)
    ds.close()
    return target_path


class TestImdRainfallAudit(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_complete_regular_and_leap_year(self):
        # Regular year (2023 - 365 days)
        nc_2023 = self.raw_dir / imd_rainfall_filename(2023)
        _create_synthetic_imd_nc(nc_2023, 2023)
        sidecar_2023 = self.raw_dir / f"{nc_2023.name}.json"
        sidecar_2023.write_text(json.dumps({"project_metadata": {"source_id": "imd_rainfall"}}))

        res_2023 = audit_single_imd_year(2023, raw_dir=self.raw_dir)
        self.assertTrue(res_2023["file_exists"])
        self.assertTrue(res_2023["readable"])
        self.assertEqual(res_2023["actual_days"], 365)
        self.assertEqual(res_2023["data_status"], "DATA_VALID")
        self.assertEqual(res_2023["provenance_status"], "AVAILABLE")
        self.assertEqual(res_2023["status"], "COMPLETE_AND_VALID")

        # Leap year (2024 - 366 days)
        nc_2024 = self.raw_dir / imd_rainfall_filename(2024)
        _create_synthetic_imd_nc(nc_2024, 2024)
        res_2024 = audit_single_imd_year(2024, raw_dir=self.raw_dir)
        self.assertTrue(res_2024["is_leap_year"])
        self.assertEqual(res_2024["actual_days"], 366)
        self.assertEqual(res_2024["data_status"], "DATA_VALID")
        # 2024 lacks sidecar -> METADATA_INCOMPLETE
        self.assertEqual(res_2024["provenance_status"], "METADATA_INCOMPLETE")
        self.assertEqual(res_2024["status"], "DATA_VALID_METADATA_INCOMPLETE")

    def test_missing_day_and_duplicate_timestamp(self):
        # 364 days instead of 365
        nc_gap = self.raw_dir / imd_rainfall_filename(2021)
        _create_synthetic_imd_nc(nc_gap, 2021, n_days=364)
        res_gap = audit_single_imd_year(2021, raw_dir=self.raw_dir)
        self.assertEqual(res_gap["data_status"], "INVALID")
        self.assertGreater(res_gap["missing_dates_count"], 0)

        # Duplicate dates
        nc_dupe = self.raw_dir / imd_rainfall_filename(2022)
        _create_synthetic_imd_nc(nc_dupe, 2022, duplicate_dates=True)
        res_dupe = audit_single_imd_year(2022, raw_dir=self.raw_dir)
        self.assertEqual(res_dupe["data_status"], "INVALID")
        self.assertGreater(res_dupe["duplicate_dates_count"], 0)

    def test_out_of_year_timestamps(self):
        nc_shifted = self.raw_dir / imd_rainfall_filename(2019)
        _create_synthetic_imd_nc(nc_shifted, 2019, offset_days=400)
        res = audit_single_imd_year(2019, raw_dir=self.raw_dir)
        self.assertEqual(res["data_status"], "INVALID")
        self.assertGreater(res["out_of_year_dates_count"], 0)

    def test_corrupt_file_handling(self):
        nc_corrupt = self.raw_dir / imd_rainfall_filename(2018)
        nc_corrupt.write_bytes(b"garbage not netcdf")
        res = audit_single_imd_year(2018, raw_dir=self.raw_dir)
        self.assertFalse(res["readable"])
        self.assertEqual(res["data_status"], "CORRUPT")
        self.assertEqual(res["status"], "CORRUPT")

    def test_multi_year_corpus_audit(self):
        # Create years 2001 and 2002
        _create_synthetic_imd_nc(self.raw_dir / imd_rainfall_filename(2001), 2001)
        _create_synthetic_imd_nc(self.raw_dir / imd_rainfall_filename(2002), 2002)

        report = audit_imd_rainfall(raw_dir=self.raw_dir, years=[2001, 2002, 2003])
        self.assertEqual(report["total_years_expected"], 3)
        self.assertEqual(report["files_present"], 2)
        self.assertEqual(report["missing_years"], 1)
        self.assertEqual(report["data_valid_years"], 2)
        self.assertTrue(report["grid_consistent_across_years"])


class TestEra5LandAudit(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_all_8_variables_present_is_complete(self):
        nc = self.raw_dir / "era5_land_2023_01.nc"
        _create_synthetic_era5_nc(nc, 2023, 1, variables=CANONICAL_8_VARIABLES)
        sidecar = self.raw_dir / "era5_land_2023_01.json"
        sidecar.write_text(json.dumps({"provenance": "cds"}))

        res = audit_single_era5_month(2023, 1, raw_dir=self.raw_dir)
        self.assertTrue(res["file_exists"])
        self.assertTrue(res["readable"])
        self.assertTrue(res["is_8_variable_complete"])
        self.assertEqual(res["present_canon_count"], 8)
        self.assertEqual(res["status"], "COMPLETE")
        self.assertEqual(res["actual_hourly_count"], 31 * 24)
        self.assertTrue(res["units_valid"])

    def test_missing_variables_is_incomplete(self):
        # Month with only 2 variables (temperature + dewpoint)
        nc = self.raw_dir / "era5_land_2023_02.nc"
        _create_synthetic_era5_nc(nc, 2023, 2, variables=["2m_temperature", "2m_dewpoint_temperature"])

        res = audit_single_era5_month(2023, 2, raw_dir=self.raw_dir)
        self.assertTrue(res["file_exists"])
        self.assertTrue(res["readable"])
        self.assertFalse(res["is_8_variable_complete"])
        self.assertEqual(res["present_canon_count"], 2)
        self.assertEqual(res["status"], "INCOMPLETE")
        self.assertEqual(len(res["missing_canon_variables"]), 6)
        self.assertIn("total_precipitation", res["missing_canon_variables"])

    def test_nested_batch_discovery(self):
        # Create nested file: era5_land_2006_2010/raw/2006/2006_05.nc
        batch_dir = self.raw_dir / "era5_land_2006_2010" / "raw" / "2006"
        batch_dir.mkdir(parents=True, exist_ok=True)
        nested_nc = batch_dir / "2006_05.nc"
        _create_synthetic_era5_nc(nested_nc, 2006, 5, variables=CANONICAL_8_VARIABLES)

        res = audit_single_era5_month(2006, 5, raw_dir=self.raw_dir)
        self.assertTrue(res["file_exists"])
        self.assertEqual(res["status"], "COMPLETE")
        self.assertEqual(res["actual_hourly_count"], 31 * 24)

    def test_wrong_hourly_count_and_missing_timestamps(self):
        nc = self.raw_dir / "era5_land_2024_04.nc"
        # 30 days = 720 hours; supply 700
        _create_synthetic_era5_nc(nc, 2024, 4, n_hours=700)

        res = audit_single_era5_month(2024, 4, raw_dir=self.raw_dir)
        self.assertEqual(res["status"], "INCOMPLETE")
        self.assertNotEqual(res["actual_hourly_count"], res["expected_hourly_count"])
        self.assertGreater(res["missing_timestamps_count"], 0)

    def test_inconsistent_spatial_grid(self):
        nc = self.raw_dir / "era5_land_2022_01.nc"
        _create_synthetic_era5_nc(nc, 2022, 1, lat_points=10, lon_points=10)
        res = audit_single_era5_month(2022, 1, raw_dir=self.raw_dir)
        self.assertFalse(res["coordinates_valid"])
        self.assertEqual(res["status"], "INVALID")

    def test_missing_month_handled_gracefully(self):
        res = audit_single_era5_month(2015, 6, raw_dir=self.raw_dir)
        self.assertFalse(res["file_exists"])
        self.assertEqual(res["status"], "MISSING")

    def test_corpus_summary_reporting(self):
        # 1 complete, 1 incomplete, 1 missing
        nc1 = self.raw_dir / "era5_land_2023_01.nc"
        _create_synthetic_era5_nc(nc1, 2023, 1, variables=CANONICAL_8_VARIABLES)

        nc2 = self.raw_dir / "era5_land_2023_02.nc"
        _create_synthetic_era5_nc(nc2, 2023, 2, variables=["2m_temperature"])

        periods = [(2023, 1), (2023, 2), (2023, 3)]
        report = audit_era5_land(raw_dir=self.raw_dir, periods=periods)
        self.assertEqual(report["total_months_expected"], 3)
        self.assertEqual(report["complete_months_count"], 1)
        self.assertEqual(report["incomplete_months_count"], 1)
        self.assertEqual(report["missing_months_count"], 1)
        self.assertFalse(report["is_corpus_fully_complete"])


class TestProcessedTimeseriesAudit(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.ts_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_valid_ml_ready_timeseries(self):
        dates = pd.date_range("2023-01-01", periods=100, freq="D")
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": np.random.rand(100)})
        csv_path = self.ts_dir / "rainfall.csv"
        df.to_csv(csv_path, index=False)
        meta_path = self.ts_dir / "rainfall.csv.meta.json"
        meta_path.write_text(json.dumps({"provider": "IMD Pune", "dataset": "RF25"}))

        res = audit_single_processed_csv(csv_path, base_dir=self.ts_dir)
        self.assertTrue(res["readable"])
        self.assertEqual(res["row_count"], 100)
        self.assertEqual(res["span_days"], 100)
        self.assertEqual(res["total_null_cells"], 0)
        self.assertEqual(res["duplicate_dates_count"], 0)
        self.assertEqual(res["missing_dates_count"], 0)
        self.assertTrue(res["metadata_sidecar_valid"])
        self.assertTrue(res["is_ml_ready"])

    def test_timeseries_with_gaps_and_nulls(self):
        dates = pd.date_range("2023-01-01", periods=80, freq="D")
        # remove a date to introduce a gap
        dates = dates.delete(10)
        values = [5.0] * len(dates)
        values[5] = np.nan  # introduce null
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": values})
        csv_path = self.ts_dir / "temperature.csv"
        df.to_csv(csv_path, index=False)

        res = audit_single_processed_csv(csv_path, base_dir=self.ts_dir)
        self.assertFalse(res["is_ml_ready"])
        self.assertEqual(res["missing_dates_count"], 1)
        self.assertEqual(res["total_null_cells"], 1)

    def test_timeseries_too_short(self):
        # 30 observations (< MIN_OBSERVATIONS 60)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": np.random.rand(30)})
        csv_path = self.ts_dir / "short.csv"
        df.to_csv(csv_path, index=False)

        res = audit_single_processed_csv(csv_path, base_dir=self.ts_dir)
        self.assertFalse(res["is_ml_ready"])
        self.assertIn("Insufficient observations", res["ml_readiness_reason"])


class TestMatrixAndFormatting(unittest.TestCase):
    def test_matrix_and_summary_report_generation(self):
        imd_audit = {
            "total_years_expected": 24,
            "data_valid_years": 24,
            "complete_and_valid_years": 23,
            "metadata_incomplete_years": 1,
            "invalid_years": 0,
            "missing_years": 0,
            "files_present": 24,
            "grid_consistent_across_years": True,
            "yearly_records": {
                2023: {
                    "year": 2023, "status": "COMPLETE_AND_VALID", "variable_present": True,
                    "is_leap_year": False, "provenance_status": "AVAILABLE",
                    "actual_days": 365, "expected_days": 365, "sidecar_exists": True, "sidecar_valid": True,
                    "issues": [],
                },
                2024: {
                    "year": 2024, "status": "DATA_VALID_METADATA_INCOMPLETE", "variable_present": True,
                    "is_leap_year": True, "provenance_status": "METADATA_INCOMPLETE",
                    "actual_days": 366, "expected_days": 366, "sidecar_exists": False, "sidecar_valid": False,
                    "issues": [],
                }
            }
        }
        era5_audit = {
            "total_months_expected": 288,
            "complete_months_count": 60,
            "incomplete_months_count": 50,
            "missing_months_count": 178,
            "invalid_months_count": 0,
            "is_corpus_fully_complete": False,
            "variable_presence_summary": {
                v: {"present_months": 60, "total_months": 288, "pct": 20.8}
                for v in CANONICAL_8_VARIABLES
            },
            "monthly_records": {
                "2001-01": {
                    "period": "2001-01", "status": "COMPLETE", "variables_canon_present": CANONICAL_8_VARIABLES,
                    "missing_canon_variables": [], "sidecar_exists": True, "actual_hourly_count": 744,
                    "expected_hourly_count": 744, "candidate_files": ["2001_01.nc"], "issues": [],
                }
            }
        }
        processed_audit = {
            "total_datasets_found": 1,
            "ml_ready_count": 1,
            "datasets": {
                "rainfall.csv": {
                    "first_date": "2023-01-01", "last_date": "2024-12-31",
                    "is_ml_ready": True, "columns": ["date", "rainfall_mm"],
                    "metadata_sidecar_exists": True, "metadata_sidecar_valid": True,
                    "row_count": 731, "span_days": 731, "total_null_cells": 0,
                    "ml_readiness_reason": None, "issues": [],
                }
            }
        }

        matrix = generate_coverage_matrix(imd_audit, era5_audit, processed_audit)
        self.assertEqual(len(matrix), 4)  # 2 IMD + 1 ERA5 + 1 Processed

        csv_text = coverage_matrix_to_csv(matrix)
        self.assertIn("dataset,period,granularity,status", csv_text)
        self.assertIn("imd_rf25,2023,yearly,COMPLETE_AND_VALID", csv_text)

        summary_text = format_summary_report(imd_audit, era5_audit, processed_audit)
        self.assertIn("MEGHDRISHTI HISTORICAL DATASET INTEGRITY AUDIT", summary_text)
        self.assertIn("IMD RF25 DAILY GRIDDED RAINFALL (2001-2024)", summary_text)
        self.assertIn("ERA5-LAND 8-VARIABLE REANALYSIS (2001-2024)", summary_text)


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name) / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.proc_dir = Path(self._tmpdir.name) / "processed"
        self.proc_dir.mkdir(parents=True, exist_ok=True)

        # Create 1 synthetic IMD file
        _create_synthetic_imd_nc(self.raw_dir / imd_rainfall_filename(2023), 2023)
        # Create 1 synthetic ERA5 file
        _create_synthetic_era5_nc(self.raw_dir / "era5_land_2023_01.nc", 2023, 1, variables=CANONICAL_8_VARIABLES)
        # Create 1 synthetic Processed CSV
        df = pd.DataFrame({"date": ["2023-01-01", "2023-01-02"], "rainfall_mm": [0.0, 5.0]})
        df.to_csv(self.proc_dir / "rainfall.csv", index=False)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_cli_json_output(self):
        from unittest.mock import patch
        from io import StringIO
        import audit.cli

        test_args = [
            "audit.cli", "audit-data", "--json",
            "--raw-dir", str(self.raw_dir),
            "--processed-dir", str(self.proc_dir),
        ]
        with patch.object(sys, "argv", test_args), patch("sys.stdout", new=StringIO()) as fake_out:
            with self.assertRaises(SystemExit) as cm:
                audit.cli.main()
            self.assertEqual(cm.exception.code, 0)
            output = fake_out.getvalue()
            parsed = json.loads(output)
            self.assertIn("imd_rainfall", parsed)
            self.assertIn("era5_land", parsed)
            self.assertIn("processed_timeseries", parsed)
            self.assertIn("coverage_matrix", parsed)

    def test_cli_csv_matrix_output(self):
        from unittest.mock import patch
        from io import StringIO
        import audit.cli

        test_args = [
            "audit.cli", "audit-data", "--csv-matrix",
            "--raw-dir", str(self.raw_dir),
            "--processed-dir", str(self.proc_dir),
        ]
        with patch.object(sys, "argv", test_args), patch("sys.stdout", new=StringIO()) as fake_out:
            with self.assertRaises(SystemExit) as cm:
                audit.cli.main()
            self.assertEqual(cm.exception.code, 0)
            output = fake_out.getvalue()
            self.assertIn("dataset,period,granularity,status", output)
            self.assertIn("imd_rf25", output)
            self.assertIn("era5_land_8var", output)

    def test_cli_summary_output(self):
        from unittest.mock import patch
        from io import StringIO
        import audit.cli

        test_args = [
            "audit.cli", "audit-data", "--summary",
            "--raw-dir", str(self.raw_dir),
            "--processed-dir", str(self.proc_dir),
        ]
        with patch.object(sys, "argv", test_args), patch("sys.stdout", new=StringIO()) as fake_out:
            with self.assertRaises(SystemExit) as cm:
                audit.cli.main()
            self.assertEqual(cm.exception.code, 0)
            output = fake_out.getvalue()
            self.assertIn("MEGHDRISHTI HISTORICAL DATASET INTEGRITY AUDIT", output)


if __name__ == "__main__":
    import sys
    unittest.main()

