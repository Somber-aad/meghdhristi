import calendar
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from ingestion import historical
from ingestion.providers import era5_land_humidity as era5
from ingestion.providers import imd_max_temperature as imd_maxt
from ingestion.providers import imd_rainfall as imd_rain

FAKE_SECRET = "FAKE-SECRET-KEY-DO-NOT-LEAK-1234"


def _write_valid_month_bytes(target: str, request: dict) -> None:
    year, month = int(request["year"]), int(request["month"])
    n_days = calendar.monthrange(year, month)[1]
    times = pd.date_range(f"{year:04d}-{month:02d}-01", periods=n_days * 24, freq="h")
    t2m = np.full((len(times), 1, 1), 300.0, dtype="float32")
    d2m = np.full((len(times), 1, 1), 290.0, dtype="float32")
    ds = xr.Dataset(
        {
            "t2m": (["valid_time", "latitude", "longitude"], t2m, {"units": "K"}),
            "d2m": (["valid_time", "latitude", "longitude"], d2m, {"units": "K"}),
        },
        coords={"valid_time": times, "latitude": [19.0], "longitude": [72.9]},
    )
    ds.to_netcdf(target)


def _write_invalid_month_bytes(target: str, request: dict) -> None:
    # Deliberately writes the WRONG month's content (one month later than
    # requested) -- simulates a CDS response that doesn't match the request,
    # the exact real Feb/Mar 2024 mismatch class of failure.
    year, month = int(request["year"]), int(request["month"])
    wrong_month = month % 12 + 1
    wrong_year = year + (1 if month == 12 else 0)
    _write_valid_month_bytes(target, {"year": str(wrong_year), "month": f"{wrong_month:02d}"})


class FakeRemote:
    def __init__(self, request_id, write_fn, request):
        self.request_id = request_id
        self._write_fn = write_fn
        self._request = request

    def download(self, target):
        self._write_fn(target, self._request)


class FakeInnerClient:
    """Mimics `cdsapi.Client().client` (the ecmwf.datastores.Client)."""

    def __init__(self, write_fn=_write_valid_month_bytes, fail_first_n=0, exception_cls=RuntimeError):
        self._write_fn = write_fn
        self._fail_first_n = fail_first_n
        self.calls = 0
        self._exception_cls = exception_cls
        self.submitted = []

    def submit(self, dataset_id, request):
        self.calls += 1
        self.submitted.append((dataset_id, dict(request)))
        if self.calls <= self._fail_first_n:
            raise self._exception_cls(f"simulated transient failure #{self.calls}")
        return FakeRemote(f"fake-request-{self.calls}", self._write_fn, request)


class FakeCdsClient:
    def __init__(self, **kwargs):
        self.client = FakeInnerClient(**kwargs)
        self.key = FAKE_SECRET  # must never leak into any report/sidecar


class TestMonthRange(unittest.TestCase):
    def test_single_month(self):
        self.assertEqual(historical.month_range("2023-06", "2023-06"), [(2023, 6)])

    def test_spans_year_boundary(self):
        self.assertEqual(
            historical.month_range("2023-11", "2024-02"),
            [(2023, 11), (2023, 12), (2024, 1), (2024, 2)],
        )

    def test_the_actual_phase4_request(self):
        months = historical.month_range("2023-01", "2024-12")
        self.assertEqual(len(months), 24)
        self.assertEqual(months[0], (2023, 1))
        self.assertEqual(months[-1], (2024, 12))

    def test_end_before_start_raises(self):
        with self.assertRaises(ValueError):
            historical.month_range("2024-01", "2023-01")

    def test_scales_to_a_future_wider_range_without_code_changes(self):
        months = historical.month_range("2015-01", "2026-12")
        self.assertEqual(len(months), 12 * 12)


class TestEra5Discovery(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_missing_month_is_missing(self):
        status = historical.classify_era5_month(2023, 1, self.raw_dir)
        self.assertEqual(status["status"], "missing")

    def test_valid_existing_file_is_valid_and_skipped(self):
        path = self.raw_dir / era5.raw_filename(2023, 1)
        _write_valid_month_bytes(str(path), {"year": "2023", "month": "01"})
        status = historical.classify_era5_month(2023, 1, self.raw_dir)
        self.assertEqual(status["status"], "valid")

    def test_content_mismatched_file_is_invalid_not_trusted_by_filename(self):
        # Filename says January; content says February. Must be caught,
        # not trusted just because the filename matches the convention.
        path = self.raw_dir / era5.raw_filename(2023, 1)
        _write_valid_month_bytes(str(path), {"year": "2023", "month": "02"})
        status = historical.classify_era5_month(2023, 1, self.raw_dir)
        self.assertEqual(status["status"], "invalid")


class TestDownloadAndValidateEra5Month(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_successful_download(self):
        client = FakeCdsClient()
        result = historical.download_and_validate_era5_month(2023, 1, self.raw_dir, client, sleep_fn=lambda s: None)
        self.assertEqual(result["status"], "downloaded")
        final_path = self.raw_dir / era5.raw_filename(2023, 1)
        self.assertTrue(final_path.exists())
        # No leftover temp/partial files.
        self.assertEqual(list(self.raw_dir.glob(".tmp_*")), [])

    def test_sidecar_written_with_real_request_id_no_invented_fields(self):
        client = FakeCdsClient()
        result = historical.download_and_validate_era5_month(2023, 3, self.raw_dir, client, sleep_fn=lambda s: None)
        sidecar = Path(result["path"]).with_suffix(".json")
        self.assertTrue(sidecar.exists())
        meta = json.loads(sidecar.read_text())
        self.assertEqual(meta["project_metadata"]["cds_request_id"], "fake-request-1")
        self.assertIn("cds_request", meta["project_metadata"])

    def test_transient_failure_then_success_is_retried(self):
        client = FakeCdsClient(fail_first_n=1)
        result = historical.download_and_validate_era5_month(
            2023, 1, self.raw_dir, client, max_retries=3, retry_backoff_seconds=0, sleep_fn=lambda s: None,
        )
        self.assertEqual(result["status"], "downloaded")
        self.assertEqual(client.client.calls, 2)  # first failed, second succeeded

    def test_exhausted_retries_reports_failed_not_infinite(self):
        client = FakeCdsClient(fail_first_n=99)
        result = historical.download_and_validate_era5_month(
            2023, 1, self.raw_dir, client, max_retries=3, retry_backoff_seconds=0, sleep_fn=lambda s: None,
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(client.client.calls, 3)  # bounded, not infinite
        self.assertFalse((self.raw_dir / era5.raw_filename(2023, 1)).exists())

    def test_content_mismatch_is_reported_invalid_not_installed(self):
        client = FakeCdsClient(write_fn=_write_invalid_month_bytes)
        result = historical.download_and_validate_era5_month(
            2023, 1, self.raw_dir, client, max_retries=1, retry_backoff_seconds=0, sleep_fn=lambda s: None,
        )
        self.assertEqual(result["status"], "invalid")
        self.assertFalse((self.raw_dir / era5.raw_filename(2023, 1)).exists())
        self.assertEqual(list(self.raw_dir.glob(".tmp_*")), [])  # cleaned up, not left behind

    def test_does_not_overwrite_a_previously_valid_file_with_a_bad_retry(self):
        final_path = self.raw_dir / era5.raw_filename(2023, 1)
        _write_valid_month_bytes(str(final_path), {"year": "2023", "month": "01"})
        original_bytes = final_path.read_bytes()

        client = FakeCdsClient(write_fn=_write_invalid_month_bytes)
        result = historical.download_and_validate_era5_month(
            2023, 1, self.raw_dir, client, max_retries=1, retry_backoff_seconds=0, sleep_fn=lambda s: None,
        )
        self.assertEqual(result["status"], "invalid")
        self.assertEqual(final_path.read_bytes(), original_bytes)  # untouched


class TestRunEra5LandHistoricalConcurrency(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_concurrent_downloads_write_distinct_correct_files_no_collision(self):
        client = FakeCdsClient()
        report = historical.run_era5_land_historical(
            "2023-01", "2023-04", raw_dir=self.raw_dir, client=client, concurrency=3,
        )
        self.assertEqual(sorted(report["downloaded"]), ["2023-01", "2023-02", "2023-03", "2023-04"])
        for month in (1, 2, 3, 4):
            path = self.raw_dir / era5.raw_filename(2023, month)
            self.assertTrue(path.exists())
            ds = xr.open_dataset(path)
            try:
                self.assertTrue((pd.DatetimeIndex(ds["valid_time"].values).month == month).all())
            finally:
                ds.close()
        self.assertEqual(list(self.raw_dir.glob(".tmp_*")), [])

    def test_pre_existing_valid_months_are_skipped_not_redownloaded(self):
        existing = self.raw_dir / era5.raw_filename(2023, 1)
        _write_valid_month_bytes(str(existing), {"year": "2023", "month": "01"})
        original_mtime = existing.stat().st_mtime_ns

        client = FakeCdsClient()
        report = historical.run_era5_land_historical(
            "2023-01", "2023-02", raw_dir=self.raw_dir, client=client, concurrency=2,
        )
        self.assertEqual(report["already_valid"], ["2023-01"])
        self.assertEqual(report["downloaded"], ["2023-02"])
        self.assertEqual(existing.stat().st_mtime_ns, original_mtime)  # byte-for-byte untouched
        self.assertEqual(client.client.calls, 1)  # only the missing month was requested

    def test_resumable_after_partial_run(self):
        # Simulates "stopped after 2023-01..2023-02, resume and get the rest."
        for month in (1, 2):
            path = self.raw_dir / era5.raw_filename(2023, month)
            _write_valid_month_bytes(str(path), {"year": "2023", "month": f"{month:02d}"})

        client = FakeCdsClient()
        report = historical.run_era5_land_historical(
            "2023-01", "2023-04", raw_dir=self.raw_dir, client=client, concurrency=2,
        )
        self.assertEqual(sorted(report["already_valid"]), ["2023-01", "2023-02"])
        self.assertEqual(sorted(report["downloaded"]), ["2023-03", "2023-04"])
        for month in (1, 2, 3, 4):
            self.assertTrue((self.raw_dir / era5.raw_filename(2023, month)).exists())

    def test_concurrency_env_var_default(self):
        with patch.dict("os.environ", {"CDS_CONCURRENCY": "2"}):
            client = FakeCdsClient()
            report = historical.run_era5_land_historical("2023-01", "2023-01", raw_dir=self.raw_dir, client=client)
            self.assertEqual(report["concurrency"], 2)

    def test_one_failure_does_not_prevent_other_months_from_succeeding(self):
        def flaky_write(target, request):
            if request["month"] == "02":
                raise RuntimeError("simulated permanent failure for February only")
            _write_valid_month_bytes(target, request)

        client = FakeCdsClient(write_fn=flaky_write)
        report = historical.run_era5_land_historical(
            "2023-01", "2023-03", raw_dir=self.raw_dir, client=client, concurrency=3,
            max_retries=1, retry_backoff_seconds=0,
        )
        self.assertEqual(sorted(report["downloaded"]), ["2023-01", "2023-03"])
        self.assertIn("2023-02", report["failed"])


class TestNoCredentialLeakage(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_secret_never_appears_in_report_or_sidecar(self):
        client = FakeCdsClient()
        report = historical.run_era5_land_historical("2023-01", "2023-01", raw_dir=self.raw_dir, client=client)
        self.assertNotIn(FAKE_SECRET, json.dumps(report))

        sidecar = (self.raw_dir / era5.raw_filename(2023, 1)).with_suffix(".json")
        self.assertNotIn(FAKE_SECRET, sidecar.read_text())

    def test_check_cds_authentication_never_returns_the_key(self):
        client = FakeCdsClient()
        client.client.check_authentication = lambda: {"email": "someone@example.com"}
        result = historical.check_cds_authentication(client=client)
        self.assertNotIn(FAKE_SECRET, json.dumps(result))


class TestImdAcquisition(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.raw_dir = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def _fake_download_year_factory(self, module, valid=True, wrong_year=None):
        def fake_download_year(year, target_path):
            content_year = wrong_year if wrong_year is not None else year
            if module is imd_rain:
                self._write_valid_rainfall_year(str(target_path), content_year)
            else:
                self._write_valid_maxt_year(str(target_path), content_year)
            return {"url": module.FORM_URL, "http_status": 200, "content_disposition": "attachment", "content_type": "application/octet-stream", "bytes_downloaded": target_path.stat().st_size}
        return fake_download_year

    def _write_valid_rainfall_year(self, target, year):
        n_days = 366 if calendar.isleap(year) else 365
        times = pd.date_range(f"{year}-01-01", periods=n_days, freq="D")
        values = np.full((n_days, 1, 1), 5.0, dtype="float32")
        ds = xr.Dataset(
            {"RAINFALL": (["TIME", "LATITUDE", "LONGITUDE"], values, {"units": "mm", "missing_value": -999.0})},
            coords={"TIME": times, "LATITUDE": [19.0], "LONGITUDE": [72.875]},
        )
        ds.to_netcdf(target, encoding={"RAINFALL": {"_FillValue": -999.0}})

    def _write_valid_maxt_year(self, target, year):
        n_days = 366 if calendar.isleap(year) else 365
        arr = np.full((n_days, imd_maxt.N_LAT, imd_maxt.N_LON), 25.0, dtype="<f4")
        arr.tofile(target)

    def test_download_and_validate_imd_year_success(self):
        with patch.object(imd_rain, "download_year", side_effect=self._fake_download_year_factory(imd_rain)):
            result = historical.download_and_validate_imd_year("imd_rainfall", 2023, self.raw_dir, sleep_fn=lambda s: None)
        self.assertEqual(result["status"], "downloaded")
        self.assertTrue((self.raw_dir / imd_rain.raw_filename(2023)).exists())

    def test_download_failure_is_bounded_and_reported(self):
        def always_fails(year, target_path):
            raise TimeoutError("simulated network timeout")

        with patch.object(imd_rain, "download_year", side_effect=always_fails):
            result = historical.download_and_validate_imd_year(
                "imd_rainfall", 2023, self.raw_dir, max_retries=2, retry_backoff_seconds=0, sleep_fn=lambda s: None,
            )
        self.assertEqual(result["status"], "failed")

    def test_wrong_year_content_is_invalid_not_installed(self):
        fake = self._fake_download_year_factory(imd_rain, wrong_year=2022)
        with patch.object(imd_rain, "download_year", side_effect=fake):
            result = historical.download_and_validate_imd_year(
                "imd_rainfall", 2023, self.raw_dir, max_retries=1, retry_backoff_seconds=0, sleep_fn=lambda s: None,
            )
        self.assertEqual(result["status"], "invalid")
        self.assertFalse((self.raw_dir / imd_rain.raw_filename(2023)).exists())

    def test_run_imd_historical_skips_existing_valid_year(self):
        existing = self.raw_dir / imd_rain.raw_filename(2024)
        self._write_valid_rainfall_year(str(existing), 2024)
        maxt_existing = self.raw_dir / imd_maxt.raw_filename(2024)
        self._write_valid_maxt_year(str(maxt_existing), 2024)

        fake_rain = self._fake_download_year_factory(imd_rain)
        fake_maxt = self._fake_download_year_factory(imd_maxt)
        with patch.object(imd_rain, "download_year", side_effect=fake_rain) as m_rain, \
             patch.object(imd_maxt, "download_year", side_effect=fake_maxt) as m_maxt:
            report = historical.run_imd_historical([2023, 2024], raw_dir=self.raw_dir)

        self.assertEqual(report["imd_rainfall"]["2024"]["status"], "valid")
        self.assertEqual(report["imd_rainfall"]["2024"]["action"], "skip")
        self.assertEqual(report["imd_rainfall"]["2023"]["status"], "downloaded")
        # Only the missing year triggered an actual download call.
        self.assertEqual(m_rain.call_count, 1)
        self.assertEqual(m_maxt.call_count, 1)


if __name__ == "__main__":
    unittest.main()
