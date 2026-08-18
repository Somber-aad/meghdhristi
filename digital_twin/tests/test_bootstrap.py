import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from digital_twin.models import APPROVED_VARIABLES, StateType
from digital_twin import bootstrap
from digital_twin.study_area import load_aoi_spatial_unit
from ml.exceptions import DataUnavailableError

FIXTURES = Path(__file__).parent / "fixtures"

# The three approved variables that currently have a real prepared
# ml/-dataset-contract time series on disk (see docs/CURRENT_STATE.md).
# Kept as a literal here (not imported from bootstrap.py) so this test
# also catches an accidental change to which variables are considered
# "has a timeseries" without needing to agree with the implementation.
VARIABLES_WITH_REAL_DATA = ("rainfall", "temperature", "humidity")
VARIABLES_STILL_BLOCKED = ("soil_moisture", "elevation_dem", "population", "flood_events_extent")


class TestBootstrapAgainstRealProjectData(unittest.TestCase):
    """Integration test: runs bootstrap against the REAL
    data/processed/timeseries files on disk (read-only) — the same real
    files backend/app/rainfall.py and ml/inference.py already serve
    from. Uses a synthetic AOI (so it doesn't depend on/mutate the real
    greater_mumbai_aoi spatial unit) but real variable-readiness data,
    which is the point: proving the CURRENT verified state is what gets
    recorded, not a hardcoded assumption.
    """

    def test_variables_with_real_prepared_data_become_available(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "twin.sqlite"
            fixture_path = FIXTURES / "synthetic_aoi.geojson"

            with patch(
                "digital_twin.bootstrap.load_aoi_spatial_unit",
                return_value=load_aoi_spatial_unit(fixture_path),
            ):
                state = bootstrap.run(db_path=db_path)

            self.assertEqual(state["spatial_unit"]["crs"], "EPSG:4326")
            self.assertIn("area_km2", state["variables"])
            self.assertEqual(state["variables"]["area_km2"]["state_type"], "derived")

            for variable in VARIABLES_WITH_REAL_DATA:
                self.assertIn(variable, state["variables"])
                row = state["variables"][variable]
                self.assertEqual(row["status"], "available", f"{variable} should be available given real prepared data")
                self.assertEqual(row["state_type"], "observed")
                self.assertIsNotNone(row["value"])
                self.assertIsNotNone(row["timestamp"])
                self.assertIsNotNone(row["source"])

            for variable in VARIABLES_STILL_BLOCKED:
                self.assertIn(variable, state["variables"])
                row = state["variables"][variable]
                self.assertEqual(row["status"], "pending", f"{variable} has no real data and must stay pending")
                self.assertIsNone(row["value"])

    def test_rerun_is_idempotent_and_keeps_latest_as_available(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "twin.sqlite"
            fixture_path = FIXTURES / "synthetic_aoi.geojson"

            with patch(
                "digital_twin.bootstrap.load_aoi_spatial_unit",
                return_value=load_aoi_spatial_unit(fixture_path),
            ):
                bootstrap.run(db_path=db_path)
                state = bootstrap.run(db_path=db_path)

            self.assertEqual(state["variables"]["rainfall"]["status"], "available")


class TestBootstrapHonestlyFallsBackToPendingWhenDataUnavailable(unittest.TestCase):
    """Synthetic/mocked-data test: forces `load_variable_timeseries` to
    fail so the pending fallback is verified in isolation, independent
    of whatever real files do or don't currently exist on disk.
    """

    def test_unavailable_timeseries_stays_pending_not_fabricated(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "twin.sqlite"
            fixture_path = FIXTURES / "synthetic_aoi.geojson"

            with patch(
                "digital_twin.bootstrap.load_aoi_spatial_unit",
                return_value=load_aoi_spatial_unit(fixture_path),
            ), patch(
                "digital_twin.bootstrap.load_variable_timeseries",
                side_effect=DataUnavailableError("synthetic: no data"),
            ):
                state = bootstrap.run(db_path=db_path)

            for variable in APPROVED_VARIABLES:
                self.assertEqual(state["variables"][variable]["status"], "pending")
                self.assertIsNone(state["variables"][variable]["value"])

    def test_empty_series_stays_pending_not_available(self):
        empty_series = pd.Series([], dtype="float64", index=pd.DatetimeIndex([]))
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "twin.sqlite"
            fixture_path = FIXTURES / "synthetic_aoi.geojson"

            with patch(
                "digital_twin.bootstrap.load_aoi_spatial_unit",
                return_value=load_aoi_spatial_unit(fixture_path),
            ), patch(
                "digital_twin.bootstrap.load_variable_timeseries",
                return_value=empty_series,
            ):
                state = bootstrap.run(db_path=db_path)

            self.assertEqual(state["variables"]["rainfall"]["status"], "pending")


class TestBootstrapNeverTouchesPredictedState(unittest.TestCase):
    """Regression test for the observed/predicted separation rule:
    bootstrap must only ever write state_type=observed (and the one
    derived area_km2 record) -- never predicted/hazard/risk.
    """

    def test_only_observed_and_derived_state_types_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            db_path = Path(d) / "twin.sqlite"
            fixture_path = FIXTURES / "synthetic_aoi.geojson"

            with patch(
                "digital_twin.bootstrap.load_aoi_spatial_unit",
                return_value=load_aoi_spatial_unit(fixture_path),
            ):
                state = bootstrap.run(db_path=db_path)

            state_types = {row["state_type"] for row in state["variables"].values()}
            self.assertLessEqual(state_types, {StateType.OBSERVED.value, StateType.DERIVED.value})
            self.assertNotIn(StateType.PREDICTED.value, state_types)


if __name__ == "__main__":
    unittest.main()
