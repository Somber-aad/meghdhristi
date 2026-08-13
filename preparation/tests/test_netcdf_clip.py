import unittest

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

from preparation.netcdf_clip import aoi_weighted_mean, cell_overlap_weights, cell_validity


def _make_grid_da(lat_values, lon_values, time_periods, values):
    """values: array shaped (time, lat, lon)."""
    times = pd.date_range("2024-01-01", periods=time_periods, freq="h")
    return xr.DataArray(
        values, dims=["valid_time", "latitude", "longitude"],
        coords={"valid_time": times, "latitude": lat_values, "longitude": lon_values},
        name="test_var",
    )


class TestCellOverlapWeights(unittest.TestCase):
    def test_boundary_matching_full_cell_footprint_has_weight_one(self):
        # Cell at (lat=0, lon=0), resolution 1.0 -> footprint [-0.5, 0.5]^2.
        boundary = box(-0.5, -0.5, 0.5, 0.5)
        weights = cell_overlap_weights([0.0], [0.0], boundary, lat_res=1.0, lon_res=1.0)
        self.assertEqual(list(weights.keys()), [(0.0, 0.0)])
        self.assertAlmostEqual(weights[(0.0, 0.0)], 1.0, places=9)

    def test_weight_is_fraction_of_cell_covered_by_boundary(self):
        # A small boundary fully inside one cell has weight = (boundary
        # area / cell area), not 1.0 — the weight expresses how much of
        # THIS cell the AOI covers, which is what makes relative weights
        # across differently-covered cells meaningful.
        boundary = box(-0.2, -0.2, 0.2, 0.2)  # area 0.16, cell area 1.0
        weights = cell_overlap_weights([0.0], [0.0], boundary, lat_res=1.0, lon_res=1.0)
        self.assertAlmostEqual(weights[(0.0, 0.0)], 0.16, places=9)

    def test_no_overlap_returns_empty(self):
        boundary = box(10.0, 10.0, 10.5, 10.5)
        weights = cell_overlap_weights([0.0], [0.0], boundary, lat_res=1.0, lon_res=1.0)
        self.assertEqual(weights, {})

    def test_partial_overlap_across_two_cells(self):
        # Boundary straddles the cells at lon=0 and lon=1 (each spans 1deg).
        boundary = box(-0.2, -0.2, 0.7, 0.2)
        weights = cell_overlap_weights([0.0], [0.0, 1.0], boundary, lat_res=1.0, lon_res=1.0)
        self.assertEqual(set(weights.keys()), {(0.0, 0.0), (0.0, 1.0)})
        self.assertGreater(weights[(0.0, 0.0)], weights[(0.0, 1.0)])


class TestAoiWeightedMean(unittest.TestCase):
    def test_single_full_weight_cell_returns_its_own_values(self):
        values = np.arange(5.0).reshape(5, 1, 1)
        da = _make_grid_da([0.0], [0.0], 5, values)
        result = aoi_weighted_mean(da, {(0.0, 0.0): 1.0})
        np.testing.assert_allclose(result.to_numpy(), values.flatten())

    def test_two_cells_weighted_average(self):
        values = np.stack([np.full((1, 1), 10.0), np.full((1, 1), 20.0)], axis=1).reshape(1, 1, 2)
        # cell (lat=0,lon=0) = 10.0, cell (lat=0,lon=1) = 20.0, weights 0.5/0.5
        da = _make_grid_da([0.0], [0.0, 1.0], 1, values)
        result = aoi_weighted_mean(da, {(0.0, 0.0): 0.5, (0.0, 1.0): 0.5})
        self.assertAlmostEqual(result.iloc[0], 15.0, places=9)

    def test_missing_cell_excluded_and_renormalized(self):
        n_time = 4
        cell_a = np.full(n_time, 10.0)
        cell_b = np.full(n_time, np.nan)  # permanently missing, e.g. ocean-masked
        values = np.stack([cell_a, cell_b], axis=1).reshape(n_time, 1, 2)
        da = _make_grid_da([0.0], [0.0, 1.0], n_time, values)
        # Even with a much larger nominal weight on the missing cell, the
        # result must equal the one valid cell's values exactly.
        result = aoi_weighted_mean(da, {(0.0, 0.0): 0.1, (0.0, 1.0): 0.9})
        np.testing.assert_allclose(result.to_numpy(), cell_a)

    def test_timestep_with_no_valid_cell_raises(self):
        cell_a = np.array([10.0, np.nan])
        cell_b = np.array([20.0, np.nan])
        values = np.stack([cell_a, cell_b], axis=1).reshape(2, 1, 2)
        da = _make_grid_da([0.0], [0.0, 1.0], 2, values)
        with self.assertRaises(ValueError):
            aoi_weighted_mean(da, {(0.0, 0.0): 0.5, (0.0, 1.0): 0.5})

    def test_empty_weights_raises(self):
        da = _make_grid_da([0.0], [0.0], 1, np.zeros((1, 1, 1)))
        with self.assertRaises(ValueError):
            aoi_weighted_mean(da, {})


class TestCellValidity(unittest.TestCase):
    def test_fully_valid_and_fully_missing_cells(self):
        cell_a = np.full(3, 1.0)
        cell_b = np.full(3, np.nan)
        values = np.stack([cell_a, cell_b], axis=1).reshape(3, 1, 2)
        da = _make_grid_da([0.0], [0.0, 1.0], 3, values)
        result = cell_validity(da, {(0.0, 0.0): 1.0, (0.0, 1.0): 1.0})
        self.assertEqual(result[(0.0, 0.0)], 1.0)
        self.assertEqual(result[(0.0, 1.0)], 0.0)

    def test_partially_valid_cell(self):
        cell_a = np.array([1.0, np.nan, 1.0, 1.0])
        values = cell_a.reshape(4, 1, 1)
        da = _make_grid_da([0.0], [0.0], 4, values)
        result = cell_validity(da, {(0.0, 0.0): 1.0})
        self.assertAlmostEqual(result[(0.0, 0.0)], 0.75, places=9)


if __name__ == "__main__":
    unittest.main()
