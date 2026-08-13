"""Clip/aggregate a NetCDF climate cube to the Greater Mumbai AOI.

Unlike preparation/raster_clip.py (rasterio-based, for single/multi-band
GeoTIFF rasters), a reanalysis product like ERA5-Land arrives as a
regular lat/lon NetCDF cube with a time dimension, read via xarray. At
ERA5-Land's native ~0.1deg (~11km) grid, the Greater Mumbai AOI (475
km^2, ~22km across) is small relative to a single grid cell, so
"clipping" here means: identify which native grid cells actually
overlap the AOI polygon (by cell-footprint intersection, not by
inventing a finer grid), weight each by its fractional overlap area,
and reduce to a single AOI-representative series per timestep. This
preserves the source grid — no new ML grid is created or assumed.
"""
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box


def cell_overlap_weights(lats, lons, boundary_polygon, lat_res: float, lon_res: float) -> dict:
    """Fractional overlap area of each (lat, lon) native grid cell's
    footprint (a box centered on the point, sized by the grid spacing)
    with `boundary_polygon`. Cells with zero overlap are omitted from
    the result.
    """
    weights = {}
    for lat in lats:
        for lon in lons:
            cell = box(lon - lon_res / 2, lat - lat_res / 2, lon + lon_res / 2, lat + lat_res / 2)
            overlap = cell.intersection(boundary_polygon).area
            if overlap > 0:
                weights[(float(lat), float(lon))] = overlap / cell.area
    return weights


def aoi_weighted_mean(da: xr.DataArray, weights: dict, lat_name: str = "latitude", lon_name: str = "longitude") -> pd.Series:
    """Overlap-weighted mean of `da` over the cells in `weights`, per
    timestep. Cells that are NaN at a given timestep (e.g. ERA5-Land's
    static land-sea mask marking an ocean point as missing) are
    excluded from that timestep's weighted mean and the remaining
    weights renormalized, rather than treated as zero-valued.
    """
    if not weights:
        raise ValueError("no grid cells overlap the boundary polygon")

    time_dims = [d for d in da.dims if d not in (lat_name, lon_name)]
    if len(time_dims) != 1:
        raise ValueError(f"expected exactly one non-spatial dimension, got {da.dims}")
    time_dim = time_dims[0]

    cell_values, cell_weights = [], []
    for (lat, lon), w in weights.items():
        cell_values.append(da.sel({lat_name: lat, lon_name: lon}).values)
        cell_weights.append(w)
    stacked = np.stack(cell_values, axis=0)             # (n_cells, n_time)
    w_arr = np.asarray(cell_weights).reshape(-1, 1)      # (n_cells, 1)

    valid = ~np.isnan(stacked)
    if not valid.any(axis=0).all():
        raise ValueError("at least one timestep has no valid (non-missing) grid cell within the boundary")

    masked_weights = np.where(valid, w_arr, 0.0)
    weight_sums = masked_weights.sum(axis=0)
    if np.any(weight_sums == 0):
        raise ValueError("a timestep has zero total weight after excluding missing cells")

    filled_values = np.where(valid, stacked, 0.0)
    weighted = (filled_values * masked_weights).sum(axis=0) / weight_sums
    return pd.Series(weighted, index=pd.DatetimeIndex(da[time_dim].values), name=da.name)


def cell_validity(da: xr.DataArray, weights: dict, lat_name: str = "latitude", lon_name: str = "longitude") -> dict:
    """For each cell in `weights`, the fraction of timesteps where it
    has a non-missing value — for provenance reporting alongside
    `aoi_weighted_mean`'s per-timestep exclusion of missing cells (e.g.
    a cell permanently masked out by a static land-sea mask reports
    0.0; a fully populated land cell reports 1.0).
    """
    result = {}
    for (lat, lon) in weights:
        values = da.sel({lat_name: lat, lon_name: lon}).values
        result[(lat, lon)] = float((~np.isnan(values)).mean())
    return result
