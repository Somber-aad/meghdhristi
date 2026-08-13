"""Clip a LOCAL raster to the Greater Mumbai boundary.

Operates on local files only. Remote windowed reads (GDAL /vsicurl/) were
evaluated in Phase 2 against WorldPop and found not to work: the server
advertises `Accept-Ranges: bytes` but returns HTTP 200 (full body) rather
than 206 (partial content) for an explicit Range request — confirmed with
both curl and rasterio's own probe, which refuses the connection with
"Range downloading not supported by this server". A full download is
required before this function can be used against that source. See
docs/DATA_SOURCES.md and docs/DECISIONS.md.
"""
import geopandas as gpd
import rasterio
from rasterio.mask import mask


def clip_raster(raster_path, boundary_gdf: gpd.GeoDataFrame, out_path):
    with rasterio.open(raster_path) as src:
        boundary_reprojected = boundary_gdf.to_crs(src.crs)
        out_image, out_transform = mask(src, boundary_reprojected.geometry, crop=True)
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
            }
        )

    with rasterio.open(out_path, "w", **out_meta) as dst:
        dst.write(out_image)

    return out_path
