"""Greater Mumbai study-area boundary preparation.

Loads the raw OSM district polygons (Phase 1 output), validates
geometries, and dissolves them into a single AOI polygon. This becomes
the canonical clip mask for every other dataset once it exists locally.
"""
import geopandas as gpd
from shapely.validation import explain_validity


def load_boundary(path) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        # GeoJSON spec (RFC 7946) mandates WGS84 lon/lat when no CRS is given.
        gdf = gdf.set_crs("EPSG:4326")
    return gdf


def validate_geometries(gdf: gpd.GeoDataFrame) -> dict:
    invalid = {}
    for idx, geom in zip(gdf.index, gdf.geometry):
        if geom is None or geom.is_empty:
            invalid[idx] = "empty or missing geometry"
        elif not geom.is_valid:
            invalid[idx] = explain_validity(geom)
    return invalid


def dissolve_boundary(gdf: gpd.GeoDataFrame, name: str = "Greater Mumbai (approx.)") -> gpd.GeoDataFrame:
    unioned = gdf.union_all()
    return gpd.GeoDataFrame({"name": [name]}, geometry=[unioned], crs=gdf.crs)


def bounding_box(gdf: gpd.GeoDataFrame) -> tuple:
    return tuple(gdf.total_bounds)  # (minx, miny, maxx, maxy)


def area_km2(gdf: gpd.GeoDataFrame, metric_crs: str = "EPSG:32643") -> float:
    """EPSG:32643 = WGS 84 / UTM zone 43N, the correct metric CRS for Mumbai (~72.8E)."""
    return float(gdf.to_crs(metric_crs).area.sum() / 1e6)
