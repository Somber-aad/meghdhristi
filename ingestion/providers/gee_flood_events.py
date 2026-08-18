"""Global Flood Database (Cloud to Street/DFO) via Google Earth Engine.

This is a verification provider, not (yet) a download/acquisition path —
`verify_mumbai_coverage()` runs a real, small Earth Engine query (event
count over the Greater Mumbai AOI, Feb 2000-Dec 2018) and nothing else;
it never fabricates a count and is never run against a mocked/synthetic
Earth Engine client.

Access is controlled by two independent checks in `check_access()`, kept
separate so a future fix to one is never mistaken for fixing both:
  1. Whether the `earthengine-api` package is installed.
  2. Whether `GEE_SERVICE_ACCOUNT_KEY` (env var) points to a real service-
     account JSON key file. The key is read only for its `client_email`
     and `project_id` fields (both non-secret identifiers needed by
     `ee.ServiceAccountCredentials`/`ee.Initialize`) — the private key
     material is handed to the `ee` library directly from the file path
     and is never logged, printed, copied into the repo, or returned by
     any function here.

Verified live 2026-08-18 with a real user-supplied service account key:
`check_access()` returned "ready" and `verify_mumbai_coverage()` found
20 GFD events intersecting the Greater Mumbai AOI bbox. Without a key
configured (`GEE_SERVICE_ACCOUNT_KEY` unset — the default in most
environments, including CI), `check_access()` correctly reports blocked;
the interactive `ee.Authenticate()` OAuth alternative needs a browser and
an approved Google account, so it cannot run in a non-interactive
session. `earthengine-api` is installable from PyPI but is not yet added
to any project requirements file — a separate, still-open decision.
"""
import datetime
import importlib.util
import json
import os
from pathlib import Path

# Greater Mumbai AOI bbox, from data/processed/study_area/greater_mumbai_boundary.geojson
# (EPSG:4326): [72.7732, 18.8922, 72.9817, 19.2695]
MUMBAI_BBOX = [72.7732, 18.8922, 72.9817, 19.2695]

# Real dissolved Greater Mumbai AOI polygon (not the bbox above) — the
# actual Phase 2 study-area output, MultiPolygon, 475.23 km^2, EPSG:4326.
MUMBAI_AOI_GEOJSON_PATH = Path("data/processed/study_area/greater_mumbai_boundary.geojson")

GFD_ASSET_ID = "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"

# GFD native resolution — used to convert flooded-pixel counts to area.
# Never re-derived from the image projection to avoid silently masking a
# reprojection bug; if a query needs the true per-pixel area it should use
# ee.Image.pixelArea() instead (not done here — flooded-pixel counts are
# reported at the documented native 250m grid).
GFD_PIXEL_SIDE_M = 250


def _earthengine_installed() -> bool:
    return importlib.util.find_spec("ee") is not None


def check_access(cfg: dict) -> dict:
    """Report, without downloading anything, whether GEE access is usable.

    Does not raise — returns a status dict so callers (and tests) can
    inspect the specific reason rather than catching an exception.
    """
    if not _earthengine_installed():
        return {
            "status": "blocked",
            "reason": "PACKAGE_NOT_INSTALLED",
            "details": "earthengine-api is not installed in this environment.",
        }

    auth_env_var = cfg.get("auth_env_var", "GEE_SERVICE_ACCOUNT_KEY")
    key_path = os.environ.get(auth_env_var)
    if not key_path:
        return {
            "status": "blocked",
            "reason": "AUTH_REQUIRED",
            "details": (
                f"{auth_env_var} is not set. Requires either a service-account "
                "JSON key (non-interactive, scriptable) or interactive "
                "ee.Authenticate() OAuth (requires a browser + a Google "
                "account with Earth Engine access approved — cannot run "
                "in a non-interactive session)."
            ),
        }

    if not Path(key_path).is_file():
        return {
            "status": "blocked",
            "reason": "AUTH_KEY_MISSING",
            "details": f"{auth_env_var} points to {key_path}, which does not exist.",
        }

    return {"status": "ready", "reason": None, "details": None}


def _initialize(cfg: dict):
    """Shared Earth Engine auth. Only called after check_access() == "ready".

    Reads the service-account key file only for client_email/project_id
    (non-secret identifiers) — the private key material goes straight from
    the file path into ee.ServiceAccountCredentials and is never returned,
    logged, or copied elsewhere.
    """
    import ee

    auth_env_var = cfg.get("auth_env_var", "GEE_SERVICE_ACCOUNT_KEY")
    key_path = os.environ[auth_env_var]
    key_info = json.loads(Path(key_path).read_text())
    credentials = ee.ServiceAccountCredentials(key_info["client_email"], key_path)
    ee.Initialize(credentials, project=key_info.get("project_id"))
    return ee


def _load_mumbai_polygon(ee):
    """The real dissolved Greater Mumbai AOI polygon, not its bbox."""
    geojson = json.loads(MUMBAI_AOI_GEOJSON_PATH.read_text())
    geometry = geojson["features"][0]["geometry"]
    return ee.Geometry(geometry)


def verify_mumbai_coverage(cfg: dict) -> dict:
    """Run a small, real Earth Engine query: how many GFD events intersect
    the Greater Mumbai AOI. Does NOT download imagery — count only.

    Only called when check_access() reports "ready". Never mocks Earth
    Engine or fabricates a count.
    """
    access = check_access(cfg)
    if access["status"] != "ready":
        return {
            "status": "blocked",
            "mumbai_events": None,
            "details": access["details"],
        }

    ee = _initialize(cfg)

    aoi = ee.Geometry.Rectangle(MUMBAI_BBOX)
    collection = ee.ImageCollection(GFD_ASSET_ID).filterBounds(aoi)
    count = collection.size().getInfo()

    return {
        "status": "verified",
        "mumbai_events": count,
        "details": f"{count} GFD events intersect the Greater Mumbai AOI bbox.",
    }


def _epoch_ms_to_iso_date(epoch_ms) -> str:
    return datetime.datetime.utcfromtimestamp(epoch_ms / 1000).strftime("%Y-%m-%d")


def validate_events_against_mumbai_polygon(cfg: dict) -> dict:
    """Per-event validation against the real Mumbai AOI polygon (not the
    bbox `verify_mumbai_coverage()` used).

    For every GFD event whose footprint reaches the AOI bbox, this:
      - clips the "flooded" band to the actual AOI polygon (not the bbox),
      - excludes cloud/no-observation pixels using the band's own
        "clear_views" count (a pixel with clear_views == 0 was never
        actually observed clear during the event window, so it cannot be
        called flooded OR dry — it is excluded, not assumed dry),
      - counts flooded pixels and clear (non-cloud-masked) pixels inside
        the polygon via a real reduceRegion at the native 250m scale,
      - reports the event's real date range and DFO/GFD metadata.

    Never fabricates a count — every number here is a real Earth Engine
    server-side computation. Does not download imagery; only aggregate
    pixel counts/areas are pulled back via getInfo().
    """
    access = check_access(cfg)
    if access["status"] != "ready":
        return {"status": "blocked", "details": access["details"], "events": []}

    ee = _initialize(cfg)
    aoi_polygon = _load_mumbai_polygon(ee)
    aoi_bbox = ee.Geometry.Rectangle(MUMBAI_BBOX)

    collection = ee.ImageCollection(GFD_ASSET_ID).filterBounds(aoi_bbox)
    n = collection.size().getInfo()
    image_list = collection.toList(n)

    events = []
    for i in range(n):
        image = ee.Image(image_list.get(i))
        props = image.getInfo()["properties"]

        clear_mask = image.select("clear_views").gt(0)
        flooded = image.select("flooded").updateMask(clear_mask)

        stats = flooded.reduceRegion(
            reducer=ee.Reducer.sum().combine(ee.Reducer.count(), sharedInputs=True),
            geometry=aoi_polygon,
            scale=GFD_PIXEL_SIDE_M,
            maxPixels=1e9,
        ).getInfo()

        flooded_pixel_count = int(stats.get("flooded_sum") or 0)
        clear_pixel_count = int(stats.get("flooded_count") or 0)
        area_km2 = round(flooded_pixel_count * (GFD_PIXEL_SIDE_M ** 2) / 1_000_000, 4)

        intersects_polygon = clear_pixel_count > 0 or flooded_pixel_count > 0
        # clear_pixel_count == 0 covers both "no data at all over the AOI
        # polygon" (true non-intersection despite passing the looser bbox
        # filter) and "data present but fully cloud/no-observation masked"
        # — distinguished below via a second, unmasked count.
        if clear_pixel_count == 0:
            raw_count = flooded.unmask(0).select("flooded").reduceRegion(
                reducer=ee.Reducer.count(), geometry=aoi_polygon,
                scale=GFD_PIXEL_SIDE_M, maxPixels=1e9,
            ).getInfo()
            has_any_footprint = int(raw_count.get("flooded") or 0) > 0
            intersects_polygon = has_any_footprint

        if not intersects_polygon:
            usable_label = False
            reason = "NO_POLYGON_INTERSECTION: event footprint does not reach the Greater Mumbai AOI polygon (only its bbox)"
        elif clear_pixel_count == 0:
            usable_label = False
            reason = "FULLY_CLOUD_MASKED: AOI polygon is covered by the event footprint but every pixel has clear_views == 0 (no valid observation during the event window)"
        elif flooded_pixel_count == 0:
            usable_label = False
            reason = "ZERO_FLOODED_PIXELS: real, non-cloud-masked observations exist over the AOI, but none were classified as flooded"
        else:
            usable_label = True
            reason = None

        events.append({
            "event_id": props.get("id"),
            "gfd_index": props.get("system:index"),
            "event_date_start": _epoch_ms_to_iso_date(props["system:time_start"]),
            "event_date_end": _epoch_ms_to_iso_date(props["system:time_end"]),
            "dfo_main_cause": props.get("dfo_main_cause"),
            "dfo_severity": props.get("dfo_severity"),
            "dfo_country": props.get("dfo_country"),
            "intersects_mumbai_polygon": intersects_polygon,
            "clear_pixel_count": clear_pixel_count,
            "flooded_pixel_count": flooded_pixel_count,
            "flooded_area_km2": area_km2,
            "usable_label": usable_label,
            "reason_if_unusable": reason,
        })

    return {
        "status": "validated",
        "asset_id": GFD_ASSET_ID,
        "native_resolution_m": GFD_PIXEL_SIDE_M,
        "aoi_source": str(MUMBAI_AOI_GEOJSON_PATH),
        "candidate_event_count": n,
        "events": events,
    }
