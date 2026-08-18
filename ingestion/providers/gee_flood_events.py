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
import importlib.util
import json
import os
from pathlib import Path

# Greater Mumbai AOI bbox, from data/processed/study_area/greater_mumbai_boundary.geojson
# (EPSG:4326): [72.7732, 18.8922, 72.9817, 19.2695]
MUMBAI_BBOX = [72.7732, 18.8922, 72.9817, 19.2695]

GFD_ASSET_ID = "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1"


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

    import ee  # deferred: only importable once check_access confirms install

    auth_env_var = cfg.get("auth_env_var", "GEE_SERVICE_ACCOUNT_KEY")
    key_path = os.environ[auth_env_var]
    key_info = json.loads(Path(key_path).read_text())
    service_account = key_info["client_email"]
    project_id = key_info.get("project_id")
    credentials = ee.ServiceAccountCredentials(service_account, key_path)
    ee.Initialize(credentials, project=project_id)

    aoi = ee.Geometry.Rectangle(MUMBAI_BBOX)
    collection = ee.ImageCollection(GFD_ASSET_ID).filterBounds(aoi)
    count = collection.size().getInfo()

    return {
        "status": "verified",
        "mumbai_events": count,
        "details": f"{count} GFD events intersect the Greater Mumbai AOI bbox.",
    }
