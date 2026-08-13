"""SRTM GL1 (30m) DEM for Greater Mumbai via the OpenTopography API.

Endpoint verified live (returns HTTP 401 without a key, confirming it's a
real, reachable, auth-gated resource). Requires a free self-service API
key — see docs/DATA_SOURCES.md.
"""
import os
import urllib.parse
import urllib.request
from pathlib import Path

from ingestion.exceptions import SourceUnreachableError
from ingestion.validation import validate_tiff_signature


def acquire(cfg: dict, raw_dir: Path) -> dict:
    auth_env_var = cfg.get("auth_env_var")
    api_key = os.environ.get(auth_env_var) if auth_env_var else None
    if not api_key:
        return {
            "status": "blocked",
            "local_path": None,
            "details": (
                f"AUTH_REQUIRED: set {auth_env_var} in .env. Free self-service key: "
                "https://portal.opentopography.org/myopentopo"
            ),
        }

    req = cfg["request"]
    params = dict(req.get("params", {}))
    params["API_Key"] = api_key
    url = req["base_url"] + "?" + urllib.parse.urlencode(params)

    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            body = resp.read()
    except Exception as exc:
        raise SourceUnreachableError(f"Could not reach OpenTopography: {exc}") from exc

    validate_tiff_signature(body[:16])

    out_dir = raw_dir / cfg["output"]["raw_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg["output"]["filename"]
    with open(out_path, "wb") as f:
        f.write(body)

    return {
        "status": "acquired",
        "local_path": out_path,
        "crs": "EPSG:4326",
        "details": "SRTM GL1 30m DEM clipped to Greater Mumbai bounding box",
    }
