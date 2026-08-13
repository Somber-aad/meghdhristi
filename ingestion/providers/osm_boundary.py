"""Greater Mumbai study-area boundary via OpenStreetMap/Nominatim.

Free, unauthenticated, verified-working (see docs/DATA_SOURCES.md). Merges
the configured district relations into one FeatureCollection.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

from ingestion.exceptions import SourceUnreachableError
from ingestion.validation import validate_geojson

USER_AGENT = "DinoCoders-ClimateDigitalTwin/0.1 (contact: sufyan@unitrestech.com)"


def acquire(cfg: dict, raw_dir: Path) -> dict:
    req = cfg["request"]
    params = dict(req.get("params", {}))
    params["osm_ids"] = ",".join(req["osm_ids"])
    url = req["base_url"] + "?" + urllib.parse.urlencode(params)

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            raw = resp.read()
    except Exception as exc:
        raise SourceUnreachableError(f"Could not reach {url}: {exc}") from exc

    results = json.loads(raw)
    if not results:
        raise SourceUnreachableError("Nominatim returned no results for configured osm_ids")

    features = []
    for r in results:
        geom = r.get("geojson")
        if not geom:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "name": r.get("display_name"),
                    "osm_id": r.get("osm_id"),
                    "osm_type": r.get("osm_type"),
                },
                "geometry": geom,
            }
        )

    feature_collection = {"type": "FeatureCollection", "features": features}

    out_dir = raw_dir / cfg["output"]["raw_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / cfg["output"]["filename"]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2)

    validate_geojson(out_path)

    return {
        "status": "acquired",
        "local_path": out_path,
        "crs": "EPSG:4326",
        "details": f"{len(features)} boundary feature(s) merged from Nominatim/OSM",
    }
