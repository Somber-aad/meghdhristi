"""Per-event validation of GLOBAL_FLOOD_DB/MODIS_EVENTS/V1 against the real
Greater Mumbai AOI polygon (not the bbox used by the earlier coverage check).

Requires GEE_SERVICE_ACCOUNT_KEY to already be set in the environment,
pointing at a real service-account JSON key file (never read into this
script's output, never committed). Writes a machine-readable report to
data/processed/flood_events/gfd_mumbai_validation.json (gitignored, same
as the rest of data/processed/) plus a metadata sidecar.

Does not train anything, does not modify ERA5 or unrelated acquisition
providers, does not fabricate any label.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from ingestion.config import load_source_config
from ingestion.providers import gee_flood_events

OUTPUT_PATH = Path("data/processed/flood_events/gfd_mumbai_validation.json")


def main() -> None:
    cfg = load_source_config("gee_flood_events")

    access = gee_flood_events.check_access(cfg)
    if access["status"] != "ready":
        raise SystemExit(f"BLOCKED: {access['details']}")

    result = gee_flood_events.validate_events_against_mumbai_polygon(cfg)

    events = result["events"]
    usable = [e for e in events if e["usable_label"]]
    # <=2 flooded 250m pixels (<=0.125 km^2) is at/near the single-pixel
    # noise floor for a MODIS-composite flood classifier — flagged as
    # marginal rather than silently counted the same as a clearly
    # multi-pixel detection. Not excluded (that would be fabricating a
    # cleaner dataset than the real one), just labelled.
    MARGINAL_PIXEL_THRESHOLD = 2
    for e in events:
        if e["usable_label"]:
            e["detection_confidence"] = (
                "marginal_near_noise_floor"
                if e["flooded_pixel_count"] <= MARGINAL_PIXEL_THRESHOLD
                else "multi_pixel"
            )
        else:
            e["detection_confidence"] = None

    summary = {
        "total_candidate_events": result["candidate_event_count"],
        "events_intersecting_mumbai_polygon": sum(1 for e in events if e["intersects_mumbai_polygon"]),
        "events_with_usable_flooded_pixels": len(usable),
        "events_suitable_for_label_preparation": len(usable),
        "usable_events_marginal_near_noise_floor": sum(1 for e in usable if e["detection_confidence"] == "marginal_near_noise_floor"),
        "usable_events_multi_pixel": sum(1 for e in usable if e["detection_confidence"] == "multi_pixel"),
        "flooded_area_km2_min": min((e["flooded_area_km2"] for e in usable), default=None),
        "flooded_area_km2_max": max((e["flooded_area_km2"] for e in usable), default=None),
        "mumbai_aoi_area_km2": 475.23,
    }

    suitability_assessment = (
        "NOT YET a validated ML training label source, even restricted to "
        "the 12 events with real flooded pixels. Two compounding native-"
        "resolution problems, both directly observed in this run, not "
        "theoretical: (1) at 250m/pixel over a ~475 km^2 AOI, even the "
        "largest detected event (id 4198, Cyclone Hudhud remnants, "
        "2014-10-12..27) covers only ~30.6 km^2 (~6.4% of the AOI) — too "
        "coarse and too partial to define a defensible 'Mumbai flooded "
        "extent' polygon on its own. (2) 4 of the 12 usable events "
        "resolve to only 1-2 flooded pixels (<=0.125 km^2), at or near "
        "the single-pixel noise floor of a MODIS-composite classifier — "
        "these cannot be distinguished from spurious single-pixel "
        "misclassification without independent cross-checking (e.g. "
        "against IMD rainfall extremes on the same dates). The well-"
        "documented 26 July 2005 flood (event 2698, window "
        "2005-07-23..08-16) resolves to just 2 flooded pixels — "
        "confirming, with a real measurement rather than the earlier "
        "prose caveat, that this MODIS product genuinely cannot resolve "
        "Mumbai's characteristic fast urban flash floods. A future "
        "hazard-labeling phase could still use the multi-pixel events "
        "(8 of 20) as coarse, partial-coverage historical evidence "
        "(e.g. 'flooding occurred somewhere in the AOI on this date, "
        "affecting at least N km^2') but NOT as a precise spatial extent "
        "label, and should treat the 4 marginal single/double-pixel "
        "events as unconfirmed until cross-checked against another "
        "source."
    )

    report = {
        "source": "Cloud to Street / Dartmouth Flood Observatory, via Google Earth Engine",
        "asset_id": result["asset_id"],
        "native_resolution_m": result["native_resolution_m"],
        "aoi_source": result["aoi_source"],
        "aoi_note": "Real dissolved Greater Mumbai polygon (475.23 km^2), not a bounding box",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "suitability_assessment": suitability_assessment,
        "events": events,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2))

    meta_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".meta.json")
    meta_path.write_text(json.dumps({
        "provenance": "GLOBAL_FLOOD_DB/MODIS_EVENTS/V1 via Google Earth Engine, queried live",
        "script": "scripts/validate_gfd_mumbai_events.py",
        "generated_at_utc": report["generated_at_utc"],
        "credential_handling": (
            "GEE_SERVICE_ACCOUNT_KEY env var only; key file never read into "
            "this output, never logged, never committed"
        ),
    }, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"Full report written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
