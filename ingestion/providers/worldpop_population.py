"""Population exposure via WorldPop (free, no auth) — reachability/format
check only in Phase 1.

The full India raster is 500MB-1.8GB depending on variant; per the
project's data-scope rule (no blind large downloads), Phase 1 verifies
the source is live and the file is genuinely a (Big)TIFF via an HTTP
Range request instead of downloading it. Full acquisition + clip-to-Mumbai
is deferred to Phase 2.
"""
import urllib.request
from pathlib import Path

from ingestion.exceptions import SourceUnreachableError
from ingestion.validation import validate_tiff_signature


def acquire(cfg: dict, raw_dir: Path) -> dict:
    url = cfg["request"]["base_url"]

    request = urllib.request.Request(url, headers={"Range": "bytes=0-15"})
    try:
        with urllib.request.urlopen(request, timeout=20) as resp:
            head = resp.read(16)
    except Exception as exc:
        raise SourceUnreachableError(f"Could not reach WorldPop: {exc}") from exc

    validate_tiff_signature(head)

    out_dir = raw_dir / cfg["output"]["raw_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    note_path = out_dir / "SOURCE_VERIFIED_NOT_DOWNLOADED.txt"
    note_path.write_text(
        "Full raster intentionally not downloaded in Phase 1 (500MB-1.8GB; see "
        "the Phase 1 data-scope rule against blind large downloads in "
        "docs/DATA_SOURCES.md). Reachability and (Big)TIFF signature verified "
        f"via HTTP range request against:\n{url}\n",
        encoding="utf-8",
    )

    return {
        "status": "verified_only",
        "local_path": note_path,
        "crs": "EPSG:4326",
        "details": (
            "Source reachable, valid (Big)TIFF signature confirmed via range "
            "request; full download deferred to Phase 2 (clip-on-read to "
            "Greater Mumbai)."
        ),
    }
