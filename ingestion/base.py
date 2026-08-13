"""Generic orchestrator: config -> provider acquisition -> metadata.

Providers do the acquisition; this module just wires the pipeline stages
together so no provider-specific logic leaks outside providers/.
"""
import importlib
from pathlib import Path

from ingestion.config import load_source_config
from ingestion.exceptions import IngestionError
from ingestion.metadata import build_record, write_metadata

DATA_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def run_source(source_id: str, data_raw_dir: Path = DATA_RAW_DIR) -> dict:
    cfg = load_source_config(source_id)

    if not cfg.get("enabled", False):
        return {
            "source_id": source_id,
            "status": "disabled",
            "details": cfg.get("notes", "enabled=false in source config"),
        }

    module_path = cfg.get("provider_module")
    if not module_path:
        return {
            "source_id": source_id,
            "status": "not_implemented",
            "details": cfg.get(
                "notes", "No provider_module configured for this source yet."
            ),
        }

    provider = importlib.import_module(module_path)
    result = provider.acquire(cfg, data_raw_dir)

    record = build_record(source_id, cfg, result)

    if result.get("local_path"):
        meta_path = Path(str(result["local_path"]) + ".meta.json")
    else:
        meta_path = data_raw_dir / source_id / "_status.meta.json"
    write_metadata(meta_path, record)

    return record


def run_all(data_raw_dir: Path = DATA_RAW_DIR) -> list[dict]:
    from ingestion.config import list_sources

    results = []
    for source_id in list_sources():
        try:
            results.append(run_source(source_id, data_raw_dir))
        except IngestionError as exc:
            results.append({"source_id": source_id, "status": "error", "details": str(exc)})
    return results
