"""Metadata record for a processed (Phase 2) dataset.

Reuses ingestion.metadata.write_metadata for the actual JSON sidecar
write, so there's one file-writing implementation, not two.
"""
from datetime import datetime, timezone


def build_processed_record(dataset_id: str, source_raw_path, transformations: list, output_path, extra: dict = None) -> dict:
    record = {
        "dataset_id": dataset_id,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "source_raw_path": str(source_raw_path) if source_raw_path else None,
        "transformations": transformations,
        "output_path": str(output_path),
    }
    if extra:
        record.update(extra)
    return record
