"""Loads per-source YAML configuration from config/data_sources/.

This is the single place the ingestion layer learns about a data source —
providers and the CLI never hardcode URLs, dataset IDs, or credentials.
"""
from pathlib import Path

import yaml

from ingestion.exceptions import ConfigError

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "data_sources"


def load_source_config(source_id: str) -> dict:
    path = CONFIG_DIR / f"{source_id}.yaml"
    if not path.exists():
        raise ConfigError(f"No config found for source '{source_id}' at {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not cfg or cfg.get("source_id") != source_id:
        raise ConfigError(
            f"Invalid config for '{source_id}': source_id field must match filename"
        )
    return cfg


def list_sources() -> list[str]:
    return sorted(
        p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem != "TEMPLATE"
    )
