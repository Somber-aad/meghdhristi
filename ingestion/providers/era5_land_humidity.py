"""ERA5-Land (Copernicus CDS) — free humidity/temperature fallback.

Requires a free CDS account + API key. Real request logic (via the
`cdsapi` client) is deliberately not implemented until a key exists to
verify it against the live API — see docs/DATA_SOURCES.md.
"""
import os
from pathlib import Path


def acquire(cfg: dict, raw_dir: Path) -> dict:
    auth_env_var = cfg.get("auth_env_var")
    api_key = os.environ.get(auth_env_var) if auth_env_var else None

    if not api_key:
        return {
            "status": "blocked",
            "local_path": None,
            "details": (
                f"AUTH_REQUIRED: set {auth_env_var} in .env. Free self-service "
                "account: https://cds.climate.copernicus.eu"
            ),
        }

    return {
        "status": "blocked",
        "local_path": None,
        "details": (
            "Credential present but ERA5-Land download logic is not yet "
            "implemented — requires the `cdsapi` package (not yet added, per "
            "the no-unused-dependencies rule) and verification against the live "
            "CDS API using a real key. Flag for follow-up once available."
        ),
    }
