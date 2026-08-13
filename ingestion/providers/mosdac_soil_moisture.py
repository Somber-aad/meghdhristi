"""MOSDAC Soil Wetness Index — approval-gated, not self-serve.

MOSDAC provides a documented download API (mdapi.py client), but actual
downloads require an approved account (self-signup exists, activation is
manual/email-confirmed with no published SLA). Real request/parsing logic
is deliberately not implemented until credentials exist to verify it
against the live API — see docs/DATA_SOURCES.md.
"""
import os
from pathlib import Path


def acquire(cfg: dict, raw_dir: Path) -> dict:
    username_var, password_var = cfg.get("auth_env_var", ",").split(",")
    have_creds = os.environ.get(username_var) and os.environ.get(password_var)

    if not have_creds:
        return {
            "status": "blocked",
            "local_path": None,
            "details": (
                f"AUTH_REQUIRED: set {username_var}/{password_var} in .env once a "
                "MOSDAC account is approved (self-service signup at mosdac.gov.in, "
                "but activation is manual with no published SLA)."
            ),
        }

    return {
        "status": "blocked",
        "local_path": None,
        "details": (
            "Credentials present but MOSDAC download logic is not yet implemented — "
            "it needs to be built and verified against the live mdapi.py-based API "
            "using real credentials, not guessed. Flag for follow-up once available."
        ),
    }
