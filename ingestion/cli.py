"""CLI entry point: python -m ingestion.cli <source_id | --list | --all>"""
import json
import sys

from ingestion.base import run_all, run_source
from ingestion.config import list_sources
from ingestion.exceptions import IngestionError


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m ingestion.cli <source_id | --list | --all>")
        sys.exit(1)

    arg = sys.argv[1]

    if arg == "--list":
        for source_id in list_sources():
            print(source_id)
        return

    if arg == "--all":
        for record in run_all():
            print(json.dumps(record, indent=2, default=str))
        return

    try:
        record = run_source(arg)
    except IngestionError as exc:
        print(f"FAILED [{arg}]: {exc}")
        sys.exit(1)

    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
