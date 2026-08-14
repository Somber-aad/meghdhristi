"""CLI entry point: python -m ingestion.cli <source_id | --list | --all>

Also: python -m ingestion.cli historical-acquire --start YYYY-MM --end YYYY-MM
      [--concurrency N] [--imd-years Y1,Y2,...]
See ingestion/historical.py for the reusable date-range acquisition engine.
"""
import json
import sys

from ingestion.base import run_all, run_source
from ingestion.config import list_sources
from ingestion.exceptions import IngestionError


def _parse_historical_args(argv: list) -> dict:
    opts = {"start": None, "end": None, "concurrency": None, "imd_years": None}
    it = iter(argv)
    for token in it:
        try:
            if token == "--start":
                opts["start"] = next(it)
            elif token == "--end":
                opts["end"] = next(it)
            elif token == "--concurrency":
                opts["concurrency"] = int(next(it))
            elif token == "--imd-years":
                opts["imd_years"] = [int(y) for y in next(it).split(",")]
            else:
                raise SystemExit(f"Unknown argument: {token}")
        except StopIteration:
            raise SystemExit(f"Missing value for {token}")

    if not opts["start"] or not opts["end"]:
        raise SystemExit(
            "Usage: python -m ingestion.cli historical-acquire --start YYYY-MM --end YYYY-MM "
            "[--concurrency N] [--imd-years Y1,Y2]"
        )
    return opts


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m ingestion.cli <source_id | --list | --all | historical-acquire>")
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

    if arg == "historical-acquire":
        from ingestion.historical import print_historical_report, run_historical_acquisition

        opts = _parse_historical_args(sys.argv[2:])
        report = run_historical_acquisition(
            opts["start"], opts["end"],
            concurrency=opts["concurrency"], imd_years=opts["imd_years"],
        )
        print_historical_report(report)
        return

    try:
        record = run_source(arg)
    except IngestionError as exc:
        print(f"FAILED [{arg}]: {exc}")
        sys.exit(1)

    print(json.dumps(record, indent=2, default=str))


if __name__ == "__main__":
    main()
