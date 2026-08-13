"""CLI: python -m preparation.cli <pipeline_id | --list | --all>

Only pipelines with real raw data to run against are registered here.
Variables still pending in Phase 1 (rainfall, temperature, humidity,
DEM, soil moisture, population, flood events) have no pipeline entry
yet — see docs/DATA_SOURCES.md for why.
"""
import importlib
import json
import sys

PIPELINES = {
    "study_area_boundary": "preparation.pipelines.prepare_boundary",
}


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m preparation.cli <pipeline_id | --list | --all>")
        sys.exit(1)

    arg = sys.argv[1]

    if arg == "--list":
        for pipeline_id in PIPELINES:
            print(pipeline_id)
        return

    ids = list(PIPELINES) if arg == "--all" else [arg]
    for pipeline_id in ids:
        if pipeline_id not in PIPELINES:
            print(f"Unknown pipeline: {pipeline_id}")
            continue
        module = importlib.import_module(PIPELINES[pipeline_id])
        result = module.run()
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
