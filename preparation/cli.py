"""CLI: python -m preparation.cli <pipeline_id | --list | --all>

Only pipelines with real raw data to run against are registered here.
Variables still pending (rainfall, DEM, soil moisture, population,
flood events) have no pipeline entry yet — see docs/DATA_SOURCES.md for
why. era5_land_humidity* (temperature/humidity) and imd_max_temperature
(maximum_temperature) are the real time-varying pipelines so far —
note imd_max_temperature and era5_land_humidity produce DIFFERENT
variables (maximum_temperature vs temperature) and are never merged.

Each registry value is either a module path (function defaults to
"run") or a (module path, function name) tuple, for pipelines that
expose more than one entry point — e.g. era5_land_humidity_combined
reuses era5_land_humidity's module but calls its run_multi_month().
"""
import importlib
import json
import sys

PIPELINES = {
    "study_area_boundary": "preparation.pipelines.prepare_boundary",
    "era5_land_humidity": "preparation.pipelines.prepare_era5_land_humidity",
    "era5_land_humidity_combined": ("preparation.pipelines.prepare_era5_land_humidity", "run_multi_month"),
    "imd_max_temperature": "preparation.pipelines.prepare_imd_max_temperature",
    "imd_max_temperature_combined": ("preparation.pipelines.prepare_imd_max_temperature", "run_multi_year"),
    "imd_rainfall": "preparation.pipelines.prepare_imd_rainfall",
    "imd_rainfall_combined": ("preparation.pipelines.prepare_imd_rainfall", "run_multi_year"),
    "mumbai_climate_daily_q1": "preparation.pipelines.build_mumbai_climate_daily",
    "mumbai_climate_daily_2023_2024": "preparation.pipelines.build_mumbai_climate_daily_2023_2024",
    "worldpop_population": "preparation.pipelines.prepare_worldpop_population",
    "opentopography_dem": "preparation.pipelines.prepare_opentopography_dem",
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
        entry = PIPELINES[pipeline_id]
        module_path, func_name = entry if isinstance(entry, tuple) else (entry, "run")
        module = importlib.import_module(module_path)
        result = getattr(module, func_name)()
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
