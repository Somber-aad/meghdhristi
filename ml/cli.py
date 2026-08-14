"""CLI: python -m ml.cli <status | rainfall-profile | build-features | train <variable> | --list>

`status` reports, per candidate forecasting variable, whether a prepared
daily time series exists to train on (see docs/ML_BASELINE.md for the
dataset contract) — without training anything.

`build-features` writes the 2023-2024 multi-source T+1 rainfall feature
matrix (ml/feature_matrix.py) for inspection. Read-only with respect to
every other artifact — like `status` and `rainfall-profile`, it trains
nothing and writes nothing under data/processed/models/.

`train` is the ONLY entry point in the project that trains on real
project data and writes real model artifacts; it is the only caller
that passes `allow_real_data=True` to `ml.pipeline.run()`. Status
checks, the test suite, and every `preparation/` pipeline cannot train
a production model even by mistake — see ml/pipeline.py's
"REAL-DATA TRAINING SAFETY" note.
"""
import json
import sys

from ml.dataset import FORECASTABLE_VARIABLES, load_variable_timeseries
from ml.exceptions import DataUnavailableError
from ml.pipeline import report_status, run
from ml.rainfall_profile import (
    assess_training_readiness,
    monthly_rainfall_summary,
    rainfall_distribution,
)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m ml.cli <status | rainfall-profile | train <variable> | --list>")
        sys.exit(1)

    command = sys.argv[1]

    if command == "--list":
        for variable in FORECASTABLE_VARIABLES:
            print(variable)
        return

    if command == "status":
        print(json.dumps(report_status(), indent=2, default=str))
        return

    if command == "rainfall-profile":
        # Read-only: distribution + whether a chronological split of the
        # real rainfall series would be scientifically meaningful.
        # Trains nothing and writes nothing.
        try:
            series = load_variable_timeseries("rainfall")
        except DataUnavailableError as e:
            print(json.dumps({"status": "blocked", "reason": str(e)}, indent=2))
            return
        print(json.dumps({
            "distribution": rainfall_distribution(series),
            "monthly": monthly_rainfall_summary(series),
            "training_readiness": assess_training_readiness(series),
        }, indent=2, default=str))
        return

    if command == "build-features":
        # Read-only: builds the 2023-2024 T+1 rainfall feature matrix CSV
        # from the already-prepared unified daily dataset. Trains nothing.
        from ml.feature_matrix import run as build_features

        print(json.dumps(build_features(), indent=2, default=str))
        return

    if command == "train":
        if len(sys.argv) < 3:
            print("Usage: python -m ml.cli train <variable>")
            sys.exit(1)
        # The single deliberate real-data training entry point in the
        # project — an explicit user command, never reached by tests,
        # status checks, or preparation pipelines.
        print(json.dumps(run(sys.argv[2], allow_real_data=True), indent=2, default=str))
        return

    print(f"Unknown command: {command}")
    sys.exit(1)


if __name__ == "__main__":
    main()
