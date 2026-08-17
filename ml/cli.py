"""CLI: python -m ml.cli <status | rainfall-profile | build-features |
                          compare-experiments | train <variable> |
                          train-multivariate | train-two-stage | --list>

`compare-experiments` scores every persisted rainfall run on the same
test window — aggregate MAE/RMSE plus errors segmented by rainfall
regime plus occurrence (rain/no-rain) verification. Read-only.

`status` reports, per candidate forecasting variable, whether a prepared
daily time series exists to train on (see docs/ML_BASELINE.md for the
dataset contract) — without training anything.

`build-features` writes the 2023-2024 multi-source T+1 rainfall feature
matrix (ml/feature_matrix.py) for inspection. Read-only with respect to
every other artifact — like `status` and `rainfall-profile`, it trains
nothing and writes nothing under data/processed/models/.

`train`, `train-multivariate` and `train-two-stage` are the ONLY entry
points in the project that train on real project data and write real
model artifacts; they are the only callers that pass
`allow_real_data=True` to `ml.pipeline`'s three `run_*` functions. Each
writes a NEW timestamped run directory, so no experiment can overwrite
another's artifact. Status
checks, the test suite, and every `preparation/` pipeline cannot train
a production model even by mistake — see ml/pipeline.py's
"REAL-DATA TRAINING SAFETY" note.
"""
import json
import sys

from ml.dataset import FORECASTABLE_VARIABLES, load_variable_timeseries
from ml.exceptions import DataUnavailableError
from ml.pipeline import (
    EXPERIMENT_1_METADATA,
    EXPERIMENT_3_METADATA,
    EXPERIMENT_5_METADATA,
    report_status,
    run,
    run_multivariate,
    run_two_stage,
    run_two_stage_historical,
    run_two_stage_log_amount,
)
from ml.rainfall_profile import (
    assess_training_readiness,
    monthly_rainfall_summary,
    rainfall_distribution,
)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m ml.cli <status | rainfall-profile | build-features | "
              "compare-experiments | train <variable> | train-multivariate | "
              "train-two-stage | --list>")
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

    if command == "train-multivariate":
        # Experiment 2 — the multivariate (rainfall + MaxT + humidity)
        # counterpart of `train rainfall`. Like `train`, this is a
        # deliberate real-data training entry point; it writes a NEW run
        # directory and never touches Experiment 1's artifact.
        print(json.dumps(
            run_multivariate(allow_real_data=True, baseline_metadata_path=EXPERIMENT_1_METADATA),
            indent=2, default=str,
        ))
        return

    if command == "compare-experiments":
        # Read-only: reloads every persisted rainfall run, regenerates
        # its test predictions, and scores them all the same way
        # (aggregate + segmented + occurrence). Trains nothing.
        from ml.experiment_report import compare_runs, default_run_dirs

        run_dirs = sys.argv[2:] or default_run_dirs()
        if not run_dirs:
            print(json.dumps({"status": "unavailable",
                              "reason": "no persisted rainfall runs found"}, indent=2))
            return
        print(json.dumps(compare_runs(run_dirs), indent=2, default=str))
        return

    if command == "train-two-stage-log-amount":
        # Experiment 6 — identical to Experiment 5 except Stage 2 is trained
        # on log1p(rainfall_mm) and predictions are back-transformed via
        # expm1() before combine_stages(). Stage 1 is completely unchanged.
        # Writes a NEW run directory; Experiments 1-5 are never touched.
        from ml.experiment_report import default_run_dirs

        # Comparison baselines: Experiment 5 (same formulation, raw target)
        # is the primary comparison. Include all persisted runs for context.
        previous = {d.name: d / "model.meta.json" for d in default_run_dirs()}
        # Always include the frozen Experiment 5 artifact if it exists.
        exp5_key = EXPERIMENT_5_METADATA.parent.name
        if exp5_key not in previous and EXPERIMENT_5_METADATA.exists():
            previous[exp5_key] = EXPERIMENT_5_METADATA
        print(json.dumps(
            run_two_stage_log_amount(allow_real_data=True, baseline_metadata_paths=previous),
            indent=2, default=str,
        ))
        return

    if command == "train-two-stage-historical":
        # Experiment 5 — two-stage formulation on the expanded 2001-2024
        # historical rainfall record. Calendar-year split: train 2001-2018,
        # val 2019-2021, test 2022-2024. Writes a NEW run directory;
        # Experiments 1-4 are never touched.
        from ml.experiment_report import default_run_dirs

        # Comparison baselines: Experiment 3 (same formulation, shorter data)
        # plus any other persisted runs found on disk.
        previous = {d.name: d / "model.meta.json" for d in default_run_dirs()}
        # Always include the frozen Experiment 3 artifact if it exists.
        exp3_key = EXPERIMENT_3_METADATA.parent.name
        if exp3_key not in previous and EXPERIMENT_3_METADATA.exists():
            previous[exp3_key] = EXPERIMENT_3_METADATA
        print(json.dumps(
            run_two_stage_historical(allow_real_data=True, baseline_metadata_paths=previous),
            indent=2, default=str,
        ))
        return

    if command == "train-two-stage":
        # Experiment 3 — two-stage occurrence + amount formulation.
        # Like `train`, a deliberate real-data training entry point; it
        # writes a NEW run directory and never touches Experiment 1's or
        # Experiment 2's artifacts.
        from ml.experiment_report import default_run_dirs

        previous = {d.name: d / "model.meta.json" for d in default_run_dirs()}
        print(json.dumps(
            run_two_stage(allow_real_data=True, baseline_metadata_paths=previous),
            indent=2, default=str,
        ))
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
