"""
Self-contained 90-minute monitor for the ERA5-Land 8-variable acquisition.

Runs standalone (launched once via `run_in_background`), independent of
the acquisition process itself (scripts/acquire_era5_8var_parallel.py,
already running separately). Does NOT touch the acquisition's own logic
or credentials.

Behavior:
  - Polls every POLL_SECONDS whether the queue has reached 120/120 real
    completions (results.json), or whether the 90-minute deadline has
    passed, whichever comes first.
  - On completion within the window: re-scans every actual file on disk
    (never trusts the results.json log alone) to confirm all 8 variables
    are genuinely present, complete, and readable for all 120 queue
    months. Writes a final report. Shuts down ONLY if that independent
    re-verification passes.
  - On timeout: stops the acquisition process (OS-level, since this
    script cannot call the harness's task-management tools), leaves all
    completed files untouched, writes a progress report, then shuts down
    regardless (per explicit instruction).
  - Never deletes, renames, or modifies any acquired .nc/.json file.
  - Never restarts the acquisition after a timeout stop.
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, ".")

from ingestion.providers.era5_land_humidity import HISTORICAL_ERA5_LAND_VARIABLES, SHORT_TO_CANON, raw_filename
from preparation.pipelines.prepare_era5_land_humidity import RAW_DIR
from scripts.acquire_era5_8var_queue import build_actions, build_manifest, find_nested_file

RUNTIME_LIMIT_MINUTES = 90
POLL_SECONDS = 45
QUEUE_PATH = Path("data/raw/era5_land_humidity/era5_8var_acquisition_queue.json")
RESULTS_PATH = Path("data/raw/era5_land_humidity/era5_8var_acquisition_results.json")
FINAL_REPORT_PATH = Path("data/raw/era5_land_humidity/era5_8var_FINAL_REPORT.json")
CANON8 = set(HISTORICAL_ERA5_LAND_VARIABLES)

start_time = datetime.now(timezone.utc)
deadline = start_time + timedelta(minutes=RUNTIME_LIMIT_MINUTES)


def log(msg: str) -> None:
    now = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def real_progress_count() -> int:
    if not RESULTS_PATH.exists():
        return 0
    try:
        r = json.load(open(RESULTS_PATH, encoding="utf-8"))
        return len({x["period"] for x in r if x["result"]["status"] in ("downloaded", "skipped")})
    except Exception:
        return 0


def find_acquisition_pids() -> list:
    """OS-level lookup (PowerShell/CIM), not the harness's task API — this
    script cannot call TaskStop itself, since it's a standalone process.
    """
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*acquire_era5_8var_parallel.py*' } | "
             "Select-Object -ExpandProperty ProcessId"],
            capture_output=True, text=True, timeout=30,
        )
        return [int(p) for p in out.stdout.split() if p.strip().isdigit()]
    except Exception as exc:
        log(f"WARNING: could not enumerate acquisition processes: {exc}")
        return []


def stop_acquisition_safely() -> dict:
    """Kills only the acquisition process(es) found by find_acquisition_pids
    — never a broad taskkill, never anything by name alone (other python
    processes, e.g. another agent's work, must be left untouched).
    """
    pids = find_acquisition_pids()
    stopped = []
    for pid in pids:
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                            capture_output=True, text=True, timeout=15)
            stopped.append(pid)
            log(f"Stopped acquisition process PID {pid}")
        except Exception as exc:
            log(f"WARNING: failed to stop PID {pid}: {exc}")
    if not pids:
        log("No running acquisition process found (it may have already finished or been stopped).")
    return {"pids_found": pids, "pids_stopped": stopped}


def revalidate_all_files() -> dict:
    """Independent ground-truth check: for every one of the 120 original
    queue items, does the actual file on disk (nested or flat, whichever
    exists) now genuinely contain all 8 canonical variables? Ignores
    results.json's self-reported status entirely — re-derives from the
    real files, exactly like the original audits did.
    """
    import xarray as xr

    queue = json.load(open(QUEUE_PATH, encoding="utf-8"))
    per_month = []
    all_complete = True
    for item in queue:
        y, m = item["year"], item["month"]
        label = f"{y}-{m:02d}"
        flat = RAW_DIR / raw_filename(y, m)
        path = flat if flat.exists() else find_nested_file(y, m)
        if path is None:
            per_month.append({"period": label, "status": "MISSING_FILE", "variables_present": []})
            all_complete = False
            continue
        try:
            ds = xr.open_dataset(path, decode_timedelta=False)
            present = {SHORT_TO_CANON[v] for v in ds.data_vars if v in SHORT_TO_CANON}
            n_time = ds.sizes.get("valid_time", 0)
            ds.close()
        except Exception as exc:
            per_month.append({"period": label, "status": f"UNREADABLE: {exc}", "variables_present": []})
            all_complete = False
            continue
        missing = sorted(CANON8 - present)
        status = "COMPLETE_8_8" if not missing else f"INCOMPLETE_missing_{len(missing)}"
        if missing:
            all_complete = False
        per_month.append({
            "period": label, "status": status, "path": str(path),
            "variables_present": sorted(present), "missing": missing, "n_timestamps": n_time,
        })

    return {
        "total_queue_items": len(queue),
        "all_complete": all_complete,
        "n_complete": sum(1 for p in per_month if p["status"] == "COMPLETE_8_8"),
        "per_month": per_month,
    }


def write_final_report(outcome: str, revalidation: dict, stop_info: dict = None) -> None:
    report = {
        "outcome": outcome,  # "completed_and_validated" | "timeout_stopped"
        "started_at_utc": start_time.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_limit_minutes": RUNTIME_LIMIT_MINUTES,
        "revalidation": revalidation,
        "stop_info": stop_info,
    }
    with open(FINAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    log(f"Final report written to {FINAL_REPORT_PATH}")
    log(f"OUTCOME: {outcome} — {revalidation['n_complete']}/{revalidation['total_queue_items']} months verified complete")


def shutdown_pc() -> None:
    log("Issuing: shutdown /s /t 60")
    subprocess.run(["shutdown", "/s", "/t", "60"])


def main():
    log(f"Monitor started. Deadline: {deadline.isoformat()} ({RUNTIME_LIMIT_MINUTES} min from now).")

    while True:
        done = real_progress_count()
        log(f"Progress check: {done}/120 real completions recorded.")
        if done >= 120:
            log("Queue reports 120/120 — proceeding to independent re-validation.")
            break
        if datetime.now(timezone.utc) >= deadline:
            log("90-minute deadline reached with acquisition still incomplete.")
            break
        time.sleep(POLL_SECONDS)

    if real_progress_count() >= 120:
        revalidation = revalidate_all_files()
        if revalidation["all_complete"]:
            write_final_report("completed_and_validated", revalidation)
            shutdown_pc()
        else:
            # Queue log said 120/120 but independent file re-check disagrees
            # -- do NOT shut down on an unverified success.
            write_final_report("completed_but_validation_failed_NOT_shutting_down", revalidation)
            log("VALIDATION FAILED despite 120/120 log count — NOT shutting down. "
                "See the per_month detail in the final report for exactly which months disagree.")
    else:
        stop_info = stop_acquisition_safely()
        revalidation = revalidate_all_files()
        write_final_report("timeout_stopped", revalidation, stop_info)
        shutdown_pc()


if __name__ == "__main__":
    main()
