"""
Consolidate the three existing ERA5-Land coverage sources into ONE missing-
month queue for the project's approved parameters (2m_temperature +
2m_dewpoint_temperature ONLY — see config/data_sources/era5_land_humidity.yaml
and preparation.pipelines.prepare_era5_land_humidity.REQUIRED_VARS), then
acquire exactly those months via the existing, already-implemented CDS
mechanism (ingestion.historical.run_era5_land_historical).

Does NOT re-audit:
  - the old full audit (data/raw/era5_land_acquisition_audit.csv/.json) is
    read as-is and trusted for 2001-2022 excluding 2006-2010.
  - the 2006-2010 batch, already verified clean by
    scripts/audit_era5_land_2006_2010.py — treated as COMPLETE.
  - 2023-2024, already known (from the prior full audit) to hold exactly
    the two approved variables for all 24 months — treated as COMPLETE.

Only touches the network for months genuinely absent. Never overwrites an
existing valid file (classify_era5_month/download_and_validate_era5_month,
reused unmodified, already enforce this).
"""
import csv
import json
from pathlib import Path

from ingestion.historical import run_era5_land_historical, print_historical_report
from preparation.pipelines.prepare_era5_land_humidity import RAW_DIR

OLD_AUDIT_CSV = Path("data/raw/era5_land_acquisition_audit.csv")
BATCH_2006_2010_ROOT = Path("data/raw/era5_land_humidity/era5_land_2006_2010/raw")

FULL_START, FULL_END = (2001, 1), (2024, 12)


def month_iter(start, end):
    y, m = start
    while (y, m) <= end:
        yield (y, m)
        m += 1
        if m == 13:
            m, y = 1, y + 1


def load_old_audit_t2m_coverage() -> dict:
    """{(year, month): bool} — whether 2m_temperature is present, per the
    EXISTING audit CSV (data/raw/era5_land_acquisition_audit.csv), read
    as-is. d2m tracks t2m exactly in every acquisition here (always
    requested together), so t2m presence stands in for the approved pair.
    """
    coverage = {}
    with open(OLD_AUDIT_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            y, m = int(row["year"]), int(row["month"])
            coverage[(y, m)] = (row["2m_temperature"] == "Y")
    return coverage


def batch_2006_2010_complete() -> set:
    """(year, month) pairs — trusted COMPLETE per the already-finished focused
    audit (scripts/audit_era5_land_2006_2010.py: 2006-2010 all 12/12, clean).
    """
    return {(y, m) for y in range(2006, 2011) for m in range(1, 13)}


def existing_2023_2024_complete() -> set:
    """(year, month) pairs already holding the approved t2m+d2m pair, per the
    prior full audit's inspection of era5_land_<YYYY>_<MM>.nc (loose files
    directly under RAW_DIR) — confirmed to hold exactly [t2m, d2m] for all
    24 months. Re-verified here only by a cheap existence check, not a
    re-parse of NetCDF content.
    """
    complete = set()
    for y in (2023, 2024):
        for m in range(1, 13):
            if (RAW_DIR / f"era5_land_{y:04d}_{m:02d}.nc").exists():
                complete.add((y, m))
    return complete


def build_missing_queue() -> list:
    old_coverage = load_old_audit_t2m_coverage()
    complete_2006_2010 = batch_2006_2010_complete()
    complete_2023_2024 = existing_2023_2024_complete()

    missing = []
    for ym in month_iter(FULL_START, FULL_END):
        if ym in complete_2006_2010:
            continue
        if ym in complete_2023_2024:
            continue
        if ym in old_coverage:
            if not old_coverage[ym]:
                missing.append(ym)
            continue
        # Not covered by any of the three sources at all (e.g. 2023-2024
        # months if the loose files somehow didn't exist) -> missing.
        missing.append(ym)
    return missing


def contiguous_blocks(months: list) -> list:
    months = sorted(months)
    blocks = []
    start = prev = months[0] if months else None
    for ym in months[1:]:
        y, m = prev
        expected_next = (y, m + 1) if m < 12 else (y + 1, 1)
        if ym == expected_next:
            prev = ym
            continue
        blocks.append((start, prev))
        start = prev = ym
    if start is not None:
        blocks.append((start, prev))
    return blocks


def fmt(ym):
    return f"{ym[0]:04d}-{ym[1]:02d}"


def main():
    missing = build_missing_queue()
    blocks = contiguous_blocks(missing)

    by_year = {}
    for y, m in missing:
        by_year.setdefault(y, []).append(m)

    print("=" * 70)
    print("STEP 6 — CONSOLIDATED COVERAGE SUMMARY (before any network request)")
    print("=" * 70)
    print(f"Historical period: {fmt(FULL_START)} -> {fmt(FULL_END)}")
    print("Already covered by old audit (2001-2022 excl. 2006-2010): trusted as-is")
    print("Already complete from 2006-2010 (focused audit): 60/60 months")
    print(f"Already present in 2023-2024 (t2m+d2m only, approved set): {len(existing_2023_2024_complete())}/24 months")
    print(f"\nTotal missing acquisitions (approved parameters t2m+d2m only): {len(missing)}")
    print("\nMissing by year:")
    for y in sorted(by_year):
        print(f"  {y}: {len(by_year[y])} month(s) -> {[f'{m:02d}' for m in sorted(by_year[y])]}")
    print("\nMissing by parameter: 2m_temperature, 2m_dewpoint_temperature (the only approved ERA5-Land parameters; "
          "requested together in a single CDS call, so both are missing/present identically)")
    print("\nContiguous acquisition blocks (to avoid the flat-path discovery blind spot "
          "touching already-covered nested months):")
    for a, b in blocks:
        print(f"  {fmt(a)} -> {fmt(b)}")

    print("\n" + "=" * 70)
    print("STEP 7/8 — ACQUIRING VIA EXISTING CDS MECHANISM (ingestion.historical.run_era5_land_historical)")
    print("=" * 70)

    all_results = {}
    for a, b in blocks:
        start_s, end_s = fmt(a), fmt(b)
        print(f"\n--- block {start_s} -> {end_s} ---")
        report = run_era5_land_historical(start_s, end_s, raw_dir=RAW_DIR)
        all_results[f"{start_s}..{end_s}"] = report
        print(f"  already_valid: {len(report['already_valid'])}")
        print(f"  downloaded:    {len(report['downloaded'])}")
        print(f"  failed:        {len(report['failed'])}  {report['failed'] if report['failed'] else ''}")
        print(f"  still_invalid: {len(report['still_invalid_after_retry'])}  {report['still_invalid_after_retry'] if report['still_invalid_after_retry'] else ''}")

    out_path = Path("data/raw/era5_land_humidity/missing_queue_acquisition_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "missing_queue": [fmt(ym) for ym in missing],
            "blocks": [[fmt(a), fmt(b)] for a, b in blocks],
            "results_by_block": all_results,
        }, f, indent=2, default=str)
    print(f"\nFull acquisition report written to: {out_path}")


if __name__ == "__main__":
    main()
