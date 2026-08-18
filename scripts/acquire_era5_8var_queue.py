"""
Corrected consolidated ERA5-Land acquisition: ALL 8 historical-corpus
variables (not just the t2m/d2m humidity-pathway pair), 2001-2024.

Reuses:
  - the existing old full audit (data/raw/era5_land_acquisition_audit.csv)
    as the authoritative per-variable-per-month manifest for 2001-2022,
    not re-derived.
  - the already-verified-complete 2006-2010 batch (treated as 8/8 for
    every month, per scripts/audit_era5_land_2006_2010.py).
  - a cheap filesystem check for 2023-2024 (already known: t2m+d2m only).
  - the corrected ingestion.historical acquisition functions:
      * download_and_validate_era5_month(..., variables=8) for months
        with NOTHING yet (fresh full-8-variable request).
      * download_and_validate_supplemental_variables(..., existing_path=...)
        for months that already have SOME variables (adds only what's
        missing, merges in place, never re-downloads what's already there).

Never overwrites a valid file's existing content. Never fabricates data.
"""
import csv
import json
from pathlib import Path

from ingestion.historical import (
    download_and_validate_era5_month,
    download_and_validate_supplemental_variables,
)
from ingestion.providers.era5_land_humidity import (
    HISTORICAL_ERA5_LAND_VARIABLES,
    HISTORICAL_VARIABLES_GROUP_A,
    HISTORICAL_VARIABLES_GROUP_B,
    raw_filename,
)
from preparation.pipelines.prepare_era5_land_humidity import RAW_DIR

OLD_AUDIT_CSV = Path("data/raw/era5_land_acquisition_audit.csv")
CANON8 = list(HISTORICAL_ERA5_LAND_VARIABLES)

# CDS rejects a single request spanning all 8 variables (confirmed by the
# teammate-acquired era5_land_2012_2016 batch's "6+2 variable split"
# strategy). MAX_VARS_PER_REQUEST caps every request this script makes;
# chunk_vars() below splits any longer list, preferring the exact
# GROUP_A/GROUP_B split when the full 8 are requested so it matches that
# existing convention rather than an arbitrary chunking.
MAX_VARS_PER_REQUEST = 6


def chunk_vars(variables: list) -> list:
    """Splits `variables` into chunks of at most MAX_VARS_PER_REQUEST,
    each a valid single CDS request. Uses the canonical GROUP_A/GROUP_B
    split when `variables` is exactly the full 8-variable set.
    """
    if set(variables) == set(CANON8):
        return [list(HISTORICAL_VARIABLES_GROUP_A), list(HISTORICAL_VARIABLES_GROUP_B)]
    chunks = []
    for i in range(0, len(variables), MAX_VARS_PER_REQUEST):
        chunks.append(variables[i:i + MAX_VARS_PER_REQUEST])
    return chunks

CSV_COL_TO_CANON = {
    "total_precipitation": "total_precipitation",
    "volumetric_soil_water_layer_1": "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2": "volumetric_soil_water_layer_2",
    "surface_pressure": "surface_pressure",
    "10m_u_component_of_wind": "10m_u_component_of_wind",
    "10m_v_component_of_wind": "10m_v_component_of_wind",
    "2m_temperature": "2m_temperature",
    "2m_dewpoint_temperature": "2m_dewpoint_temperature",
}


def month_iter(start=(2001, 1), end=(2024, 12)):
    y, m = start
    while (y, m) <= end:
        yield (y, m)
        m += 1
        if m == 13:
            m, y = 1, y + 1


def find_nested_file(year: int, month: int) -> Path:
    """The actual on-disk nested-batch file holding a (year, month)'s data,
    or None. Searches only the acquisition batch dirs
    (era5_land_*_*/raw/<year>/), ignoring test/ fixtures and the flat
    era5_land_<Y>_<M>.nc convention (checked separately).

    Prefers the plain base filename (<year>_<month>.nc); some months
    (2020-08, 2021-01/04/06/08 — confirmed by the original full audit)
    have no base file at all, only a "_partN" file that actually holds
    the complete month's data under an irregular name — those are found
    by the fallback glob below.
    """
    for batch_dir in sorted(RAW_DIR.glob("era5_land_*_*")):
        year_dir = batch_dir / "raw" / str(year)
        base = year_dir / f"{year:04d}_{month:02d}.nc"
        if base.exists():
            return base
        part_matches = sorted(year_dir.glob(f"{year:04d}_{month:02d}_part*.nc"))
        if part_matches:
            return part_matches[0]
    return None


def build_manifest() -> dict:
    """{(year, month): set(canonical variables present)}"""
    manifest = {}

    with open(OLD_AUDIT_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            y, m = int(row["year"]), int(row["month"])
            present = {canon for col, canon in CSV_COL_TO_CANON.items() if row[col] == "Y"}
            manifest[(y, m)] = present

    # 2006-2010: already verified complete (8/8) by the focused audit.
    for y in range(2006, 2011):
        for m in range(1, 13):
            manifest[(y, m)] = set(CANON8)

    # 2011-01 / 2011-03: my earlier mistaken run added t2m+d2m only.
    for m in (1, 3):
        p = RAW_DIR / raw_filename(2011, m)
        if p.exists():
            import xarray as xr
            ds = xr.open_dataset(p, decode_timedelta=False)
            from ingestion.providers.era5_land_humidity import SHORT_TO_CANON
            manifest[(2011, m)] = {SHORT_TO_CANON[v] for v in ds.data_vars if v in SHORT_TO_CANON}
            ds.close()

    # 2023-2024: known from the prior full audit to hold exactly [t2m, d2m]
    # for all 24 months (loose era5_land_<Y>_<M>.nc files). Cheap existence
    # check, not a re-parse.
    for y in (2023, 2024):
        for m in range(1, 13):
            p = RAW_DIR / raw_filename(y, m)
            if p.exists():
                manifest[(y, m)] = {"2m_temperature", "2m_dewpoint_temperature"}
            else:
                manifest[(y, m)] = set()

    return manifest


def build_actions(manifest: dict) -> list:
    """List of {"year","month","action","missing","existing_path"} — the
    exact, minimal set of CDS operations needed.
    """
    actions = []
    for (y, m) in month_iter():
        present = manifest.get((y, m), set())
        missing = [v for v in CANON8 if v not in present]
        if not missing:
            continue

        flat_path = RAW_DIR / raw_filename(y, m)
        if flat_path.exists():
            actions.append({"year": y, "month": m, "action": "supplement",
                             "missing": missing, "existing_path": str(flat_path)})
            continue

        nested = find_nested_file(y, m)
        if nested is not None:
            actions.append({"year": y, "month": m, "action": "supplement",
                             "missing": missing, "existing_path": str(nested)})
            continue

        # Nothing on disk anywhere for this month -> fresh full-8 request.
        actions.append({"year": y, "month": m, "action": "full_download",
                         "missing": missing, "existing_path": None})
    return actions


def run_action(a: dict, client) -> dict:
    """Executes one queue action, chunking to MAX_VARS_PER_REQUEST-sized
    CDS requests as needed (see chunk_vars()). Returns a single summary
    dict: status is "downloaded" only if every chunk succeeded; otherwise
    the first failing chunk's status/reason, with a "chunks" list of every
    chunk's individual result for transparency. A failure on chunk N
    leaves chunks 1..N-1's data already merged in — never rolled back,
    since each chunk's merge is independently validated before being
    written (see download_and_validate_supplemental_variables).
    """
    y, m = a["year"], a["month"]
    chunk_results = []

    if a["action"] == "full_download":
        groups = chunk_vars(CANON8)  # -> [GROUP_A(6), GROUP_B(2)]
        first_group, rest_groups = groups[0], groups[1:]

        r = download_and_validate_era5_month(y, m, RAW_DIR, client, variables=first_group)
        chunk_results.append({"variables": first_group, "result": r})
        if r["status"] != "downloaded":
            return {**r, "chunks": chunk_results}

        existing_path = RAW_DIR / raw_filename(y, m)
        for group in rest_groups:
            r = download_and_validate_supplemental_variables(
                y, m, RAW_DIR, client, missing_variables=group, existing_path=existing_path,
            )
            chunk_results.append({"variables": group, "result": r})
            if r["status"] not in ("downloaded", "skipped"):
                return {**r, "chunks": chunk_results}
        return {"status": "downloaded", "reason": None, "path": str(existing_path), "chunks": chunk_results}

    # supplement
    existing_path = Path(a["existing_path"])
    for chunk in chunk_vars(a["missing"]):
        r = download_and_validate_supplemental_variables(
            y, m, RAW_DIR, client, missing_variables=chunk, existing_path=existing_path,
        )
        chunk_results.append({"variables": chunk, "result": r})
        if r["status"] not in ("downloaded", "skipped"):
            return {**r, "chunks": chunk_results}
    return {"status": "downloaded", "reason": None, "path": str(existing_path), "chunks": chunk_results}


def main():
    manifest = build_manifest()
    actions = build_actions(manifest)

    full = [a for a in actions if a["action"] == "full_download"]
    supp = [a for a in actions if a["action"] == "supplement"]

    print("=" * 70)
    print("CORRECTED ERA5-LAND 8-VARIABLE ACQUISITION QUEUE")
    print("=" * 70)
    print(f"Total months needing ANY acquisition: {len(actions)}")
    print(f"  Fresh full-8-variable downloads (nothing on disk): {len(full)}")
    print(f"  Supplemental (some variables already present):     {len(supp)}")

    by_missing_count = {}
    for a in supp:
        by_missing_count.setdefault(len(a["missing"]), []).append(a)
    print("\nSupplemental breakdown by # variables missing:")
    for k in sorted(by_missing_count):
        print(f"  missing {k} variable(s): {len(by_missing_count[k])} months "
              f"(e.g. {by_missing_count[k][0]['year']}-{by_missing_count[k][0]['month']:02d} "
              f"needs {by_missing_count[k][0]['missing']})")

    out = Path("data/raw/era5_land_humidity/era5_8var_acquisition_queue.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(actions, f, indent=2)
    print(f"\nQueue written to: {out}")

    print("\n" + "=" * 70)
    print("EXECUTING")
    print("=" * 70)

    import cdsapi
    client = cdsapi.Client(quiet=True, progress=False)

    # Resume support: skip anything already recorded as downloaded/skipped
    # by a prior (possibly interrupted) run of this same script.
    out2 = Path("data/raw/era5_land_humidity/era5_8var_acquisition_results.json")
    results = []
    already_done = set()
    if out2.exists():
        try:
            results = json.load(open(out2, encoding="utf-8"))
            already_done = {r["period"] for r in results if r["result"]["status"] in ("downloaded", "skipped")}
            print(f"Resuming: {len(already_done)} periods already recorded as done, skipping them.")
        except Exception:
            results = []

    for a in actions:
        y, m = a["year"], a["month"]
        label = f"{y}-{m:02d}"
        if label in already_done:
            continue
        try:
            r = run_action(a, client)
        except Exception as exc:
            r = {"status": "failed", "reason": f"unhandled {type(exc).__name__}: {exc}", "path": None}
        print(f"{label} [{a['action']}] -> {r['status']}  {r.get('reason','')}", flush=True)
        results.append({"period": label, **a, "result": r})

        with open(out2, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

    print("\nDone. Results written incrementally to era5_8var_acquisition_results.json", flush=True)


if __name__ == "__main__":
    main()
