"""
Parallel variant of acquire_era5_8var_queue.py: same manifest/queue/
run_action logic (reused, not duplicated), but distributes the remaining
work across N CDS accounts (N cdsapi.Client instances, one per
.cdsapirc-style credentials file) instead of one.

Each account gets its own server-side CDS queue slot, so running one
in-flight request per account concurrently is a safe way to get an
~Nx speedup without exceeding any single account's concurrency limit
(the existing single-account default elsewhere in this project is 3
concurrent requests; here each account does 1 at a time, N accounts at
once).

Credentials files (not committed, not printed): C:\\Users\\<user>\\.cdsapirc,
.cdsapirc1, .cdsapirc2, .cdsapirc3 — each a standard two-line
`url:`/`key:` file. Read directly and passed to cdsapi.Client(url=, key=)
so the shared ~/.cdsapirc is never modified and no key is ever written to
a log or result file.
"""
import json
import os
import threading
from pathlib import Path

from scripts.acquire_era5_8var_queue import (
    build_actions,
    build_manifest,
    run_action,
)

CREDENTIAL_FILES = [
    Path.home() / ".cdsapirc",
    Path.home() / ".cdsapirc1",
    Path.home() / ".cdsapirc2",
    Path.home() / ".cdsapirc3",
    Path.home() / ".cdsapirc4",
]

RESULTS_PATH = Path("data/raw/era5_land_humidity/era5_8var_acquisition_results.json")


def load_clients() -> list:
    """Loads every usable account, excluding any whose filename stem is
    listed in the ERA5_SKIP_ACCOUNTS env var (comma-separated, e.g.
    "ERA5_SKIP_ACCOUNTS=.cdsapirc2" to skip an account that hasn't
    accepted the CDS licence yet — confirmed by a live 403 "required
    licences not accepted" error, not guessed).
    """
    import cdsapi

    skip = {s.strip() for s in os.environ.get("ERA5_SKIP_ACCOUNTS", "").split(",") if s.strip()}

    clients = []
    for path in CREDENTIAL_FILES:
        if path.name in skip:
            print(f"SKIPPING {path} (ERA5_SKIP_ACCOUNTS)")
            continue
        if not path.exists():
            print(f"WARNING: {path} not found, skipping that account")
            continue
        url = key = None
        for line in path.read_text().splitlines():
            if line.lower().startswith("url"):
                url = line.split(":", 1)[1].strip()
            elif line.lower().startswith("key"):
                key = line.split(":", 1)[1].strip()
        if not url or not key:
            print(f"WARNING: {path} missing url/key, skipping that account")
            continue
        clients.append(cdsapi.Client(url=url, key=key, quiet=True, progress=False))
    return clients


def main():
    clients = load_clients()
    if not clients:
        print("No usable CDS credential files found — aborting.")
        return
    print(f"Loaded {len(clients)} CDS account(s) for parallel acquisition "
          f"(never printing key values).")

    manifest = build_manifest()
    actions = build_actions(manifest)

    results = []
    already_done = set()
    if RESULTS_PATH.exists():
        try:
            results = json.load(open(RESULTS_PATH, encoding="utf-8"))
            already_done = {r["period"] for r in results if r["result"]["status"] in ("downloaded", "skipped")}
        except Exception:
            results = []
    print(f"Resuming: {len(already_done)} periods already done, skipping them.")

    remaining = [a for a in actions
                 if f"{a['year']}-{a['month']:02d}" not in already_done]
    print(f"Remaining to acquire: {len(remaining)} months, "
          f"distributing across {len(clients)} accounts.")

    lock = threading.Lock()

    def record(label: str, a: dict, r: dict) -> None:
        print(f"{label} [{a['action']}] -> {r['status']}  {r.get('reason', '')}", flush=True)
        with lock:
            results.append({"period": label, **a, "result": r})
            with open(RESULTS_PATH, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, default=str)

    def account_worker(client, my_actions: list) -> None:
        # Each account processes its own slice SEQUENTIALLY — guarantees
        # exactly one in-flight CDS request per account at any time,
        # rather than relying on thread-scheduling luck to avoid two
        # concurrent requests landing on the same account.
        for a in my_actions:
            y, m = a["year"], a["month"]
            label = f"{y}-{m:02d}"
            try:
                r = run_action(a, client)
            except Exception as exc:
                r = {"status": "failed", "reason": f"unhandled {type(exc).__name__}: {exc}", "path": None}
            record(label, a, r)

    # Partition `remaining` round-robin so each account's slice is
    # processed strictly in order by its own dedicated thread.
    slices = [remaining[i::len(clients)] for i in range(len(clients))]
    for i, s in enumerate(slices):
        print(f"Account {i}: {len(s)} months assigned")

    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(max_workers=len(clients)) as pool:
        futures = [pool.submit(account_worker, clients[i], slices[i]) for i in range(len(clients))]
        for fut in cf.as_completed(futures):
            fut.result()

    print("\nDone. Results written incrementally to", RESULTS_PATH)


if __name__ == "__main__":
    main()
