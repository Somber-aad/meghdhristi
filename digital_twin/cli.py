"""CLI demo: python -m digital_twin.cli <bootstrap | show> [unit_id]"""
import json
import sys

from digital_twin.bootstrap import run as bootstrap_run
from digital_twin.state import TwinState


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m digital_twin.cli <bootstrap | show> [unit_id]")
        sys.exit(1)

    command = sys.argv[1]

    if command == "bootstrap":
        print(json.dumps(bootstrap_run(), indent=2, default=str))
        return

    if command == "show":
        unit_id = sys.argv[2] if len(sys.argv) > 2 else "greater_mumbai_aoi"
        with TwinState() as twin:
            state = twin.get_full_twin_state(unit_id)
        if state is None:
            print(f"No such spatial unit: {unit_id}")
            sys.exit(1)
        print(json.dumps(state, indent=2, default=str))
        return

    print(f"Unknown command: {command}")
    sys.exit(1)


if __name__ == "__main__":
    main()
