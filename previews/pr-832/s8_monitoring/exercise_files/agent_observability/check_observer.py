"""Check the numbers your observer finds in the made-up history, without asking the agent.

Your observer prints a JSON object, and you pipe it into this script together with the harness it read:

    <your observer> | uv run check_observer.py opencode
"""

import json
import sys

from make_history import MODELS, build_history, totals


def main() -> None:
    """Compare each number with what was put into the history, and exit with 1 if one is missing or wrong."""
    if len(sys.argv) != 2 or sys.argv[1] not in MODELS:
        sys.exit(f"Usage: <your observer> | uv run check_observer.py {{{','.join(MODELS)}}}")
    found = json.load(sys.stdin)
    wrong = 0
    for name, expected in totals(build_history(), sys.argv[1]).items():
        value = found.get(name)
        if value == expected:
            verdict = "ok"
        elif value is None:
            verdict = "missing"
        elif not isinstance(value, int | float):
            verdict = "wrong: should be a single number"
        else:
            verdict = f"wrong: {value / expected:.2f} times the right number" if expected else "wrong: should be 0"
        wrong += verdict != "ok"
        print(f"{name:<18} {verdict}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
