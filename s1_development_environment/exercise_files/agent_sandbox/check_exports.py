"""Check that every public function in `metrics.py` is exported in `agent_sandbox.__all__`.

Run it with `uv run check_exports.py`.
"""

import inspect
import sys

import agent_sandbox
from agent_sandbox import metrics


def main() -> None:
    """Exit with an error if a public metric is missing from `__all__`."""
    functions = {
        name
        for name, obj in inspect.getmembers(metrics, inspect.isfunction)
        if obj.__module__ == metrics.__name__ and not name.startswith("_")
    }
    exported = set(getattr(agent_sandbox, "__all__", []))
    missing = sorted(functions - exported)
    if missing:
        print(f"Not exported in agent_sandbox.__all__: {', '.join(missing)}")
        sys.exit(1)
    print(f"All {len(functions)} public functions are exported.")


if __name__ == "__main__":
    main()
