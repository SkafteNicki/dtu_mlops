"""Scale the numbers given on the command line, for example `uv run python -m agent_safety 1 2 3`."""

import sys

from agent_safety.scaling import min_max_scale


def main() -> None:
    """Print the scaled values of the command line arguments."""
    print(min_max_scale([float(arg) for arg in sys.argv[1:]]))


if __name__ == "__main__":
    main()
