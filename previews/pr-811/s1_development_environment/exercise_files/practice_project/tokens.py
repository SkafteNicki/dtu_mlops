"""Summarise the token usage of an `opencode run --format json` call.

Pipe the JSON output of opencode into this script: `opencode run --format json "Say hi" | uv run tokens.py`
"""

import json
import sys


def main() -> None:
    """Print the token usage of every model call (step) in the run."""
    print(f"{'step':>4} {'input':>8} {'cache read':>11} {'cache write':>12} {'output':>7} {'reasoning':>10}")
    total_output = 0
    step = 0
    for line in sys.stdin:
        line = line.strip()
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") != "step_finish":
            continue
        tokens = event["part"]["tokens"]
        cache = tokens.get("cache", {})
        total_output += tokens["output"]
        step += 1
        print(
            f"{step:>4} {tokens['input']:>8} {cache.get('read', 0):>11} {cache.get('write', 0):>12} "
            f"{tokens['output']:>7} {tokens.get('reasoning', 0):>10}"
        )
        context = tokens["input"] + cache.get("read", 0) + cache.get("write", 0)
        print(f"     -> context sent to the model in this step: {context} tokens")
    print(f"total output tokens: {total_output}")


if __name__ == "__main__":
    main()
