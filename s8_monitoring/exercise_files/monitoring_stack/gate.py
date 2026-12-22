"""The promotion gate: does the candidate model replace the live model? A pure function, and a small CLI around it.

    uv run python gate.py evaluation.json

Fill in the two TODOs, then run the tests: change the import in test_gate.py from gate_solution to gate, and
`uv run pytest test_gate.py`. gate_solution.py is the filled-in version.

``decide`` compares the holdout metrics of the candidate and the live model and returns "promote" or "keep". It reads
no files and calls no services, so it is easy to test (test_gate.py) and the same in every place it runs: on your
laptop, and in the workflow. The CLI reads the evaluation that train_loop.py wrote, prints the decision with a reason,
and, in GitHub Actions, writes ``decision=<promote|keep>`` to the step's outputs ($GITHUB_OUTPUT).

The CLI exits 0 for both decisions, and also when the file is missing or broken: then the decision is "keep". Whoever
calls it only has to branch on the decision.
"""

import json
import math  # noqa: F401  (you need it for TODO 1)
import os
import sys
from pathlib import Path

# The candidate must beat the live model by more than this on the holdout set. With 30 photos, one photo is 0.033 of
# accuracy, and a model's accuracy on 30 photos easily moves by a photo or two by chance: 0.05 asks for 2 photos more.
MIN_GAIN = 0.05


def valid(metrics: object) -> bool:
    """Whether ``metrics`` is ``{"accuracy": float in [0, 1], "n": int > 0, ...}``. Other keys are ignored."""
    # TODO 1: return True only if ``metrics`` is a dict whose "accuracy" is a finite number between 0 and 1 and whose
    #   "n" is a whole number above 0. The evaluation file is not trusted: anything else (None, a string, a missing
    #   key, NaN) must give False. Careful: in Python, True and False are ints, so isinstance(True, int) is True.
    #   https://docs.python.org/3/library/math.html#math.isfinite
    raise NotImplementedError


def decide(candidate: dict | None, live: dict | None) -> str:
    """Promote only if both metrics are valid, come from the same holdout size, and the candidate is clearly better."""
    # TODO 2: return "promote" or "keep". Keep the live model when either metrics dict is not valid, when the two were
    #   measured on a different number of holdout images, and when the candidate is not better than the live model
    #   by more than MIN_GAIN. Equal is not better.
    raise NotImplementedError


def reason(candidate: dict | None, live: dict | None, decision: str) -> str:
    """One line that says why, for the log."""
    if not valid(candidate):
        return "the candidate's metrics are missing or invalid"
    if not valid(live):
        return "the live model's metrics are missing or invalid"
    if candidate["n"] != live["n"]:
        return f"the two models were evaluated on different holdout sizes ({candidate['n']} and {live['n']})"
    compare = "beats" if decision == "promote" else "does not beat"
    return (
        f"candidate {candidate['accuracy']:.3f} {compare} live {live['accuracy']:.3f} + {MIN_GAIN} "
        f"on {candidate['n']} holdout images"
    )


def main() -> None:
    """Read the evaluation, decide, print the decision and report it to GitHub Actions."""
    if len(sys.argv) != 2:  # noqa: PLR2004
        sys.exit(f"usage: python {Path(sys.argv[0]).name} evaluation.json")
    try:
        evaluation = json.loads(Path(sys.argv[1]).read_text())
    except (OSError, ValueError) as err:
        evaluation = {}
        print(f"could not read {sys.argv[1]}: {err}")
    if not isinstance(evaluation, dict):  # the file is not trusted: it could hold a list, a string, anything
        evaluation = {}
    candidate, live = evaluation.get("candidate"), evaluation.get("live")
    decision = decide(candidate, live)
    print(f"decision: {decision} ({reason(candidate, live, decision)})")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a") as f:
            f.write(f"decision={decision}\n")


if __name__ == "__main__":
    main()
