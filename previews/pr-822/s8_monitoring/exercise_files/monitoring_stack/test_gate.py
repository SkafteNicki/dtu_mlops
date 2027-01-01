"""Tests for the promotion gate: fast, offline, no files other than a temporary folder.

    uv run pytest s8_monitoring/exercise_files/monitoring_stack/test_gate.py

To test your own gate.py, change the import below from gate_solution to gate.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from gate_solution import MIN_GAIN, decide

HERE = Path(__file__).parent


def metrics(accuracy: object, n: object = 30) -> dict:
    """Holdout metrics as train_loop.py writes them, plus a key the gate must ignore."""
    return {"accuracy": accuracy, "n": n, "model_version": "sha-0123abcd"}


def test_a_clearly_better_candidate_is_promoted() -> None:
    """A candidate that beats the live model by more than MIN_GAIN is promoted."""
    assert decide(metrics(0.9), metrics(0.4)) == "promote"


def test_a_worse_candidate_is_kept() -> None:
    """A candidate that is worse than the live model is not promoted."""
    assert decide(metrics(0.4), metrics(0.9)) == "keep"


def test_an_equal_candidate_is_kept() -> None:
    """Equal is not better: the live model stays."""
    assert decide(metrics(0.7), metrics(0.7)) == "keep"


def test_a_gain_within_min_gain_is_kept() -> None:
    """A gain of less than MIN_GAIN can be chance on a small holdout set: the live model stays."""
    assert decide(metrics(0.7 + MIN_GAIN / 2), metrics(0.7)) == "keep"
    assert decide(metrics(0.7 + 2 * MIN_GAIN), metrics(0.7)) == "promote"


@pytest.mark.parametrize("side", ["candidate", "live"])
@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"accuracy": 0.9},
        {"n": 30},
        metrics(None),
        metrics("0.9"),
        metrics(True),
        metrics(float("nan")),
        metrics(float("inf")),
        metrics(1.5),
        metrics(-0.1),
        metrics(0.9, n=0),
        metrics(0.9, n=-30),
        metrics(0.9, n=30.0),
        metrics(0.9, n=True),
        metrics(0.9, n="30"),
        [0.9, 30],
        "promote",
    ],
)
def test_missing_or_invalid_metrics_keep_the_live_model(side: str, bad: object) -> None:
    """Metrics that are missing, of the wrong type or out of range never promote anything."""
    good = metrics(1.0) if side == "live" else metrics(0.0)  # the other side would lose clearly if it were valid
    candidate, live = (bad, good) if side == "candidate" else (good, bad)
    assert decide(candidate, live) == "keep"


def test_metrics_from_different_holdout_sizes_are_not_compared() -> None:
    """Accuracies on two different holdout sets can't be compared."""
    assert decide(metrics(0.9, n=30), metrics(0.4, n=29)) == "keep"


def run_cli(tmp_path: Path, content: str | None) -> tuple[subprocess.CompletedProcess, str]:
    """Run the gate's CLI on a file with ``content`` (None: no file), as the workflow does. Returns its outputs too."""
    evaluation, output = tmp_path / "evaluation.json", tmp_path / "github_output"
    if content is not None:
        evaluation.write_text(content)
    result = subprocess.run(
        [sys.executable, str(HERE / "gate_solution.py"), str(evaluation)],
        env={"GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
        check=False,
    )
    return result, output.read_text()


def test_cli_reports_the_decision_to_github_actions(tmp_path: Path) -> None:
    """The CLI exits 0 and writes decision=promote to $GITHUB_OUTPUT."""
    evaluation = {"holdout": {"n": 30}, "candidate": metrics(0.9), "live": metrics(0.4)}
    result, output = run_cli(tmp_path, json.dumps(evaluation))
    assert result.returncode == 0
    assert output == "decision=promote\n"
    assert "promote" in result.stdout


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]", '{"candidate": {"accuracy": 0.9}}'])
def test_cli_keeps_the_live_model_when_the_evaluation_is_unusable(tmp_path: Path, content: str | None) -> None:
    """A missing or broken evaluation file means keep, with exit code 0."""
    result, output = run_cli(tmp_path, content)
    assert result.returncode == 0
    assert output == "decision=keep\n"
