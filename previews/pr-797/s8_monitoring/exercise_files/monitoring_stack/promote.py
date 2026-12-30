"""Promote the candidate in an evaluation, in two steps around the deploy.

    uv run python promote.py fetch evaluation.json    # 1. the candidate's checkpoint -> models/model.pth
    # build, push and deploy the API image with it
    uv run python promote.py alias evaluation.json    # 2. move the W&B alias production to the candidate

Both steps first ask the gate again: they change what is live, so they don't trust that whoever called them asked.

``fetch`` downloads the candidate's checkpoint to models/model.pth, where api.dockerfile picks it up, checks that it is
the model version the evaluation measured, and prints that version. In GitHub Actions, it also writes
``model_version=<version>`` to the step's outputs.

``alias`` moves the alias production to the candidate, once the new revision serves it. From then on, the registry
says it is the live model, and reference.py follows it. Moving the alias last means that a failed deploy leaves the
alias where it was: on the model that still answers the requests.

Needs `wandb login` (or WANDB_API_KEY), and only wandb:

    uv run --no-project --with wandb==0.23.0 python promote.py fetch evaluation.json

Environment: WANDB_REGISTRY_MODEL (default: wandb-registry-model/rps-classifier), as in reference.py.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from gate import decide

REGISTRY_MODEL = os.environ.get("WANDB_REGISTRY_MODEL", "wandb-registry-model/rps-classifier")
CHECKPOINT = Path("models/model.pth")


def file_version(path: Path) -> str:
    """The model version of a checkpoint, computed as ``model.load_checkpoint`` does, without loading torch."""
    return "sha-" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def checked_candidate(evaluation: object) -> tuple[str, str]:
    """The candidate's registry artifact and model version, if the gate says promote. Exits otherwise.

    Both come from a file: their form is checked before they are used.
    """
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    candidate, live = evaluation.get("candidate"), evaluation.get("live")
    if decide(candidate, live) != "promote":
        sys.exit("the gate says keep: nothing is promoted")
    artifact_name, version = candidate.get("artifact"), candidate.get("model_version")
    if not isinstance(artifact_name, str) or not re.fullmatch(re.escape(REGISTRY_MODEL) + r":v\d+", artifact_name):
        sys.exit(f"the candidate's artifact must be a version in {REGISTRY_MODEL}, not {artifact_name!r}")
    if not isinstance(version, str) or not re.fullmatch(r"sha-[0-9a-f]{8}", version):
        sys.exit(f"not a model version: {version!r}")
    return artifact_name, version


def fetch(artifact, version: str) -> None:  # noqa: ANN001  (a wandb Artifact; wandb is imported lazily)
    """Download the candidate's checkpoint to CHECKPOINT and check that it is ``version``."""
    with tempfile.TemporaryDirectory() as tmp:
        checkpoints = list(Path(artifact.download(root=tmp)).glob("*.pth"))
        if len(checkpoints) != 1:
            sys.exit(f"expected one .pth file in {artifact.source_name}, found {len(checkpoints)}")
        if file_version(checkpoints[0]) != version:
            sys.exit(
                f"{artifact.source_name} holds {file_version(checkpoints[0])}, but the evaluation measured {version}"
            )
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoints[0], CHECKPOINT)
    print(f"fetched model version {version} to {CHECKPOINT}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a") as f:
            f.write(f"model_version={version}\n")


def move_alias(artifact, version: str) -> None:  # noqa: ANN001
    """Give the candidate the alias production. An alias is on one version at a time: the old live model loses it."""
    if artifact.metadata.get("version") != version:
        sys.exit(f"{artifact.source_name} is model version {artifact.metadata.get('version')}, not {version}")
    artifact.aliases.append("production")
    artifact.save()
    print(f"moved the alias production to {artifact.source_name}: model version {version} is the live model")


def main() -> None:
    """Check the gate, then fetch the candidate or move the alias."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["fetch", "alias"])
    parser.add_argument("evaluation", type=Path, help="the evaluation that train_loop.py wrote")
    args = parser.parse_args()
    try:
        evaluation = json.loads(args.evaluation.read_text())
    except (OSError, ValueError) as err:
        sys.exit(f"could not read {args.evaluation}: {err}")
    artifact_name, version = checked_candidate(evaluation)

    import wandb

    artifact = wandb.Api().artifact(artifact_name, type="model")
    if args.step == "fetch":
        fetch(artifact, version)
    else:
        move_alias(artifact, version)


if __name__ == "__main__":
    main()
