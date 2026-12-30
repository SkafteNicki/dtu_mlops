"""Compare the gold data of the last two builds in W&B: one on your machine and one in a container, for example.

uv run --env-file .env compare_gold.py
"""

import os
import sys
from pathlib import Path

import torch
import wandb


def last_builds(api: wandb.Api, project: str) -> list[tuple]:
    """The last two runs that logged gold, the newest first, each with its gold artifact."""
    builds = []
    for run in api.runs(project, filters={"jobType": "build-gold"}, order="-created_at"):
        builds += [(run, artifact) for artifact in run.logged_artifacts() if artifact.name.startswith("rps-gold:")]
        if len(builds) == 2:
            return builds
    sys.exit(f"{project} has {len(builds)} builds with gold, and we need two")


def main() -> None:
    """Show both builds. If their digests differ, say which splits have other tensors."""
    builds = last_builds(wandb.Api(), os.environ.get("WANDB_PROJECT", "rock_paper_scissors"))
    for run, gold in builds:
        system = (run.metadata or {}).get("os", "unknown system")
        print(f"{run.created_at}, commit {(run.commit or 'unknown')[:7]}, {system}")
        print(f"    {gold.name} {gold.digest}")
    if builds[0][1].digest == builds[1][1].digest:
        print("the same gold")
        return

    new, old = (Path(gold.download()) for _, gold in builds)
    for split in ["train", "val", "test"]:
        a, b = torch.load(new / f"{split}.pt"), torch.load(old / f"{split}.pt")
        same = all(torch.equal(a[key], b[key]) for key in ["images", "labels"])
        print(f"{split}: {'same' if same else 'other'} tensors, {len(a['labels'])} and {len(b['labels'])} images")
    sys.exit("not the same gold")


if __name__ == "__main__":
    main()
