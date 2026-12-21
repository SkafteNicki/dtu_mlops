"""Find the reference data of the live model through its lineage, and store what the drift job needs to know about it.

    uv run python reference.py --storage storage            # next to a local window
    uv run python reference.py --storage gs://<bucket>      # next to the window in the cloud

1. The alias ``production`` in the W&B registry says which model is live.
2. The model's lineage says which run logged it and which dataset that run used. That training data is the reference
   data.
3. The script runs the live model over the reference data and stores the image features, the predicted classes and
   the confidences in <storage>/reference-features/<model version>.npz, where the drift job finds them.

Run it again whenever the alias moves to another model. It needs `wandb login`; the drift job does not.

Environment: STORAGE_URI (as the API's), WANDB_REGISTRY_MODEL (default: wandb-registry-model/rps-classifier).
"""

import argparse
import os
from pathlib import Path

import torch
from drift import image_features
from model import MyAwesomeModel, load_checkpoint
from window import Reference, write_reference

REGISTRY_MODEL = os.environ.get("WANDB_REGISTRY_MODEL", "wandb-registry-model/rps-classifier")
# The training split in the dataset the training run used: {"images": uint8 N x 3 x 64 x 64, "labels": int64 N}.
TRAINING_SPLIT = "train.pt"


def find_live_model(alias: str = "production") -> tuple[Path, Path]:
    """Download the live model's checkpoint and the training split it was trained on, found through its lineage."""
    import wandb

    model_artifact = wandb.Api().artifact(f"{REGISTRY_MODEL}:{alias}", type="model")
    run = model_artifact.logged_by()
    datasets = [a for a in run.used_artifacts() if a.type == "dataset"]
    if len(datasets) != 1:
        msg = f"run {run.name} used {len(datasets)} dataset artifacts; expected exactly one, its training data"
        raise SystemExit(msg)
    print(f"{REGISTRY_MODEL}:{alias} is {model_artifact.source_name}, logged by run {run.name} ({run.url})")
    print(f"that run was trained on {datasets[0].source_name}: the reference data")
    checkpoints = list(Path(model_artifact.download()).glob("*.pth"))
    if len(checkpoints) != 1:
        msg = f"expected one .pth file in {model_artifact.source_name}, found {len(checkpoints)}"
        raise SystemExit(msg)
    return checkpoints[0], Path(datasets[0].download()) / TRAINING_SPLIT


def compute_reference(model: MyAwesomeModel, images: torch.Tensor) -> Reference:
    """Features, predicted classes and confidences of the reference images (uint8 N x 3 x H x W)."""
    x = images.float() / 255  # the same scaling as dataset.preprocess, so the features are computed identically
    with torch.no_grad():
        probs = torch.cat([model(batch).softmax(1) for batch in x.split(256)])
    confidence, predicted = probs.max(1)
    return Reference(image_features(x.numpy()), predicted.numpy(), confidence.numpy())


def main() -> None:
    """Resolve the live model, compute its reference and store it next to the window."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage", default=os.environ.get("STORAGE_URI"), help="a folder or gs://<bucket>")
    parser.add_argument("--alias", default="production", help="the registry alias of the live model")
    args = parser.parse_args()
    if not args.storage:
        parser.error("set --storage or STORAGE_URI")

    checkpoint, training_split = find_live_model(args.alias)
    model, version = load_checkpoint(checkpoint)
    images = torch.load(training_split, weights_only=True)["images"]
    path = write_reference(args.storage, version, compute_reference(model, images))
    print(f"reference data of model version {version}: {len(images)} images, stored in {path}")


if __name__ == "__main__":
    main()
