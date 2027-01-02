"""Train the classifier on batch-000 and save a checkpoint for the API to serve.

    uv run python train.py            # 10 epochs, one to a few minutes on a laptop CPU
    uv run python train.py --wandb    # and record in W&B what it was trained on, and make it the live model

The setup is S2's: 64 x 64 images, random flips, rotations and colour changes, Adam with a fixed learning rate. If you
still have the models/model.pth you trained in S2, you can serve that one instead and skip this script.
"""

import argparse
import os
import tempfile
from pathlib import Path

import torch
from dataset import CLASSES, load_batch, load_test_set
from model import MyAwesomeModel, load_checkpoint, save_checkpoint
from torchvision.transforms import v2

AUGMENT = v2.Compose(
    [v2.RandomHorizontalFlip(), v2.RandomRotation(20), v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)]
)


def evaluate(model: MyAwesomeModel, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy of ``model`` on a set of images."""
    model.eval()
    with torch.no_grad():
        return float((model(images).argmax(1) == labels).float().mean())


def log_to_wandb(images: torch.Tensor, labels: torch.Tensor, checkpoint: Path, accuracy: float) -> None:
    """Record the lineage in W&B: this run used this training data and produced this model, which is now live.

    The training data is stored as 64 x 64 images, ``{"images": uint8 N x 3 x 64 x 64, "labels": int64 N}`` in a file
    train.pt, the same form as the training split pipeline.py builds in Closing the loop. The model goes into the W&B
    registry with the alias ``production``: Data drifting finds its reference data from there.
    """
    import wandb

    with wandb.init(project=os.environ.get("WANDB_PROJECT", "s8-monitoring"), job_type="train") as run:
        data = wandb.Artifact("rps-training-data", type="dataset", metadata={"rows": len(images), "classes": CLASSES})
        with tempfile.TemporaryDirectory() as tmp:
            torch.save({"images": images.mul(255).round().to(torch.uint8), "labels": labels}, Path(tmp) / "train.pt")
            data.add_file(str(Path(tmp) / "train.pt"))
            run.use_artifact(data)  # an input of this run: the edge from the data to the model in the lineage
        _, version = load_checkpoint(checkpoint)
        model = wandb.Artifact("rps-classifier", type="model", metadata={"test_accuracy": accuracy, "version": version})
        model.add_file(str(checkpoint))
        run.log_artifact(model)
        run.link_artifact(model, "wandb-registry-model/rps-classifier", aliases=["production"])
        print(f"logged model version {version} to W&B and gave it the alias production")


def main() -> None:
    """Train, evaluate on the test set and save the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("models/model.pth"))
    parser.add_argument("--wandb", action="store_true", help="log the data and the model to W&B (Data drifting)")
    args = parser.parse_args()

    torch.manual_seed(0)
    x_train, y_train = load_batch("batch-000")
    x_test, y_test = load_test_set()
    print(f"training on {len(x_train)} images, testing on {len(x_test)}")

    model = MyAwesomeModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(args.epochs):
        model.train()
        for batch in torch.randperm(len(x_train)).split(args.batch_size):
            images = torch.stack([AUGMENT(img) for img in x_train[batch]])
            optimizer.zero_grad()
            loss_fn(model(images), y_train[batch]).backward()
            optimizer.step()
        print(f"epoch {epoch + 1}: test accuracy {evaluate(model, x_test, y_test):.3f}", flush=True)

    save_checkpoint(model, args.out)
    print(f"saved {args.out}")
    if args.wandb:
        log_to_wandb(x_train, y_train, args.out, evaluate(model, x_test, y_test))


if __name__ == "__main__":
    main()
