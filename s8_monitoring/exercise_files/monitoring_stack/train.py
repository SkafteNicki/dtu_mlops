"""Train the classifier on batch-000 and save a checkpoint for the API to serve.

    uv run python train.py      # 10 epochs, one to a few minutes on a laptop CPU

The setup is S2's: 64 x 64 images, random flips, rotations and colour changes, Adam with a fixed learning rate. If you
still have the models/model.pth you trained in S2, you can serve that one instead and skip this script.
"""

import argparse
from pathlib import Path

import torch
from dataset import load_batch, load_test_set
from model import MyAwesomeModel, save_checkpoint
from torchvision.transforms import v2

AUGMENT = v2.Compose(
    [v2.RandomHorizontalFlip(), v2.RandomRotation(20), v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)]
)


def evaluate(model: MyAwesomeModel, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy of ``model`` on a set of images."""
    model.eval()
    with torch.no_grad():
        return float((model(images).argmax(1) == labels).float().mean())


def main() -> None:
    """Train, evaluate on the test set and save the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("models/model.pth"))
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


if __name__ == "__main__":
    main()
