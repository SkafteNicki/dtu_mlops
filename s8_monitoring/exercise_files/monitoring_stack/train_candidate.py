"""Train a candidate model: the S2 recipe on batch-000, with a few of your own labelled phone photos mixed in.

    uv run python train_candidate.py --photos photos/train --out models/v2.pth      # a few minutes on a laptop CPU

The photos folder has one subfolder per class, like the test set: photos/train/rock/*.jpg, photos/train/paper/*.jpg and
photos/train/scissors/*.jpg. About 5 photos per class are enough to take a model from chance level on real photos to
above 90%. Keep the photos you use here apart from the ones you later send as traffic, otherwise you measure the
candidate on its own training data.

The candidate is retrained from scratch rather than fine-tuned from the live model: the live model is so sure that every
photo is "rock" that a few epochs of fine-tuning barely move it. If Closing the loop already trained a candidate for
you, serve that checkpoint as v2 instead and skip this script.
"""

import argparse
from pathlib import Path

import torch
from dataset import CLASSES, image_files, load_batch, load_test_set, preprocess
from model import MyAwesomeModel, save_checkpoint
from PIL import Image
from train import AUGMENT, evaluate


def load_photos(folder: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Photos in ``folder/<class>/``: (images N x 3 x H x W, labels N)."""
    images, labels = [], []
    for k, name in enumerate(CLASSES):
        for path in image_files(Path(folder) / name):
            with Image.open(path) as img:
                images.append(preprocess(img))
            labels.append(k)
    if not images:
        msg = f"no photos in {folder}/<class>/: see the docstring of train_candidate.py"
        raise SystemExit(msg)
    return torch.stack(images), torch.tensor(labels)


def main() -> None:
    """Train on batch-000 plus the photos, evaluate on the test set and save the candidate."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=Path("photos/train"))
    parser.add_argument("--out", type=Path, default=Path("models/v2.pth"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=40, help="how often each photo is repeated per epoch")
    args = parser.parse_args()

    torch.manual_seed(0)
    x_cgi, y_cgi = load_batch("batch-000")
    x_photo, y_photo = load_photos(args.photos)
    x_test, y_test = load_test_set()
    print(f"training on {len(x_cgi)} images and {len(x_photo)} photos (x{args.repeat}), testing on {len(x_test)}")

    # The photos are few, so they are repeated: every pass sees them with a different augmentation, and together
    # they make up a few percent of each epoch instead of well below one.
    x_train = torch.cat([x_cgi, x_photo.repeat(args.repeat, 1, 1, 1)])
    y_train = torch.cat([y_cgi, y_photo.repeat(args.repeat)])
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
        test_acc, photo_acc = evaluate(model, x_test, y_test), evaluate(model, x_photo, y_photo)
        print(f"epoch {epoch + 1}: test accuracy {test_acc:.3f}, accuracy on the training photos {photo_acc:.3f}")

    save_checkpoint(model, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
