"""Train a candidate model: the live model, fine-tuned on batch-000 plus a few of your own labelled phone photos.

    uv run python train_candidate.py --live models/v1.pth --photos photos/train --out models/v2.pth

The photos folder has one subfolder per class, like the test set: photos/train/rock/*.jpg, photos/train/paper/*.jpg and
photos/train/scissors/*.jpg. About 5 photos per class are enough to move a model trained only on the computer-generated
images from chance level to above 90% on real photos. Keep the photos you use here apart from the ones you later send as
traffic, otherwise you measure the candidate on its own training data.

If Closing the loop already trained a candidate for you, serve that checkpoint as v2 instead and skip this script.
"""

import argparse
from pathlib import Path

import torch
from dataset import CLASSES, image_files, load_batch, load_test_set, preprocess
from model import load_checkpoint, save_checkpoint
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
    """Fine-tune the live model and save the candidate."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", type=Path, default=Path("models/v1.pth"), help="the checkpoint to start from")
    parser.add_argument("--photos", type=Path, default=Path("photos/train"))
    parser.add_argument("--out", type=Path, default=Path("models/v2.pth"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=10, help="how often each photo is repeated per epoch")
    args = parser.parse_args()

    torch.manual_seed(0)
    model, version = load_checkpoint(args.live)
    x_cgi, y_cgi = load_batch("batch-000")
    x_photo, y_photo = load_photos(args.photos)
    x_test, y_test = load_test_set()
    print(f"fine-tuning {version} on {len(x_cgi)} images and {len(x_photo)} photos (x{args.repeat})")

    # The photos are few, so they are repeated: every pass then sees them with a different augmentation.
    x_train = torch.cat([x_cgi, x_photo.repeat(args.repeat, 1, 1, 1)])
    y_train = torch.cat([y_cgi, y_photo.repeat(args.repeat)])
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
