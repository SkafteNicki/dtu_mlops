from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt  # only needed for plotting
import torch
from mpl_toolkits.axes_grid1 import ImageGrid  # only needed for plotting
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

DATA_PATH = Path("data/rps")
CLASSES = ["paper", "rock", "scissors"]
IMAGE_SIZE = 64


def load_image(path: Path) -> torch.Tensor:
    """Load an image as a uint8 tensor of shape [3, IMAGE_SIZE, IMAGE_SIZE]."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos store their rotation in EXIF
        img = ImageOps.fit(img, (IMAGE_SIZE, IMAGE_SIZE))  # crop the centre square, then resize
    return pil_to_tensor(img)


class RockPaperScissors(Dataset):
    """Images and labels kept in memory, with an optional transform applied to each image."""

    def __init__(self, images: torch.Tensor, targets: torch.Tensor, transform: v2.Transform | None = None) -> None:
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return image and label at index `idx`."""
        image = self.images[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image.float() / 255, self.targets[idx]


def rock_paper_scissors() -> tuple[RockPaperScissors, RockPaperScissors]:
    """Return train and test datasets for Rock-Paper-Scissors."""
    with open(DATA_PATH / "labels" / "batch-000" / "labels.csv") as f:
        rows = list(csv.DictReader(f))
    # the `image` column holds the path the image gets later in the course, only the file name matters here
    train_paths = [DATA_PATH / "images" / "batch-000" / Path(row["image"]).name for row in rows]
    train_target = torch.tensor([CLASSES.index(row["label"]) for row in rows])

    test_paths, test_target = [], []
    for label, name in enumerate(CLASSES):
        files = sorted((DATA_PATH / "test" / name).glob("*.png"))
        test_paths += files
        test_target += [label] * len(files)
    test_target = torch.tensor(test_target)

    train_images = torch.stack([load_image(p) for p in train_paths])
    test_images = torch.stack([load_image(p) for p in test_paths])

    augment = v2.Compose(
        [
            v2.RandomHorizontalFlip(),
            v2.RandomRotation(20),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    )
    train_set = RockPaperScissors(train_images, train_target, transform=augment)
    test_set = RockPaperScissors(test_images, test_target)
    return train_set, test_set


def show_image_and_target(images: torch.Tensor, target: torch.Tensor) -> None:
    """Plot images and their labels in a grid."""
    row_col = int(len(images) ** 0.5)
    fig = plt.figure(figsize=(10.0, 10.0))
    grid = ImageGrid(fig, 111, nrows_ncols=(row_col, row_col), axes_pad=0.3)
    for ax, im, label in zip(grid, images, target):
        ax.imshow(im.permute(1, 2, 0).numpy())  # matplotlib wants channels last: [H, W, C]
        ax.set_title(f"Label: {CLASSES[label]}")
        ax.axis("off")
    plt.show()


if __name__ == "__main__":
    train_set, test_set = rock_paper_scissors()
    print(f"Size of training set: {len(train_set)}")
    print(f"Size of test set: {len(test_set)}")
    print(f"Shape of a training point {(train_set[0][0].shape, train_set[0][1].shape)}")
    print(f"Shape of a test point {(test_set[0][0].shape, test_set[0][1].shape)}")
    idx = torch.randperm(len(train_set))[:25]
    show_image_and_target(train_set.images[idx], train_set.targets[idx])
