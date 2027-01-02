import csv
from pathlib import Path

import torch
import typer
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

CLASSES = ["paper", "rock", "scissors"]
IMAGE_SIZE = 64


class RockPaperScissors(Dataset):
    """Custom dataset for Rock-Paper-Scissors, loaded from the processed tensors."""

    def __init__(self, data_dir: str | Path, train: bool = True) -> None:
        super().__init__()
        split = "train" if train else "test"
        self.data_dir = Path(data_dir)
        self.images = torch.load(self.data_dir / f"{split}_images.pt")
        self.targets = torch.load(self.data_dir / f"{split}_target.pt")
        self.transform = (
            v2.Compose(
                [
                    v2.RandomHorizontalFlip(),
                    v2.RandomRotation(20),
                    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                ]
            )
            if train
            else None
        )

    def __len__(self) -> int:
        """Return the length of the dataset."""
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a given sample from the dataset."""
        image = self.images[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image.float() / 255, self.targets[idx]


def load_image(path: Path) -> torch.Tensor:
    """Load an image as a uint8 tensor of shape [3, IMAGE_SIZE, IMAGE_SIZE]."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = ImageOps.fit(img, (IMAGE_SIZE, IMAGE_SIZE))
    return pil_to_tensor(img)


def preprocess_data(raw_dir: str, processed_dir: str) -> None:
    """Process raw data and save it to processed directory."""
    raw, processed = Path(raw_dir), Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)

    # The training data is every batch that has labels: batch-000 at first, more batches as the dataset grows
    train_paths, train_target = [], []
    for labels_file in sorted((raw / "labels").glob("*/labels.csv")):
        with open(labels_file) as f:
            rows = list(csv.DictReader(f))
        batch = labels_file.parent.name
        train_paths += [raw / "images" / batch / Path(row["image"]).name for row in rows]
        train_target += [CLASSES.index(row["label"]) for row in rows]
    train_target = torch.tensor(train_target)

    test_paths, test_target = [], []
    for label, name in enumerate(CLASSES):
        files = sorted((raw / "test" / name).glob("*.png"))
        test_paths += files
        test_target += [label] * len(files)
    test_target = torch.tensor(test_target)

    train_images = torch.stack([load_image(p) for p in train_paths])
    test_images = torch.stack([load_image(p) for p in test_paths])

    torch.save(train_images, processed / "train_images.pt")
    torch.save(train_target, processed / "train_target.pt")
    torch.save(test_images, processed / "test_images.pt")
    torch.save(test_target, processed / "test_target.pt")


def rock_paper_scissors() -> tuple[RockPaperScissors, RockPaperScissors]:
    """Return train and test datasets for Rock-Paper-Scissors."""
    return RockPaperScissors("data/processed", train=True), RockPaperScissors("data/processed", train=False)


if __name__ == "__main__":
    typer.run(preprocess_data)
