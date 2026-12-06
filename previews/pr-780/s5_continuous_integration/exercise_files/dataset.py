from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.utils.data import Dataset

if TYPE_CHECKING:
    import torchvision.transforms.v2 as transforms

CLASSES = ["paper", "rock", "scissors"]


class RockPaperScissors(Dataset):
    """Rock-Paper-Scissors dataset for PyTorch, loaded from the processed tensors.

    Args:
        data_folder: Path to the folder with the processed tensors.
        train: Whether to load training or test data.
        img_transform: Image transformation to apply.
        target_transform: Target transformation to apply.
    """

    name: str = "Rock-Paper-Scissors"

    def __init__(
        self,
        data_folder: str = "data/processed",
        train: bool = True,
        img_transform: transforms.Transform | None = None,
        target_transform: transforms.Transform | None = None,
    ) -> None:
        super().__init__()
        self.data_folder = Path(data_folder)
        self.train = train
        self.img_transform = img_transform
        self.target_transform = target_transform
        self.load_data()

    def load_data(self) -> None:
        """Load images (uint8, shape [N, 3, 64, 64]) and targets from disk."""
        split = "train" if self.train else "test"
        self.images = torch.load(self.data_folder / f"{split}_images.pt")
        self.target = torch.load(self.data_folder / f"{split}_target.pt")

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        """Return image (float in [0, 1]) and target tensor."""
        img, target = self.images[idx], self.target[idx]
        if self.img_transform:
            img = self.img_transform(img)
        if self.target_transform:
            target = self.target_transform(target)
        return img.float() / 255, target

    def __len__(self) -> int:
        """Return the number of images in the dataset."""
        return self.images.shape[0]
