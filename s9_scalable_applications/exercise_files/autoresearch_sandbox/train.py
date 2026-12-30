"""Train a small Rock-Paper-Scissors classifier. This is the only file the agent may edit."""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

IMAGE_SIZE = 64
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


class RockPaperScissors(Dataset):
    """Images are read from disk, resized and augmented one at a time."""

    def __init__(self, paths: list[Path], labels: list[int]) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = v2.Compose(
            [
                v2.RandomHorizontalFlip(),
                v2.RandomRotation(20),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
        )

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Return one augmented image and its label."""
        with Image.open(self.paths[idx]) as img:
            img = ImageOps.fit(img.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE))
        image = self.transform(pil_to_tensor(img))
        return image.float() / 255, self.labels[idx]


def build_model() -> nn.Module:
    """Return the classifier. Input is [N, 3, 64, 64] in [0, 1], output is [N, 3]."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(128, 3),
    )


def train(paths: list[Path], labels: list[int], seed: int, device: str = "cpu") -> nn.Module:
    """Train on the given images and return the model."""
    torch.manual_seed(seed)
    model = build_model().to(device)
    loader = DataLoader(RockPaperScissors(paths, labels), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(EPOCHS):
        for images, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
    return model
