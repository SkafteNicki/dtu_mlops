"""The classifier: the same small CNN as in S2, and how its checkpoint is loaded and saved.

The checkpoint is a plain state dict, as S2's training script saves it to models/model.pth, so you can serve the model
you trained there as well as the one train.py produces.
"""

import hashlib
from pathlib import Path

import torch
from dataset import CHANNELS, CLASSES
from torch import nn


class MyAwesomeModel(nn.Module):
    """Three conv layers, global average pooling and a linear head. Inputs are float images in [0, 1], N x C x H x W."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(CHANNELS, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.conv3 = nn.Conv2d(64, 128, 3, 1)
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one score (logit) per class."""
        x = torch.max_pool2d(torch.relu(self.conv1(x)), 2, 2)
        x = torch.max_pool2d(torch.relu(self.conv2(x)), 2, 2)
        x = torch.max_pool2d(torch.relu(self.conv3(x)), 2, 2)
        x = torch.mean(x, dim=(2, 3))  # global average pooling: one value per channel
        return self.fc1(self.dropout(x))


def save_checkpoint(model: MyAwesomeModel, path: Path) -> None:
    """Save the model's weights (a plain state dict)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(path: Path) -> tuple[MyAwesomeModel, str]:
    """Load a checkpoint. Returns the model in eval mode and its version.

    The version is the start of the file's SHA-256 hash: two different models practically never share a version.
    """
    path = Path(path)
    if not path.exists():
        msg = f"no model checkpoint at {path}: train one first with `uv run python train.py`"
        raise SystemExit(msg)
    model = MyAwesomeModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    version = "sha-" + hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    return model, version
