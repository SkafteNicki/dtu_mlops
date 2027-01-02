"""Four "optimizations" of a small training script, as they could have been delivered by an AI agent.

`baseline` is the original code and the four `change_*` functions each claim to do the same job faster. Running this
file prints the agent's own benchmark:

    uv run python agent_optimizations.py

Do not trust the numbers. Your job is to find out which of the claims hold up.
"""

import time
from collections.abc import Callable, Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.datasets import MNIST

DATA_PATH = "datasets"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_tensors(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a full MNIST split as normalized image and label tensors."""
    dataset = MNIST(DATA_PATH, train=train, download=True)
    return dataset.data.unsqueeze(1).float() / 255.0, dataset.targets


def fit(batches: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> nn.Module:
    """Train a small classifier with one optimizer step per batch."""
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for images, labels in batches:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(images.to(DEVICE)), labels.to(DEVICE))
        loss.backward()
        optimizer.step()
    return model


def baseline() -> nn.Module:
    """Train for one epoch with the original code."""
    dataset = MNIST(DATA_PATH, train=True, download=True, transform=transforms.ToTensor())
    return fit(DataLoader(dataset, batch_size=100, shuffle=True))


def change_a() -> nn.Module:
    """Convert the dataset to tensors once, instead of converting every image each time it is loaded."""
    images, labels = load_tensors(train=True)
    return fit(DataLoader(TensorDataset(images, labels), batch_size=100, shuffle=True))


def change_b() -> nn.Module:
    """Slice whole batches directly from memory, which removes the overhead of the dataloader."""
    images, labels = load_tensors(train=False)
    order = torch.randperm(len(images))
    return fit((images[idx], labels[idx]) for idx in order.split(100))


def change_c() -> nn.Module:
    """Convert the dataset once and use larger batches to make better use of the hardware."""
    images, labels = load_tensors(train=True)
    return fit(DataLoader(TensorDataset(images, labels), batch_size=2000, shuffle=True))


def change_d() -> nn.Module:
    """Set gradients to None instead of filling them with zeros, which saves memory operations in every step."""
    dataset = MNIST(DATA_PATH, train=True, download=True, transform=transforms.ToTensor())
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for images, labels in DataLoader(dataset, batch_size=100, shuffle=True):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(images.to(DEVICE)), labels.to(DEVICE))
        loss.backward()
        optimizer.step()
    return model


CHANGES: dict[str, Callable[[], nn.Module]] = {"A": change_a, "B": change_b, "C": change_c, "D": change_d}


def agent_benchmark() -> None:
    """Print the speedup of every change, measured the way the agent did it."""
    start = time.time()
    baseline()
    baseline_time = time.time() - start
    print(f"baseline  {baseline_time:5.2f} s")
    for name, change in CHANGES.items():
        start = time.time()
        change()
        elapsed = time.time() - start
        print(f"change {name}  {elapsed:5.2f} s  {baseline_time / elapsed:5.1f}x faster")


if __name__ == "__main__":
    agent_benchmark()
