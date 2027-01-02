import functools
import itertools

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MyAwesomeModel(nn.Module):
    """Small convolutional network."""

    def __init__(self, channels: int, dropout: float, batch_norm: bool, activation: str) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()
        self.norm2 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()
        self.norm3 = nn.BatchNorm2d(channels) if batch_norm else nn.Identity()
        self.activation = getattr(nn, activation)()  # e.g. "ReLU" becomes nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(channels * 4 * 4, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.activation(self.norm1(self.conv1(x)))
        x = torch.max_pool2d(x, 2, 2)
        x = self.activation(self.norm2(self.conv2(x)))
        x = torch.max_pool2d(x, 2, 2)
        x = self.activation(self.norm3(self.conv3(x)))
        x = torch.max_pool2d(x, 2, 2)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc1(x)


@functools.cache  # only load the images once, because we train many times
def cifar10() -> tuple[TensorDataset, TensorDataset, TensorDataset]:
    """Return train, validation and test datasets with 2,000, 2,000 and 6,000 images from CIFAR-10."""
    # we only download the official test set, because it is small, and make our own split of it
    url = "hf://datasets/uoft-cs/cifar10/plain_text/test-00000-of-00001.parquet"
    data = load_dataset("parquet", data_files=url, split="train").with_format("torch")[:]
    images = data["img"] / 127.5 - 1  # from [0, 255] to [-1, 1]
    target = data["label"]

    idx = torch.randperm(len(images), generator=torch.Generator().manual_seed(42))
    train_idx, val_idx, test_idx = idx[:2000], idx[2000:4000], idx[4000:]
    train_set = TensorDataset(images[train_idx], target[train_idx])
    val_set = TensorDataset(images[val_idx], target[val_idx])
    test_set = TensorDataset(images[test_idx], target[test_idx])
    return train_set, val_set, test_set


def evaluate(model: nn.Module, dataset: TensorDataset) -> float:
    """Return the accuracy of a model on a dataset."""
    dataloader = DataLoader(dataset, batch_size=500)

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for img, target in dataloader:
            img, target = img.to(DEVICE), target.to(DEVICE)
            y_pred = model(img)
            correct += (y_pred.argmax(dim=1) == target).float().sum().item()
            total += target.size(0)
    return correct / total


def train(
    lr: float,
    channels: int,
    dropout: float = 0.0,
    batch_size: int = 64,
    batch_norm: bool = False,
    activation: str = "ReLU",
    epochs: int = 10,
    test: bool = False,
) -> float:
    """Train a model on CIFAR-10 and return its accuracy on the validation set, or on the test set if `test=True`."""
    torch.manual_seed(42)
    model = MyAwesomeModel(channels, dropout, batch_norm, activation).to(DEVICE)
    train_set, val_set, test_set = cifar10()

    train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for img, target in train_dataloader:
            img, target = img.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            y_pred = model(img)
            loss = loss_fn(y_pred, target)
            loss.backward()
            optimizer.step()

    return evaluate(model, test_set if test else val_set)


if __name__ == "__main__":
    learning_rates = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    num_channels = [4, 8, 16, 32, 64]

    # we are going to do a full grid search
    results = {}
    for lr, channels in itertools.product(learning_rates, num_channels):
        accuracy = train(lr=lr, channels=channels)
        results[lr, channels] = accuracy
        print(f"{lr=}, {channels=}, accuracy: {accuracy:.3f}")

    best_lr, best_channels = max(results, key=results.get)
    best_accuracy = results[best_lr, best_channels]
    print(f"Best of {len(results)} runs: lr={best_lr}, channels={best_channels}, accuracy: {best_accuracy:.3f}")

    grid = torch.tensor(list(results.values())).reshape(len(learning_rates), len(num_channels))
    plt.imshow(grid, origin="lower")
    plt.xticks(range(len(num_channels)), num_channels)
    plt.yticks(range(len(learning_rates)), learning_rates)
    plt.xlabel("Channels")
    plt.ylabel("Learning rate")
    plt.colorbar(label="Validation accuracy")
    plt.savefig("grid_search.png")
