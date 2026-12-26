import functools
import itertools

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LEARNING_RATES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
CHANNELS = [4, 8, 16, 32, 64]


@functools.cache
def load_data() -> tuple[TensorDataset, TensorDataset, TensorDataset]:
    """Download 10,000 CIFAR-10 images and split them into a training, validation and test set."""
    url = "hf://datasets/uoft-cs/cifar10/plain_text/test-00000-of-00001.parquet"
    data = load_dataset("parquet", data_files=url, split="train").with_format("torch")[:]
    images, labels = data["img"] / 127.5 - 1, data["label"]
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(42))
    train_idx, val_idx, test_idx = order.split([2000, 2000, 6000])
    return tuple(TensorDataset(images[idx], labels[idx]) for idx in (train_idx, val_idx, test_idx))


def accuracy(model: torch.nn.Module, dataset: TensorDataset) -> float:
    """Return the share of images in the dataset that the model classifies correctly."""
    model.eval()
    correct = 0
    with torch.inference_mode():
        for img, target in DataLoader(dataset, batch_size=500):
            correct += (model(img.to(DEVICE)).argmax(dim=1) == target.to(DEVICE)).sum().item()
    return correct / len(dataset)


def train(
    lr: float,
    channels: int,
    dropout: float = 0.0,
    batch_size: int = 64,
    batch_norm: bool = False,
    activation: str = "ReLU",
    epochs: int = 10,
    seed: int = 42,
    test: bool = False,
) -> float:
    """Train a small convolutional network and return its accuracy on the validation set (or the test set)."""
    torch.manual_seed(seed)
    train_set, val_set, test_set = load_data()
    train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    layers = []
    for in_channels in (3, channels, channels):
        layers += [
            torch.nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(channels) if batch_norm else torch.nn.Identity(),
            getattr(torch.nn, activation)(),
            torch.nn.MaxPool2d(2),
        ]
    layers += [torch.nn.Flatten(), torch.nn.Dropout(dropout), torch.nn.Linear(channels * 4 * 4, 10)]
    model = torch.nn.Sequential(*layers).to(DEVICE)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for img, target in train_dataloader:
            optimizer.zero_grad()
            loss = loss_fn(model(img.to(DEVICE)), target.to(DEVICE))
            loss.backward()
            optimizer.step()
    return accuracy(model, test_set if test else val_set)


if __name__ == "__main__":
    results = {}
    for lr, channels in itertools.product(LEARNING_RATES, CHANNELS):
        results[lr, channels] = train(lr=lr, channels=channels)
        print(f"{lr=}, {channels=}, accuracy: {results[lr, channels]:.3f}")

    best = max(results, key=results.get)
    print(f"Best of {len(results)} runs: lr={best[0]}, channels={best[1]}, accuracy: {results[best]:.3f}")

    plt.imshow(torch.tensor(list(results.values())).reshape(len(LEARNING_RATES), len(CHANNELS)), origin="lower")
    plt.xticks(range(len(CHANNELS)), CHANNELS)
    plt.yticks(range(len(LEARNING_RATES)), LEARNING_RATES)
    plt.xlabel("Channels")
    plt.ylabel("Learning rate")
    plt.colorbar(label="Validation accuracy")
    plt.savefig("grid_search.png")
