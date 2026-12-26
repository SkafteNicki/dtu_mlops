import itertools

import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_digits
from torch.utils.data import DataLoader, TensorDataset, random_split

LEARNING_RATES = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
HIDDEN_SIZES = [32, 64, 128, 256, 512]


def train(
    lr: float,
    hidden_size: int,
    dropout: float = 0.0,
    batch_size: int = 64,
    batch_norm: bool = False,
    activation: str = "ReLU",
    epochs: int = 10,
) -> float:
    """Train a small network on the digits dataset and return its accuracy on the validation set."""
    torch.manual_seed(42)
    images, labels = load_digits(return_X_y=True)
    dataset = TensorDataset(torch.tensor(images / 16, dtype=torch.float32), torch.tensor(labels))
    train_set, val_set = random_split(dataset, [0.8, 0.2])
    train_dataloader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_images, val_labels = val_set[:]

    model = torch.nn.Sequential(
        torch.nn.Linear(64, hidden_size),
        torch.nn.BatchNorm1d(hidden_size) if batch_norm else torch.nn.Identity(),
        getattr(torch.nn, activation)(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden_size, 10),
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for img, target in train_dataloader:
            optimizer.zero_grad()
            loss = loss_fn(model(img), target)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            accuracy = (model(val_images).argmax(dim=1) == val_labels).float().mean().item()
    return accuracy


if __name__ == "__main__":
    results = {}
    for hidden_size, lr in itertools.product(HIDDEN_SIZES, LEARNING_RATES):
        results[hidden_size, lr] = train(lr=lr, hidden_size=hidden_size)
        print(f"{hidden_size=}, {lr=}, accuracy: {results[hidden_size, lr]:.3f}")

    best = max(results, key=results.get)
    print(f"Best of {len(results)} runs: hidden_size={best[0]}, lr={best[1]}, accuracy: {results[best]:.3f}")

    plt.imshow(torch.tensor(list(results.values())).reshape(len(HIDDEN_SIZES), len(LEARNING_RATES)), origin="lower")
    plt.xticks(range(len(LEARNING_RATES)), LEARNING_RATES)
    plt.yticks(range(len(HIDDEN_SIZES)), HIDDEN_SIZES)
    plt.xlabel("Learning rate")
    plt.ylabel("Hidden size")
    plt.colorbar(label="Validation accuracy")
    plt.savefig("grid_search.png")
