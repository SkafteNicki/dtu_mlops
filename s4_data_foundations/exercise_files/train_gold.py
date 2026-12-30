import os
from pathlib import Path

import torch
import typer
import wandb
from model import MyAwesomeModel
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class GoldDataset(Dataset):
    """One split of the gold layer."""

    def __init__(self, path: Path, augment: bool = False) -> None:
        super().__init__()
        gold = torch.load(path)
        self.images, self.labels = gold["images"], gold["labels"]
        self.transform = (
            v2.Compose(
                [
                    v2.RandomHorizontalFlip(),
                    v2.RandomRotation(20),
                    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                ]
            )
            if augment
            else torch.nn.Identity()
        )

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one image, scaled to [0, 1], and its label."""
        return self.transform(self.images[idx]).float() / 255, self.labels[idx]


def accuracy(model: torch.nn.Module, dataset: Dataset) -> float:
    """The accuracy of the model on a dataset."""
    model.eval()
    with torch.inference_mode():
        correct = [
            (model(images.to(DEVICE)).argmax(dim=1).cpu() == labels).sum().item()
            for images, labels in DataLoader(dataset, batch_size=256)
        ]
    return sum(correct) / len(dataset)


def train(lr: float = 1e-3, batch_size: int = 32, epochs: int = 10) -> None:
    """Train a model on the latest gold data in W&B."""
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT", "rock_paper_scissors"),
        job_type="train",
        config={"lr": lr, "batch_size": batch_size, "epochs": epochs},
    ) as run:
        artifact = run.use_artifact("rps-gold:latest")
        gold = Path(artifact.download())
        train_set = GoldDataset(gold / "train.pt", augment=True)
        val_set, test_set = GoldDataset(gold / "val.pt"), GoldDataset(gold / "test.pt")
        print(f"training on rps-gold:{artifact.version}, {len(train_set)} images")

        model = MyAwesomeModel().to(DEVICE)
        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epochs):
            model.train()
            for images, labels in DataLoader(train_set, batch_size=batch_size, shuffle=True):
                optimizer.zero_grad()
                loss = loss_fn(model(images.to(DEVICE)), labels.to(DEVICE))
                loss.backward()
                optimizer.step()
                run.log({"train_loss": loss.item()})
            val_accuracy = accuracy(model, val_set)
            run.log({"epoch": epoch, "val_accuracy": val_accuracy})
            print(f"epoch {epoch}: validation accuracy {val_accuracy:.3f}")

        test_accuracy = accuracy(model, test_set)
        run.summary["test_accuracy"] = test_accuracy
        print(f"test accuracy {test_accuracy:.3f}")
        Path("models").mkdir(exist_ok=True)
        torch.save(model.state_dict(), "models/model.pth")
        model_artifact = wandb.Artifact("rps-classifier", type="model", metadata={"test_accuracy": test_accuracy})
        model_artifact.add_file("models/model.pth")
        run.log_artifact(model_artifact)


if __name__ == "__main__":
    typer.run(train)
