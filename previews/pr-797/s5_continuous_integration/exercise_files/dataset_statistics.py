import matplotlib.pyplot as plt
import torch
import typer
from dataset import CLASSES, RockPaperScissors


def show_image_and_target(images: torch.Tensor, target: torch.Tensor) -> None:
    """Plot images and their labels in a 5x5 grid."""
    fig, axs = plt.subplots(5, 5, figsize=(10, 10))
    for ax, img, label in zip(axs.flat, images, target):
        ax.imshow(img.permute(1, 2, 0))  # matplotlib wants channels last: [H, W, C]
        ax.set_title(CLASSES[label])
        ax.axis("off")


def dataset_statistics(datadir: str = "data/processed") -> None:
    """Compute dataset statistics."""
    train_dataset = RockPaperScissors(data_folder=datadir, train=True)
    test_dataset = RockPaperScissors(data_folder=datadir, train=False)
    print(f"Train dataset: {train_dataset.name}")
    print(f"Number of images: {len(train_dataset)}")
    print(f"Image shape: {train_dataset[0][0].shape}")
    print("\n")
    print(f"Test dataset: {test_dataset.name}")
    print(f"Number of images: {len(test_dataset)}")
    print(f"Image shape: {test_dataset[0][0].shape}")

    # fixed random sample (the training labels are sorted by class), so the report figure is the same on every run
    idx = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(0))[:25]
    show_image_and_target(train_dataset.images[idx], train_dataset.target[idx])
    plt.savefig("rps_images.png")
    plt.close()

    train_label_distribution = torch.bincount(train_dataset.target, minlength=len(CLASSES))
    test_label_distribution = torch.bincount(test_dataset.target, minlength=len(CLASSES))

    plt.bar(CLASSES, train_label_distribution)
    plt.title("Train label distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.savefig("train_label_distribution.png")
    plt.close()

    plt.bar(CLASSES, test_label_distribution)
    plt.title("Test label distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.savefig("test_label_distribution.png")
    plt.close()


if __name__ == "__main__":
    typer.run(dataset_statistics)
