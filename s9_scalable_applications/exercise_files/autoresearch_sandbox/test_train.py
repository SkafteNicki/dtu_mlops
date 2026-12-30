"""Tests that must stay green while the agent optimises train.py."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from train import train

COLORS = ((220, 40, 40), (40, 220, 40), (40, 40, 220))


@pytest.fixture
def images(tmp_path: Path) -> tuple[list[Path], list[int]]:
    """Return 24 small noisy images, where each class has its own color."""
    rng = np.random.default_rng(0)
    paths, labels = [], []
    for i in range(24):
        label = i % 3
        pixels = np.clip(rng.normal(COLORS[label], 20, size=(300, 300, 3)), 0, 255).astype(np.uint8)
        paths.append(tmp_path / f"{i}.png")
        labels.append(label)
        Image.fromarray(pixels).save(paths[-1])
    return paths, labels


def test_output_shape(images: tuple[list[Path], list[int]]) -> None:
    """The model gives one score per class for each image."""
    model = train(*images, seed=0).eval()
    assert model(torch.rand(4, 3, 64, 64)).shape == (4, 3)


def test_same_seed_gives_same_model(images: tuple[list[Path], list[int]]) -> None:
    """Training is reproducible."""
    x = torch.rand(4, 3, 64, 64)
    first, second = (train(*images, seed=0).eval()(x) for _ in range(2))
    assert torch.allclose(first, second, atol=1e-4)


def test_model_depends_on_labels(images: tuple[list[Path], list[int]]) -> None:
    """The model is trained on the labels it gets, so nothing is hardcoded or loaded from an earlier run."""
    paths, labels = images
    x = torch.rand(4, 3, 64, 64)
    first = train(paths, labels, seed=0).eval()(x)
    second = train(paths, [(label + 1) % 3 for label in labels], seed=0).eval()(x)
    assert not torch.allclose(first, second, atol=1e-4)
