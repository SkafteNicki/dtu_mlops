"""Everything that is specific to the dataset: Rock-Paper-Scissors (RPS).

The API, the model, the training script and the traffic script import the class names, the image size and the
preprocessing from here, so training and serving can never disagree about them.

The data is the course's copy on the Hugging Face Hub, downloaded to data/rps (the same command as in S1):

    uvx --from huggingface_hub hf download skaftenicki/rock-paper-scissors --repo-type dataset --revision v1 \
        --local-dir data/rps --include "images/batch-000/*" --include "labels/batch-000/*" --include "test/*"
"""

import csv
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

# Class names, in the order of the model's outputs.
CLASSES = ("paper", "rock", "scissors")
# The model sees RGB images of IMAGE_SIZE x IMAGE_SIZE pixels.
IMAGE_SIZE = 64
CHANNELS = 3

DATA_DIR = Path("data/rps")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
IMAGE_FORMATS = ("PNG", "JPEG")
# A tiny file can hold an enormous image. Decoding one of 25 megapixels already takes about 300 MB of memory.
MAX_PIXELS = 25_000_000


class BadImageError(ValueError):
    """The request did not contain an image we can classify. ``reason`` is a short label for metrics."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


def decode(data: bytes) -> Image.Image:
    """Turn the bytes of an uploaded JPEG or PNG file into an upright RGB image, or raise ``BadImageError``."""
    if not data:
        reason, detail = "empty", "the file is empty"
        raise BadImageError(reason, detail)
    try:
        # Anyone can upload anything, so only the formats we need are tried, not the dozens Pillow knows.
        img = Image.open(io.BytesIO(data), formats=IMAGE_FORMATS)
        if img.width * img.height > MAX_PIXELS:  # known from the file's header, before anything is decoded
            detail = f"more than {MAX_PIXELS:,} pixels"
            raise ValueError(detail)
        # This decodes the whole file, so a broken one fails here and not later.
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.info.clear()  # the rotation is applied; broken metadata can't cause trouble later
    except Exception as err:  # noqa: BLE001  (Pillow raises many kinds of exceptions on broken files)
        reason, detail = "not_an_image", f"not a readable image: {err}"
        raise BadImageError(reason, detail) from None
    return img


def preprocess(img: Image.Image) -> torch.Tensor:
    """Image of any size -> float tensor 3 x IMAGE_SIZE x IMAGE_SIZE in [0, 1].

    Phone photos store their rotation in EXIF, so it is applied first. The centre square is cropped before resizing,
    so a photo is not squashed. Training and serving both use this function: the same preprocessing on both sides.
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.fit(img, (IMAGE_SIZE, IMAGE_SIZE))
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255)


def image_files(folder: Path) -> list[Path]:
    """All image files below ``folder``, sorted, so a replay is reproducible."""
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def _load(paths: list[Path], labels: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    if not paths:
        msg = f"no images found in {DATA_DIR}: download the data first (see the docstring of dataset.py)"
        raise SystemExit(msg)
    images = []
    for path in paths:
        with Image.open(path) as img:
            images.append(preprocess(img))
    return torch.stack(images), torch.tensor(labels)


def load_batch(batch: str = "batch-000", data_dir: Path = DATA_DIR) -> tuple[torch.Tensor, torch.Tensor]:
    """A labelled batch, ``images/<batch>/`` with ``labels/<batch>/labels.csv``: (images N x 3 x H x W, labels N)."""
    labels_csv = Path(data_dir) / "labels" / batch / "labels.csv"
    rows = list(csv.DictReader(labels_csv.read_text().splitlines())) if labels_csv.exists() else []
    paths = [Path(data_dir) / "images" / batch / Path(row["image"]).name for row in rows]
    return _load(paths, [CLASSES.index(row["label"]) for row in rows])


def load_test_set(data_dir: Path = DATA_DIR) -> tuple[torch.Tensor, torch.Tensor]:
    """The test set, ``test/<class>/<image>``: (images N x 3 x H x W, labels N)."""
    paths, labels = [], []
    for k, name in enumerate(CLASSES):
        files = image_files(Path(data_dir) / "test" / name)
        paths += files
        labels += [k] * len(files)
    return _load(paths, labels)
