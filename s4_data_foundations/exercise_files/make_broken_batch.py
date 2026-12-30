"""Copy bronze to a scratch data root and add a new batch of 14 images with four things wrong in it.

    uv run make_broken_batch.py --source data

Your own data root is only read. The scratch data root is made again from scratch every time you run this.
"""

import csv
import io
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from PIL import Image, ImageOps

MARKER = "made_by_make_broken_batch.txt"  # only a folder with this file in it is ever replaced
OK, TRUNCATED, DUPLICATE, UNKNOWN_LABEL, NO_LABEL = "ok", "truncated", "duplicate", "unknown label", "no label"
CONTENT = [
    ("rock", OK),
    ("paper", OK),
    ("rock", OK),
    ("rock", TRUNCATED),
    ("paper", OK),
    ("scissors", OK),
    ("scissors", DUPLICATE),
    ("rock", OK),
    ("paper", UNKNOWN_LABEL),
    ("paper", OK),
    ("rock", OK),
    ("rock", NO_LABEL),
    ("paper", OK),
    ("rock", OK),
]


def is_inside(folder: Path, other: Path) -> bool:
    """Whether ``folder`` is ``other`` or lies below it, also when the file system ignores upper and lower case."""
    return any(parent.exists() and parent.samefile(other) for parent in [folder, *folder.parents])


def check_folders(source: Path, target: Path, batch: str) -> None:
    """Stop before anything is written if the folders can't be used."""
    if not (source / "bronze/labels/batch-000/labels.csv").is_file():
        sys.exit(f"{source} has no bronze/labels/batch-000/labels.csv: is it your data root?")
    if is_inside(target, source) or (target.exists() and is_inside(source, target)):
        sys.exit(f"the target {target} must be outside the source {source}, and must not contain it")
    if target.exists() and not (target / MARKER).is_file():
        sys.exit(f"{target} exists and was not made by this script: choose another --target")
    if Path(batch).name != batch or (source / "bronze/images" / batch).exists():
        sys.exit(f"{batch!r} is not a name for a new batch: choose another --batch")


def copy_bronze(source: Path, target: Path) -> None:
    """Copy the files of bronze without their permissions, so that a read-only bronze gives a writable copy."""
    for file in (source / "bronze").rglob("*"):
        if file.is_file() and not file.name.startswith("."):
            copy = target / file.relative_to(source)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, copy)


def mirrored(image: Path) -> bytes:
    """The image flipped left to right: a new file that shows the same class."""
    buffer = io.BytesIO()
    ImageOps.mirror(Image.open(image).convert("RGB")).save(buffer, format="PNG")
    return buffer.getvalue()


def add_batch(root: Path, batch: str) -> None:
    """Write the images and the label snapshot of the new batch, made from images of batch-000."""
    with (root / "bronze/labels/batch-000/labels.csv").open(newline="", encoding="utf-8") as f:
        labels = [(row["image"], row["label"]) for row in csv.DictReader(f)]
    originals = {}
    for wanted in {label for _, label in labels}:
        images = [image for image, label in labels if label == wanted]
        originals[wanted] = iter(images[:: max(1, len(images) // len(CONTENT))])  # spread over the whole batch

    images_dir, labels_dir = root / "bronze/images" / batch, root / "bronze/labels" / batch
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    rows = []
    for i, (label, problem) in enumerate(CONTENT):
        original = root / next(originals[label])
        data = original.read_bytes() if problem == DUPLICATE else mirrored(original)
        if problem == TRUNCATED:
            data = data[: len(data) // 2]
        image = images_dir / f"img-{i:03d}.png"
        image.write_bytes(data)
        if problem != NO_LABEL:
            label = "lizard" if problem == UNKNOWN_LABEL else label  # noqa: PLW2901
            rows.append([image.relative_to(root).as_posix(), label, "somebody", "2026-12-30T12:00:00Z"])
    with (labels_dir / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([["image", "label", "annotator", "labeled_at"], *rows])


def main(
    source: Annotated[Path, typer.Option(help="your data root")] = Path("data"),
    target: Annotated[Path, typer.Option(help="the scratch data root")] = Path(tempfile.gettempdir(), "rps-broken"),
    batch: Annotated[str, typer.Option(help="the name of the new batch")] = "batch-002",
) -> None:
    """Copy bronze to a scratch data root and add a broken batch."""
    source, target = source.resolve(), target.resolve()
    check_folders(source, target, batch)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    (target / MARKER).write_text("This folder can be deleted.\n")
    copy_bronze(source, target)
    add_batch(target, batch)
    print(f"{batch} with {len(CONTENT)} images is in the scratch data root {target}")


if __name__ == "__main__":
    typer.run(main)
