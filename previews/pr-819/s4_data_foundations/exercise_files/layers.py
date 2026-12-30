"""The data pipeline: bronze -> silver -> gold, with the lineage in W&B.

    uv run src/<project>/layers.py land     # download the dataset and add new batches to bronze
    uv run src/<project>/layers.py build    # rebuild silver and gold from everything in bronze

Everything lives below one data root, a folder or a bucket (--data-root gs://my-bucket):

    bronze/images/<batch>/*.png         the images, landed once and never changed
    bronze/labels/<batch>/labels.csv    the label snapshot of a batch: image, label, annotator, labeled_at
    silver/images.parquet               one row per labeled image
    gold/{train,val,test}.pt            {"images": uint8 N x 3 x 64 x 64, "labels": int64 N}
"""

# --8<-- [start:head]
import hashlib
import io
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import torch
import typer
import wandb
from fsspec.implementations.local import LocalFileSystem
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

REPO_ID = "skaftenicki/rock-paper-scissors"
REVISION = "v1"
CLASSES = ["paper", "rock", "scissors"]
SPLITS = ["train", "val", "test"]
IMAGE_SIZE = 64
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
SILVER_COLUMNS = ["path", "sha256", "batch", "label", "width", "height", "split"]

app = typer.Typer()


@app.callback()  # without a callback, an app with a single command does not accept the command's name
def main() -> None:
    """The data pipeline: bronze -> silver -> gold."""


def uri(data_root: str, path: str) -> str:
    """The address of a file or folder below the data root."""
    return f"{data_root.rstrip('/')}/{path}"


def download_batches(download_dir: str) -> None:
    """Download the images and labels that are not in ``download_dir`` yet."""
    snapshot_download(
        REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=download_dir,
        allow_patterns=["images/*", "labels/*"],  # not reference/ and test/: they never enter bronze
    )
    # --8<-- [end:head]


# --8<-- [start:land]
def land_batches(download_dir: str, data_root: str) -> None:
    """Copy every file that is not in bronze yet, the labels of a batch after its images."""
    fs, root = fsspec.url_to_fs(data_root)
    for folder in ["images", "labels"]:
        for batch in sorted(Path(download_dir, folder).glob("batch-*")):
            target = f"{root}/bronze/{folder}/{batch.name}"
            landed = {p.rsplit("/", 1)[-1]: info["size"] for p, info in fs.find(target, detail=True).items()}
            # a file of another size is the rest of an interrupted copy
            new = [f for f in sorted(batch.glob("[!.]*")) if landed.get(f.name) != f.stat().st_size]
            if new:
                fs.makedirs(target, exist_ok=True)
                fs.put([str(f) for f in new], [f"{target}/{f.name}" for f in new])
            print(f"bronze/{folder}/{batch.name}: {len(new)} new")
    # --8<-- [end:land]


# --8<-- [start:read]
def list_bronze(data_root: str) -> list[str]:
    """The names of all batches in bronze, sorted."""
    fs, root = fsspec.url_to_fs(data_root)
    files = fs.find(f"{root}/bronze/images")
    return sorted({f.split("/")[-2] for f in files if f.lower().endswith(IMAGE_SUFFIXES)})


def read_files(data_root: str, paths: list[str]) -> Iterator[tuple[str, bytes]]:
    """Yield (path, content) of files below the data root, in order. Fast on a bucket: it reads 256 files at a time."""
    fs, root = fsspec.url_to_fs(data_root)
    for start in range(0, len(paths), 256):
        chunk = paths[start : start + 256]
        contents = fs.cat([f"{root}/{path}" for path in chunk])
        yield from ((path, contents[f"{root}/{path}"]) for path in chunk)


def decode(data: bytes) -> Image.Image:
    """Decode a whole image file into an upright RGB image."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    # --8<-- [end:read]


# --8<-- [start:silver]
def load_batch(data_root: str, batch: str) -> pd.DataFrame | None:
    """One row per image of a batch, joined with its label, or None if the batch has no labels yet."""
    fs, root = fsspec.url_to_fs(data_root)
    files = sorted(fs.find(f"{root}/bronze/images/{batch}"))
    paths = [f.removeprefix(f"{root}/") for f in files if f.lower().endswith(IMAGE_SUFFIXES)]
    labels_csv = f"{root}/bronze/labels/{batch}/labels.csv"
    if not fs.exists(labels_csv):
        print(f"{batch} pending: {len(paths)} images, no labels")
        return None

    rows = []
    for path, data in read_files(data_root, paths):
        try:
            width, height = decode(data).size
        except Exception:  # noqa: BLE001  (Pillow raises many kinds of exceptions on broken files)
            width, height = None, None  # keep the row: a broken image should be visible in silver
        rows.append({"path": path, "sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height})
    images = pd.DataFrame(rows, columns=["path", "sha256", "width", "height"])

    with fs.open(labels_csv, "rb") as f:
        labels = pd.read_csv(f, dtype=str).rename(columns={"image": "path"})[["path", "label"]]
    # an outer join keeps images without a label and labels without an image, both with missing values
    return images.merge(labels, on="path", how="outer").assign(batch=batch)
    # --8<-- [end:silver]


# --8<-- [start:split]
def assign_split(sha256: str) -> str:
    """The split of an image, decided by nothing but its content."""
    bucket = int(sha256, 16) % 100
    if bucket < 80:
        return "train"
    return "val" if bucket < 90 else "test"
    # --8<-- [end:split]


# --8<-- [start:build_silver]
def build_silver(batches: list[pd.DataFrame | None]) -> pd.DataFrame:
    """Combine the labeled batches into one table with a split for every image."""
    labeled = [batch for batch in batches if batch is not None]
    if not labeled:
        msg = "there are no labeled batches in bronze: run `land` first"
        raise ValueError(msg)
    silver = pd.concat(labeled)
    silver["split"] = silver["sha256"].map(assign_split, na_action="ignore")
    silver = silver.astype({"width": "Int64", "height": "Int64"})
    return silver[SILVER_COLUMNS].sort_values(["batch", "path"], ignore_index=True)
    # --8<-- [end:build_silver]


# --8<-- [start:save_silver]
def save_silver(silver: pd.DataFrame, data_root: str) -> None:
    """Write silver/images.parquet."""
    with fsspec.open(uri(data_root, "silver/images.parquet"), "wb") as f:
        silver.to_parquet(f, index=False)
    # --8<-- [end:save_silver]


# --8<-- [start:gold]
def build_gold(silver: pd.DataFrame, data_root: str) -> dict[str, dict[str, torch.Tensor]]:
    """Turn silver into one dictionary of tensors per split, in the row order of silver."""
    gold = {}
    for split in SPLITS:
        rows = silver[silver["split"] == split]
        images = torch.empty((len(rows), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8)
        for i, (_, data) in enumerate(read_files(data_root, rows["path"].tolist())):
            image = ImageOps.fit(decode(data), (IMAGE_SIZE, IMAGE_SIZE))  # crops the center square, then resizes
            images[i] = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        labels = torch.tensor([CLASSES.index(label) for label in rows["label"]], dtype=torch.int64)
        gold[split] = {"images": images, "labels": labels}
    return gold


def save_gold(gold: dict[str, dict[str, torch.Tensor]], data_root: str) -> None:
    """Write gold/train.pt, gold/val.pt and gold/test.pt."""
    for split, tensors in gold.items():
        with fsspec.open(uri(data_root, f"gold/{split}.pt"), "wb") as f:
            torch.save(tensors, f)
    # --8<-- [end:gold]


# --8<-- [start:helpers]
def bronze_uri(data_root: str) -> str:
    """The address of bronze for W&B: file:///... for a folder, gs://... for a bucket."""
    fs, root = fsspec.url_to_fs(data_root)
    if isinstance(fs, LocalFileSystem):
        return Path(root, "bronze").as_uri()
    return uri(data_root, "bronze")


def add_file(artifact: wandb.Artifact, data_root: str, path: str) -> None:
    """Copy one file, local or in a bucket, into an artifact."""
    with fsspec.open(uri(data_root, path), "rb") as src, artifact.new_file(Path(path).name, mode="wb") as dst:
        shutil.copyfileobj(src, dst)
    # --8<-- [end:helpers]


# --8<-- [start:lineage]
def log_artifacts(data_root: str) -> None:
    """Log bronze, silver and gold in three W&B runs, each using what the previous one logged."""
    if os.environ.get("WANDB_MODE") == "disabled":
        print("WANDB_MODE is disabled: no lineage is logged")
        return
    project = os.environ.get("WANDB_PROJECT", "rock_paper_scissors")
    with fsspec.open(uri(data_root, "silver/images.parquet"), "rb") as f:
        splits = pd.read_parquet(f, columns=["split"])["split"]
    rows = {split: int((splits == split).sum()) for split in SPLITS}

    with wandb.init(project=project, job_type="log-bronze") as run:
        bronze = wandb.Artifact("rps-bronze", type="dataset")
        bronze.add_reference(bronze_uri(data_root))  # records the path and checksum of every file, uploads nothing
        bronze = run.log_artifact(bronze).wait()

    with wandb.init(project=project, job_type="build-silver") as run:
        run.use_artifact(bronze)
        silver = wandb.Artifact("rps-silver", type="dataset", metadata={"rows": len(splits)})
        add_file(silver, data_root, "silver/images.parquet")
        silver = run.log_artifact(silver).wait()

    with wandb.init(project=project, job_type="build-gold") as run:
        run.use_artifact(silver)
        gold = wandb.Artifact("rps-gold", type="dataset", metadata={"rows": rows, "classes": CLASSES})
        for split in SPLITS:
            add_file(gold, data_root, f"gold/{split}.pt")
        gold = run.log_artifact(gold).wait()
        run.summary.update({"gold_version": gold.version, "gold_digest": gold.digest})
        print(f"rps-gold:{gold.version} {gold.digest}")
    # --8<-- [end:lineage]


@app.command()
def land(download_dir: str = "data/rps", data_root: str = "data") -> None:
    """Download the dataset and add what is new to bronze."""
    download_batches(download_dir)
    land_batches(download_dir, data_root)


@app.command()
def build(data_root: str = "data") -> None:
    """Rebuild silver and gold from bronze and log the lineage."""
    silver = build_silver([load_batch(data_root, batch) for batch in list_bronze(data_root)])
    save_silver(silver, data_root)
    gold = build_gold(silver, data_root)
    save_gold(gold, data_root)
    rows = {split: len(gold[split]["labels"]) for split in SPLITS}
    print(f"silver: {len(silver)} rows, gold: {rows}")
    log_artifacts(data_root)


if __name__ == "__main__":
    app()
