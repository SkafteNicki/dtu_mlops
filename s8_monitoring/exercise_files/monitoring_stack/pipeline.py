"""The data pipeline: it rebuilds the training data from all labelled batches, raw -> processed.

    uv run python pipeline.py build --data-root $DATA_ROOT          # a folder or gs://<bucket>

The same command runs on a laptop and in the Cloud Run job. Under the data root:

    raw/images/<batch>/*.png         the images, landed once and never changed
    raw/labels/<batch>/labels.csv    the label snapshot of a batch: image, label, annotator, labeled_at
    processed/images.parquet         the image table, one row per labelled image: path, sha256, batch, label, width,
                                     height, split
    processed/{train,val,test}.pt    {"images": uint8 N x 3 x 64 x 64, "labels": int64 N}, in the table's row order

Every run rebuilds processed/ from all of raw/. A batch without a label snapshot is a pending batch: it is
skipped. In a labelled batch, an image without exactly one label, a label that is not a class, the same image twice
(across all batches) or an image that can't be read fails pandera's validation, and with it the flow: the run exits
with 1. Fix a failing batch with a reviewed rule in data_rules.csv (path, action drop or relabel, label, reason),
never by editing raw/.

Unless WANDB_MODE is disabled, two W&B runs record the lineage: log-raw logs rps-raw (a reference to raw/), and
build-processed uses it and logs rps-processed, the versioned output that training uses. Environment: WANDB_PROJECT
(default s8-monitoring).
"""

import argparse
import csv
import hashlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import torch
from dataset import CLASSES, IMAGE_SUFFIXES, BadImageError, decode, preprocess
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from window import Storage

SPLITS = ("train", "val", "test")
RULES = Path(__file__).with_name("data_rules.csv")

TABLE = pa.DataFrameSchema(
    {
        "path": pa.Column(str, pa.Check.str_matches(r"^raw/images/[a-z0-9][a-z0-9-]{2,62}/[^/]+$"), unique=True),
        "sha256": pa.Column(str, pa.Check.str_matches(r"^[0-9a-f]{64}$"), unique=True),
        "batch": pa.Column(str),
        "label": pa.Column(str, pa.Check.isin(CLASSES)),
        "width": pa.Column("Int64", pa.Check.gt(0)),
        "height": pa.Column("Int64", pa.Check.gt(0)),
        "split": pa.Column(str, pa.Check.isin(SPLITS)),
    },
    strict=True,
    ordered=True,
)
RULE_SCHEMA = pa.DataFrameSchema(
    {
        "path": pa.Column(str, pa.Check.str_startswith("raw/images/"), unique=True),
        "action": pa.Column(str, pa.Check.isin(["drop", "relabel"])),
        "label": pa.Column(str, pa.Check.isin([*CLASSES, ""])),
        "reason": pa.Column(str, pa.Check.str_length(min_value=1)),
    },
    strict=True,
)


def split_of(sha256: str) -> str:
    """The split of an image, from its content: the same image always lands in the same split."""
    bucket = int(sha256, 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"  # noqa: PLR2004


@task(cache_policy=NO_CACHE)
def read_raw(data_root: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The images of the labelled batches (path, batch, sha256, size), their label rows, and their pixels.

    Pending batches are skipped.
    """
    storage = Storage(data_root)
    names = [n for n in storage.names("raw/images/") if n.lower().endswith(IMAGE_SUFFIXES)]
    batches = sorted({n.split("/")[2] for n in names})
    snapshots = set(storage.names("raw/labels/"))
    images, labels, pixels = [], [], {}
    for batch in batches:
        batch_names = [n for n in names if n.split("/")[2] == batch]
        snapshot = f"raw/labels/{batch}/labels.csv"
        if snapshot not in snapshots:
            print(f"{batch} pending: {len(batch_names)} images, no labels")
            continue
        rows = list(csv.DictReader(io.StringIO(storage.read([snapshot])[snapshot].decode())))
        # The course's published label files (batch-000, batch-001) still call the raw folder bronze/.
        paths = [re.sub("^bronze/", "raw/", r.get("image") or "") for r in rows]
        labels += [{"path": p, "label": r.get("label"), "snapshot": batch} for p, r in zip(paths, rows, strict=True)]
        for start in range(0, len(batch_names), 256):  # a few hundred images at a time keeps the memory small
            for name, data in storage.read(batch_names[start : start + 256]).items():
                row = {"path": name, "batch": batch, "sha256": hashlib.sha256(data).hexdigest()}
                try:
                    img = decode(data)
                    row |= {"width": img.width, "height": img.height}
                    pixels[name] = preprocess(img).mul(255).round().to(torch.uint8)
                except BadImageError:
                    row |= {"width": None, "height": None}  # not readable: the validation reports it
                images.append(row)
        print(f"{batch}: {len(batch_names)} images, {len(rows)} labels")
    columns = ["path", "batch", "sha256", "width", "height"]
    return pd.DataFrame(images, columns=columns), pd.DataFrame(labels, columns=["path", "label", "snapshot"]), pixels


def read_rules(path: Path) -> pd.DataFrame:
    """The reviewed fixes: one row per raw path, ``drop`` it or ``relabel`` it to ``label``, with a reason."""
    rules = pd.read_csv(path, dtype=str, keep_default_na=False)
    return RULE_SCHEMA.validate(rules, lazy=True)


@task(cache_policy=NO_CACHE)
def build_table(images: pd.DataFrame, labels: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Join images and labels, apply the rules, add the split, and validate: one row per labelled image."""
    dropped = set(rules.loc[rules["action"] == "drop", "path"])
    relabel = rules[(rules["action"] == "relabel") & rules["path"].isin(images["path"])]  # labelled batches only
    images = images[~images["path"].isin(dropped)]
    labels = labels[~labels["path"].isin(dropped) & ~labels["path"].isin(relabel["path"])]
    labels = pd.concat([labels, relabel[["path", "label"]]])  # a relabelled image has exactly the rule's label

    table = images.merge(labels[["path", "label"]], on="path", how="outer")  # unmatched rows on either side: NaN
    table["split"] = table["sha256"].map(split_of, na_action="ignore")
    table = table.astype({"width": "Int64", "height": "Int64"})
    table = table[list(TABLE.columns)].sort_values(["batch", "path"], ignore_index=True)
    return TABLE.validate(table, lazy=True)  # lazy: report every problem at once, not only the first


@task(cache_policy=NO_CACHE)
def build_tensors(table: pd.DataFrame, pixels: dict, folder: Path) -> dict[str, int]:
    """Write train.pt, val.pt and test.pt into ``folder``, in the table's row order. Returns the rows per split."""
    rows = {}
    for split in SPLITS:
        part = table[table["split"] == split]
        images = torch.stack([pixels[p] for p in part["path"]]) if len(part) else torch.zeros((0, 3, 64, 64))
        labels = torch.tensor([CLASSES.index(label) for label in part["label"]], dtype=torch.int64)
        torch.save({"images": images.to(torch.uint8), "labels": labels}, folder / f"{split}.pt")
        rows[split] = len(part)
    return rows


@task(cache_policy=NO_CACHE)
def log_lineage(data_root: str, folder: Path, rows: dict[str, int]) -> None:
    """Two W&B runs: one logs what raw/ holds, the other uses that artifact and logs processed/."""
    if os.environ.get("WANDB_MODE") == "disabled":
        print("WANDB_MODE is disabled: no lineage is logged")
        return
    import wandb

    project = os.environ.get("WANDB_PROJECT", "s8-monitoring")
    local = "://" not in data_root
    raw_uri = Path(data_root, "raw").resolve().as_uri() if local else data_root.rstrip("/") + "/raw"
    with wandb.init(project=project, job_type="log-raw") as run:
        raw = wandb.Artifact("rps-raw", type="dataset")
        raw.add_reference(raw_uri)  # not copied: W&B records each object's checksum (and version, in a bucket)
        raw = run.log_artifact(raw).wait()
    with wandb.init(project=project, job_type="build-processed") as run:
        run.use_artifact(raw)
        processed = wandb.Artifact("rps-processed", type="dataset", metadata={"rows": rows, "classes": list(CLASSES)})
        for name in ("images.parquet", *(f"{split}.pt" for split in SPLITS)):
            processed.add_file(str(folder / name))
        processed = run.log_artifact(processed).wait()
        print(f"logged {processed.source_name} to W&B")


@flow(name="build", log_prints=True)
def build(data_root: str, rules: Path = RULES) -> None:
    """Rebuild processed/ from all labelled batches in raw/."""
    storage = Storage(data_root)
    images, labels, pixels = read_raw(data_root)
    table = build_table(images, labels, read_rules(rules))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        table.to_parquet(folder / "images.parquet", index=False)
        rows = build_tensors(table, pixels, folder)
        # processed/ is rebuilt each run, so its files are overwritten; raw/ never is.
        for name in ("images.parquet", *(f"{split}.pt" for split in SPLITS)):
            storage.write(f"processed/{name}", (folder / name).read_bytes(), overwrite=True)
        print(f"processed: {len(table)} images, {rows}")
        log_lineage(data_root, folder, rows)


def main() -> None:
    """The pipeline's one entrypoint: ``build``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--data-root", required=True, help="a folder or gs://<bucket>")
    parser.add_argument("--rules", type=Path, default=RULES, help="the reviewed fixes (default: data_rules.csv)")
    args = parser.parse_args()
    try:
        build(args.data_root, args.rules)
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases.assign(path=err.failure_cases["index"].map(err.data["path"]))
        cases = cases[["column", "check", "failure_case", "path"]]
        print(f"validation failed, {len(cases)} problems:\n{cases.head(20).to_string(index=False)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
