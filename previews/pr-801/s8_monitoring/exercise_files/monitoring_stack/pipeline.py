"""A minimal stand-in for the build flow of your Data foundations pipeline: bronze -> silver -> gold.

    uv run python pipeline.py build --data-root $DATA_ROOT          # a folder or gs://<bucket>

If you have your own Data foundations pipeline, run that instead: it has the same entrypoint and the same layout. This
file does the same job in a few lines, so that the loop runs without it. Under the data root:

    bronze/images/<batch>/*.png         the images, landed once and never changed
    bronze/labels/<batch>/labels.csv    the label snapshot of a batch: image, label, annotator, labeled_at
    silver/images.parquet               one row per labelled image: path, sha256, batch, label, width, height, split
    gold/{train,val,test}.pt            {"images": uint8 N x 3 x 64 x 64, "labels": int64 N}, in silver's row order

Every run rebuilds silver and gold from all of bronze. A batch without a label snapshot is a pending batch: it is
skipped. In a labelled batch, an image without exactly one label, a label that is not a class, the same image twice
(across all batches) or an image that can't be read fails pandera's validation, and with it the flow: the run exits
with 1. Fix a failing batch with a reviewed rule in silver_rules.csv (path, action drop or relabel, label, reason),
never by editing bronze.

Unless WANDB_MODE is disabled, three W&B runs record the lineage: log-bronze logs rps-bronze (a reference to bronze/),
build-silver uses it and logs rps-silver, build-gold uses that and logs rps-gold, the versioned output that training
uses. Environment: WANDB_PROJECT (default s8-monitoring).
"""

import argparse
import csv
import hashlib
import io
import os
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
RULES = Path(__file__).with_name("silver_rules.csv")

SILVER = pa.DataFrameSchema(
    {
        "path": pa.Column(str, pa.Check.str_matches(r"^bronze/images/[a-z0-9][a-z0-9-]{2,62}/[^/]+$"), unique=True),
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
        "path": pa.Column(str, pa.Check.str_startswith("bronze/images/"), unique=True),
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
def read_bronze(data_root: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The images of the labelled batches (path, batch, sha256, size), their label rows, and their pixels for gold.

    Pending batches are skipped.
    """
    storage = Storage(data_root)
    names = [n for n in storage.names("bronze/images/") if n.lower().endswith(IMAGE_SUFFIXES)]
    batches = sorted({n.split("/")[2] for n in names})
    snapshots = set(storage.names("bronze/labels/"))
    images, labels, pixels = [], [], {}
    for batch in batches:
        batch_names = [n for n in names if n.split("/")[2] == batch]
        snapshot = f"bronze/labels/{batch}/labels.csv"
        if snapshot not in snapshots:
            print(f"{batch} pending: {len(batch_names)} images, no labels")
            continue
        rows = list(csv.DictReader(io.StringIO(storage.read([snapshot])[snapshot].decode())))
        labels += [{"path": r.get("image"), "label": r.get("label"), "snapshot": batch} for r in rows]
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
    """The reviewed fixes: one row per bronze path, ``drop`` it or ``relabel`` it to ``label``, with a reason."""
    rules = pd.read_csv(path, dtype=str, keep_default_na=False)
    return RULE_SCHEMA.validate(rules, lazy=True)


@task(cache_policy=NO_CACHE)
def build_silver(images: pd.DataFrame, labels: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Join images and labels, apply the rules, add the split, and validate: one row per labelled image."""
    dropped = set(rules.loc[rules["action"] == "drop", "path"])
    relabel = rules[(rules["action"] == "relabel") & rules["path"].isin(images["path"])]  # labelled batches only
    images = images[~images["path"].isin(dropped)]
    labels = labels[~labels["path"].isin(dropped) & ~labels["path"].isin(relabel["path"])]
    labels = pd.concat([labels, relabel[["path", "label"]]])  # a relabelled image has exactly the rule's label

    silver = images.merge(labels[["path", "label"]], on="path", how="outer")  # unmatched rows on either side: NaN
    silver["split"] = silver["sha256"].map(split_of, na_action="ignore")
    silver = silver.astype({"width": "Int64", "height": "Int64"})
    silver = silver[list(SILVER.columns)].sort_values(["batch", "path"], ignore_index=True)
    return SILVER.validate(silver, lazy=True)  # lazy: report every problem at once, not only the first


@task(cache_policy=NO_CACHE)
def build_gold(silver: pd.DataFrame, pixels: dict, folder: Path) -> dict[str, int]:
    """Write train.pt, val.pt and test.pt into ``folder``, in silver's row order. Returns the rows per split."""
    rows = {}
    for split in SPLITS:
        part = silver[silver["split"] == split]
        images = torch.stack([pixels[p] for p in part["path"]]) if len(part) else torch.zeros((0, 3, 64, 64))
        labels = torch.tensor([CLASSES.index(label) for label in part["label"]], dtype=torch.int64)
        torch.save({"images": images.to(torch.uint8), "labels": labels}, folder / f"{split}.pt")
        rows[split] = len(part)
    return rows


@task(cache_policy=NO_CACHE)
def log_lineage(data_root: str, folder: Path, silver_rows: int, gold_rows: dict[str, int]) -> None:
    """Three W&B runs: bronze -> silver -> gold, each using the artifact the last one logged."""
    if os.environ.get("WANDB_MODE") == "disabled":
        print("WANDB_MODE is disabled: no lineage is logged")
        return
    import wandb

    project = os.environ.get("WANDB_PROJECT", "s8-monitoring")
    local = "://" not in data_root
    bronze_uri = Path(data_root, "bronze").resolve().as_uri() if local else data_root.rstrip("/") + "/bronze"
    with wandb.init(project=project, job_type="log-bronze") as run:
        bronze = wandb.Artifact("rps-bronze", type="dataset")
        bronze.add_reference(bronze_uri)  # not copied: W&B records each object's checksum (and version, in a bucket)
        bronze = run.log_artifact(bronze).wait()
    with wandb.init(project=project, job_type="build-silver") as run:
        run.use_artifact(bronze)
        silver = wandb.Artifact("rps-silver", type="dataset", metadata={"rows": silver_rows})
        silver.add_file(str(folder / "images.parquet"))
        silver = run.log_artifact(silver).wait()
    with wandb.init(project=project, job_type="build-gold") as run:
        run.use_artifact(silver)
        gold = wandb.Artifact("rps-gold", type="dataset", metadata={"rows": gold_rows, "classes": list(CLASSES)})
        for split in SPLITS:
            gold.add_file(str(folder / f"{split}.pt"))
        gold = run.log_artifact(gold).wait()
        print(f"logged {gold.source_name} to W&B")


@flow(name="build", log_prints=True)
def build(data_root: str, rules: Path = RULES) -> None:
    """Rebuild silver and gold from all labelled batches in bronze."""
    storage = Storage(data_root)
    images, labels, pixels = read_bronze(data_root)
    silver = build_silver(images, labels, read_rules(rules))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        silver.to_parquet(folder / "images.parquet", index=False)
        gold_rows = build_gold(silver, pixels, folder)
        # silver and gold are rebuilt each run, so they are overwritten; bronze never is.
        storage.write("silver/images.parquet", (folder / "images.parquet").read_bytes(), overwrite=True)
        for split in SPLITS:
            storage.write(f"gold/{split}.pt", (folder / f"{split}.pt").read_bytes(), overwrite=True)
        print(f"silver: {len(silver)} images; gold: {gold_rows}")
        log_lineage(data_root, folder, len(silver), gold_rows)


def main() -> None:
    """The pipeline's one entrypoint: ``build``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--data-root", required=True, help="a folder or gs://<bucket>")
    parser.add_argument("--rules", type=Path, default=RULES, help="the reviewed fixes (default: silver_rules.csv)")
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
