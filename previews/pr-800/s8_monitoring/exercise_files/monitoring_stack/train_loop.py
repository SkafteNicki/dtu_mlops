"""Train a candidate model on the latest gold data, and evaluate it and the live model on the holdout set.

    python train_loop.py --holdout $DATA_ROOT/holdout --evaluation $DATA_ROOT/evaluations/<id>.json \
        --storage gs://$BUCKET [--epochs 10]

This is what the Vertex AI custom job runs (trainer.dockerfile, train_on_vertex.sh). Step by step:

1. Training data: rps-gold:latest from W&B, the versioned output of the pipeline. Gold has no batch column, so the
   batch of every training row comes from its lineage: the run that logged gold used rps-silver, whose rows are in the
   same order.
2. Training: train.py's recipe, from scratch, but every bronze batch contributes equally to an epoch. The candidate is
   logged as rps-classifier and linked to the registry, without the alias production: it is not live yet.
3. Evaluation, in a separate W&B run: the candidate and the live model (alias production) on the holdout set.
4. The candidate's reference features go next to the production window (--storage), so the drift job has them the
   moment the candidate goes live. They are written once per model version and never replaced.
5. The evaluation, the JSON file the gate reads, is written create-only to --evaluation.

W&B: WANDB_API_KEY, or WANDB_SECRET=projects/<project>/secrets/<name>/versions/latest to fetch it from Secret Manager
with the job's service account (a Vertex job can't get secrets as environment variables). WANDB_PROJECT (default
s8-monitoring) and WANDB_ENTITY as for train.py. WANDB_REGISTRY_MODEL as for reference.py.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dataset import CLASSES, IMAGE_SUFFIXES, decode, preprocess
from model import MyAwesomeModel, load_checkpoint, save_checkpoint
from reference import REGISTRY_MODEL, compute_reference
from torch.utils.data import WeightedRandomSampler
from train import AUGMENT, evaluate
from window import Reference, Storage, reference_name

SECRET_NAME = re.compile(r"projects/[^/]+/secrets/[^/]+/versions/[^/]+")


def batch_weights(batches: list[str]) -> torch.Tensor:
    """One sampling weight per training row, so that every batch has the same total weight: 1 / (rows in its batch)."""
    counts = Counter(batches)
    return torch.tensor([1.0 / counts[batch] for batch in batches], dtype=torch.double)


def train_batches(silver: pd.DataFrame, train_labels: torch.Tensor) -> list[str]:
    """The batch of every row of gold's train split, from the silver table gold was built from."""
    part = silver[silver["split"] == "train"]
    labels = torch.tensor([CLASSES.index(label) for label in part["label"]])
    if len(part) != len(train_labels) or not torch.equal(labels, train_labels):
        msg = "silver's train rows don't match gold's train split: is this the silver table gold was built from?"
        raise SystemExit(msg)
    return part["batch"].tolist()


def train_candidate(
    images: torch.Tensor, labels: torch.Tensor, batches: list[str], epochs: int, lr: float = 1e-3, batch_size: int = 32
) -> MyAwesomeModel:
    """train.py's recipe from scratch, drawing the rows of every epoch so that each batch contributes equally."""
    torch.manual_seed(0)
    x, y = images.float() / 255, labels
    sampler = WeightedRandomSampler(batch_weights(batches), num_samples=len(x), replacement=True)
    model = MyAwesomeModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        for batch in torch.tensor(list(sampler)).split(batch_size):
            optimizer.zero_grad()
            loss_fn(model(torch.stack([AUGMENT(img) for img in x[batch]])), y[batch]).backward()
            optimizer.step()
        print(f"epoch {epoch + 1}/{epochs} done", flush=True)
    return model


def load_holdout(uri: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """The holdout set, ``<uri>/<class>/<image>``: images, labels, and what identifies it (uri, n, sha256)."""
    storage = Storage(uri)
    files = storage.read([n for n in storage.names("") if n.lower().endswith(IMAGE_SUFFIXES)])
    images, labels, lines = [], [], []
    for name, data in sorted(files.items()):
        folder = name.split("/")[0]
        if folder not in CLASSES:
            msg = f"{uri}/{name}: the holdout set has one folder per class {CLASSES}, nothing else"
            raise SystemExit(msg)
        images.append(preprocess(decode(data)))
        labels.append(CLASSES.index(folder))
        lines.append(f"{name} {hashlib.sha256(data).hexdigest()}")
    if not images:
        msg = f"no holdout images in {uri}/<class>/"
        raise SystemExit(msg)
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()  # changes when any photo is added, removed or edited
    return torch.stack(images), torch.tensor(labels), {"uri": uri, "n": len(images), "sha256": digest}


def holdout_metrics(model: MyAwesomeModel, images: torch.Tensor, labels: torch.Tensor) -> dict:
    """What the gate compares: the accuracy on the holdout set and the number of holdout images."""
    return {"accuracy": round(evaluate(model, images, labels), 4), "n": len(labels)}


def split_uri(uri: str) -> tuple[Storage, str]:
    """``gs://bucket/evaluations/x.json`` -> (the storage of gs://bucket/evaluations, ``x.json``)."""
    folder, _, name = uri.rstrip("/").rpartition("/")
    return Storage(folder), name


def write_evaluation(uri: str, evaluation: dict) -> None:
    """Write the evaluation create-only: every run of the loop has its own file, and none is ever replaced."""
    storage, name = split_uri(uri)
    storage.write(name, json.dumps(evaluation, indent=2).encode())


def store_reference(uri: str, model_version: str, reference: Reference) -> str:
    """Store the reference features of ``model_version`` next to the window, create-only.

    The model version is a hash of the checkpoint, so features already stored under it belong to this very model:
    retraining on unchanged gold gives the same model, and a rerun of the job finds the features of its first attempt.
    Both keep what is there. The job's service account may only create objects next to the window, not replace them.
    """
    from google.api_core.exceptions import PreconditionFailed  # what a bucket answers when the object exists

    buf = io.BytesIO()
    np.savez(buf, **reference._asdict())
    path = f"{uri.rstrip('/')}/{reference_name(model_version)}"
    try:
        Storage(uri).write(reference_name(model_version), buf.getvalue())
    except (FileExistsError, PreconditionFailed):
        return f"{path} (already stored: this model version was trained before)"
    return path


def wandb_key_from_secret() -> None:
    """Fetch the W&B API key from Secret Manager with the job's own identity, unless WANDB_API_KEY is set."""
    secret = os.environ.get("WANDB_SECRET", "")
    if os.environ.get("WANDB_API_KEY") or not secret:
        return
    if not SECRET_NAME.fullmatch(secret):
        msg = f"WANDB_SECRET must look like projects/<project>/secrets/<name>/versions/<version>, not {secret!r}"
        raise SystemExit(msg)
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    url = f"https://secretmanager.googleapis.com/v1/{secret}:access"
    response = AuthorizedSession(credentials).get(url, timeout=30)
    response.raise_for_status()
    os.environ["WANDB_API_KEY"] = base64.b64decode(response.json()["payload"]["data"]).decode().strip()


def main() -> None:  # noqa: PLR0915
    """Train, log, evaluate, store the reference features and write the evaluation."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--holdout", required=True, help="the holdout set: a folder or gs://<bucket>/holdout")
    parser.add_argument("--evaluation", required=True, help="where the evaluation goes: .../evaluations/<id>.json")
    parser.add_argument("--storage", default=os.environ.get("STORAGE_URI"), help="the window's folder or gs://<bucket>")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if not args.storage:
        parser.error("set --storage or STORAGE_URI")
    storage, name = split_uri(args.evaluation)
    if storage.read([name]):  # fail now, not after half an hour of training
        msg = f"{args.evaluation} exists: every run writes a new evaluation"
        raise SystemExit(msg)
    x_holdout, y_holdout, holdout = load_holdout(args.holdout)
    print(f"holdout set: {holdout['n']} images in {holdout['uri']}")

    wandb_key_from_secret()
    import wandb

    project = os.environ.get("WANDB_PROJECT", "s8-monitoring")
    gold = wandb.Api(overrides={"project": project}).artifact("rps-gold:latest", type="dataset")
    silver_artifacts = [a for a in gold.logged_by().used_artifacts() if a.name.split(":")[0] == "rps-silver"]
    if len(silver_artifacts) != 1:
        msg = f"the run that logged {gold.source_name} used {len(silver_artifacts)} rps-silver artifacts, not one"
        raise SystemExit(msg)

    with tempfile.TemporaryDirectory() as tmp, wandb.init(project=project, job_type="train") as run:
        run.use_artifact(gold)  # the only dataset this run uses: reference.py finds it as the reference data
        gold_dir = Path(gold.download(root=f"{tmp}/gold"))
        train = torch.load(gold_dir / "train.pt", weights_only=True)
        test = torch.load(gold_dir / "test.pt", weights_only=True)
        silver = pd.read_parquet(Path(silver_artifacts[0].download(root=f"{tmp}/silver")) / "images.parquet")
        batches = train_batches(silver, train["labels"])
        print(f"training on {gold.source_name}: {len(batches)} images, per batch {dict(Counter(batches))}", flush=True)

        model = train_candidate(train["images"], train["labels"], batches, args.epochs)
        test_accuracy = evaluate(model, test["images"].float() / 255, test["labels"])
        save_checkpoint(model, Path(tmp, "model.pth"))
        _, version = load_checkpoint(Path(tmp, "model.pth"))
        candidate = wandb.Artifact(
            "rps-classifier", type="model", metadata={"version": version, "test_accuracy": test_accuracy}
        )
        candidate.add_file(str(Path(tmp, "model.pth")))
        run.log_artifact(candidate)
        linked = run.link_artifact(candidate, REGISTRY_MODEL)  # no alias production: the gate decides that
        candidate_name = f"{REGISTRY_MODEL}:{linked.version}"
        print(f"candidate {version}: test accuracy {test_accuracy:.3f}, linked as {candidate_name}")

    with tempfile.TemporaryDirectory() as tmp, wandb.init(project=project, job_type="evaluate") as run:
        run.use_artifact(candidate_name)  # both models are inputs of the evaluation, in the lineage
        live_artifact = run.use_artifact(f"{REGISTRY_MODEL}:production")
        live_name = f"{REGISTRY_MODEL}:{live_artifact.version}"
        live, live_version = load_checkpoint(next(Path(live_artifact.download(root=tmp)).glob("*.pth")))
        candidate_metrics = holdout_metrics(model, x_holdout, y_holdout)
        live_metrics = holdout_metrics(live, x_holdout, y_holdout)
        evaluation = {
            "holdout": holdout,
            "candidate": {"model_version": version, "artifact": candidate_name} | candidate_metrics,
            "live": {"model_version": live_version, "artifact": live_name} | live_metrics,
            "wandb_run": run.url,
            "gold": gold.source_name,
        }
        run.summary.update(
            {"candidate_accuracy": evaluation["candidate"]["accuracy"], "live_accuracy": evaluation["live"]["accuracy"]}
        )
        print(json.dumps(evaluation, indent=2))

    # The drift job compares the window with the reference data of the model that answered it: store the candidate's
    # now, so that it is there the moment the candidate is promoted.
    path = store_reference(args.storage, version, compute_reference(model.eval(), train["images"]))
    print(f"reference features of the candidate: {path}")
    write_evaluation(args.evaluation, evaluation)
    print(f"wrote {args.evaluation}")


if __name__ == "__main__":
    main()
