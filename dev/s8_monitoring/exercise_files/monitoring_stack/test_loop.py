"""Tests for the loop by hand: landing a window, the label export, the pipeline and the trainer's pure parts.

    uv run pytest s8_monitoring/exercise_files/monitoring_stack/test_loop.py

Fast and offline: synthetic images in temporary folders instead of buckets, a temporary Prefect server, W&B disabled.
No Label Studio, network, Docker or credentials are needed. To test your own export_labels.py, change the import
below from export_labels_solution to export_labels.
"""

import csv
import io
import json
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
import torch
from dataset import CLASSES
from export_labels_solution import snapshot_rows, to_csv, write_snapshot
from gate_solution import decide
from label_batch import create_project, holdout_fingerprints, land, select, window_images
from PIL import Image
from pipeline import build, main, read_raw, split_of  # imports Prefect, which sets up its logging once
from train_loop import batch_weights, holdout_metrics, load_holdout, store_reference, train_batches, write_evaluation
from window import Reference, Storage, Window, read_reference

BUCKET = "gs://my-project-data"
BATCH = "batch-002"
SINCE, UNTIL = datetime(2026, 12, 22, 10, tzinfo=UTC), datetime(2026, 12, 22, 11, tzinfo=UTC)


def photo(seed: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    """A synthetic photo: smooth random blobs, so every seed gives a clearly different image."""
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, size=(6, 8, 3)).astype(np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


def encode(img: Image.Image, fmt: str = "PNG") -> bytes:
    """An image as the bytes of a file."""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# --- landing a window: label_batch.py --------------------------------------------------------------------------------
@pytest.fixture
def window(tmp_path: Path) -> tuple[str, list[str]]:
    """A production window of six requests, written as the API writes it. Returns its folder and the ids."""
    uri, ids = str(tmp_path / "window"), []
    for seed in range(6):
        ids.append(uuid.uuid4().hex)
        record = {"time": f"2026-12-22T10:0{seed}:00.000+00:00", "id": ids[-1], "model_version": "sha-1"}
        Window(uri).save(photo(seed), record | {"predicted": "rock", "confidence": 0.9})
    return uri, ids


def test_landing_writes_a_new_pending_batch_and_skips_holdout_photos(tmp_path: Path, window: tuple) -> None:
    """The window's images land as <id>.png; the one that is a holdout photo (sent as traffic too) never does."""
    uri, ids = window
    data_root = Storage(str(tmp_path / "data"))
    data_root.write("holdout/rock/IMG_0001.jpg", encode(photo(3), "JPEG"))  # the original photo, as a JPEG
    images = window_images(Storage(uri), SINCE, UNTIL)
    assert set(images) == set(ids)
    selected = select(images, holdout_fingerprints(data_root), landed=set())
    assert set(selected) == set(ids) - {ids[3]}
    names = land(data_root, BATCH, selected)
    assert sorted(names) == sorted(f"raw/images/{BATCH}/{i}.png" for i in selected)
    assert data_root.names("raw/labels/") == []  # pending: no label snapshot yet


def test_an_unreadable_holdout_file_stops_the_landing(tmp_path: Path) -> None:
    """A file in holdout/ that is not an image cannot protect anything: the run stops and names it."""
    data_root = Storage(str(tmp_path / "data"))
    data_root.write("holdout/rock/notes.txt", b"not an image")
    with pytest.raises(SystemExit, match="holdout/rock/notes.txt is not an image"):
        holdout_fingerprints(data_root)


def test_a_project_whose_import_falls_short_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """If Label Studio never shows every image as a task, the run stops instead of announcing a complete project."""
    from types import SimpleNamespace

    gcs = SimpleNamespace(create=lambda **_: SimpleNamespace(id=1), sync=lambda **_: None)
    ls = SimpleNamespace(
        projects=SimpleNamespace(
            create=lambda **_: SimpleNamespace(id=7), get=lambda **_: SimpleNamespace(task_number=4)
        ),
        import_storage=SimpleNamespace(gcs=gcs),
    )
    monkeypatch.setattr("label_batch.time.sleep", lambda _: None)
    with pytest.raises(SystemExit, match="project 7 has 4 tasks, not 5"):
        create_project(ls, BATCH, BUCKET, n_images=5)


def test_raw_is_append_only(tmp_path: Path, window: tuple) -> None:
    """A batch that exists is never written again, and an image that was landed is never landed a second time."""
    uri, ids = window
    data_root = Storage(str(tmp_path / "data"))
    images = window_images(Storage(uri), SINCE, UNTIL)
    land(data_root, BATCH, images)
    with pytest.raises(SystemExit, match="append-only"):
        land(data_root, BATCH, images)
    assert select(images, {}, landed=set(ids[:4])).keys() == set(ids[4:])


def test_the_same_image_is_landed_once(tmp_path: Path, window: tuple) -> None:
    """A photo sent twice is stored twice as the same bytes; one copy lands. One that is already labelled, none."""
    import hashlib

    uri, ids = window
    storage = Storage(uri)
    record = {"time": "2026-12-22T10:30:00.000+00:00", "id": uuid.uuid4().hex, "model_version": "sha-1"}
    Window(uri).save(photo(0), record | {"predicted": "rock", "confidence": 0.9})  # photo(0) is ids[0] again
    images = window_images(storage, SINCE, UNTIL)
    assert len(images) == len(ids) + 1
    selected = select(images, {}, landed=set())
    assert len(selected) == len(ids)
    known = {hashlib.sha256(images[ids[1]]).hexdigest()}  # as if the image table already held the image of ids[1]
    assert ids[1] not in select(images, {}, landed=set(), known=known)


def test_a_window_record_with_a_strange_id_is_refused(tmp_path: Path) -> None:
    """The id becomes an object name in raw/: only the API's uuid4().hex is accepted."""
    storage = Storage(str(tmp_path / "window"))
    record = {"time": "2026-12-22T10:00:00+00:00", "id": "../../batch-000/x", "model_version": "sha-1"}
    storage.write("production/2026-12-22/evil.json", json.dumps(record).encode())
    with pytest.raises(SystemExit, match="id"):
        window_images(storage, SINCE, UNTIL)


# --- the label export: export_labels.py ------------------------------------------------------------------------------
IDS = [f"{i:032x}" for i in (0xA1, 0xB2, 0xC3)]  # sorted, with letters


def task(image_id: str, label: object = "rock", **changes: object) -> dict:
    """One task as Label Studio 1.23 exports it (the fields we read), with one annotation."""
    annotation = {
        "id": 1,
        "completed_by": 1,
        "result": [{"from_name": "label", "to_name": "image", "type": "choices", "value": {"choices": [label]}}],
        "was_cancelled": False,
        "created_at": "2026-12-22T10:33:04.729014Z",
        "updated_at": "2026-12-22T10:33:04.729063Z",
    } | changes
    return {"id": 7, "data": {"image": f"{BUCKET}/raw/images/{BATCH}/{image_id}.png"}, "annotations": [annotation]}


def test_a_complete_export_becomes_sorted_snapshot_rows() -> None:
    """One row per image, sorted, with the image path relative to the data root."""
    tasks = [task(IDS[2], "paper"), task(IDS[0], "rock"), task(IDS[1], "scissors")]
    rows = snapshot_rows(tasks, BUCKET, BATCH, set(IDS))
    assert [r["image"] for r in rows] == [f"raw/images/{BATCH}/{i}.png" for i in IDS]
    assert rows[0] == {
        "image": f"raw/images/{BATCH}/{IDS[0]}.png",
        "label": "rock",
        "annotator": "label-studio:1",
        "labeled_at": "2026-12-22T10:33:04Z",
    }


def test_a_skipped_annotation_next_to_a_real_one_is_ignored() -> None:
    """Cancelled annotations (skips) don't count; the one real annotation does."""
    tasks = [task(i) for i in IDS]
    tasks[0]["annotations"].append(task(IDS[0], "paper", was_cancelled=True)["annotations"][0])
    assert snapshot_rows(tasks, BUCKET, BATCH, set(IDS))[0]["label"] == "rock"


def hostile(tasks: list) -> list:
    """The other two images, correctly labelled, next to the tasks under test."""
    return tasks + [task(IDS[1]), task(IDS[2])]


@pytest.mark.parametrize(
    "tasks",
    [
        pytest.param({"tasks": []}, id="not a list"),
        pytest.param(hostile([{"id": 1, "data": {"image": f"gs://another-bucket/raw/images/{BATCH}/{IDS[0]}.png"}}])),
        pytest.param(hostile([{"id": 1, "data": {"image": f"{BUCKET}/raw/images/batch-000/{IDS[0]}.png"}}])),
        pytest.param(hostile([task(f"../batch-000/{IDS[0]}")]), id="path traversal"),
        pytest.param(hostile([task(IDS[0].upper())]), id="not lowercase hex"),
        pytest.param(hostile([{"id": 1, "data": {"image": ["a list"]}}]), id="image not a string"),
        pytest.param(hostile([{"id": 1, "data": "no dict"}]), id="data not a dict"),
        pytest.param(hostile(["a string"]), id="task not a dict"),
        pytest.param(hostile([task(IDS[0], was_cancelled=True)]), id="only a skip"),
        pytest.param(hostile([task(IDS[0]) | {"annotations": []}]), id="no annotation"),
        pytest.param(hostile([task(IDS[0]) | {"annotations": task(IDS[0])["annotations"] * 2}]), id="two annotations"),
        pytest.param(hostile([task(IDS[0], "lizard")]), id="unknown class"),
        pytest.param(hostile([task(IDS[0], ["rock"])]), id="nested choice"),
        pytest.param(hostile([task(IDS[0], result=[])]), id="empty result"),
        pytest.param(hostile([task(IDS[0], result=task(IDS[0])["annotations"][0]["result"] * 2)]), id="two results"),
        pytest.param(hostile([task(IDS[0], completed_by="someone@example.com")]), id="annotator not an id"),
        pytest.param(hostile([task(IDS[0], updated_at="yesterday", created_at=None)]), id="bad time"),
        pytest.param(hostile([task(IDS[0], updated_at="2026-12-22T10:33:04")]), id="time without time zone"),
        pytest.param(hostile([task(IDS[0]), task(IDS[0], "paper")]), id="labelled twice"),
        pytest.param([task(IDS[0]), task(IDS[1])], id="a landed image without a label"),
        pytest.param(hostile([task(IDS[0]), task(f"{99:032x}")]), id="a label for an image that was not landed"),
    ],
)
def test_a_hostile_or_incomplete_export_is_refused(tasks: object) -> None:
    """Anything but exactly one valid label for every landed image, and nothing else, writes no snapshot."""
    with pytest.raises(ValueError, match="not a complete set of labels"):
        snapshot_rows(tasks, BUCKET, BATCH, set(IDS))


def test_the_label_snapshot_is_written_once(tmp_path: Path) -> None:
    """The snapshot has the four columns of every labels.csv, and a second snapshot of the batch is refused."""
    storage = Storage(str(tmp_path))
    rows = snapshot_rows([task(i) for i in IDS], BUCKET, BATCH, set(IDS))
    name = write_snapshot(storage, BATCH, rows)
    assert name == f"raw/labels/{BATCH}/labels.csv"
    with (tmp_path / name).open() as f:
        written = list(csv.DictReader(f))
    assert list(written[0]) == ["image", "label", "annotator", "labeled_at"]
    assert written == rows
    with pytest.raises(SystemExit, match="written once"):
        write_snapshot(storage, BATCH, rows)
    assert (tmp_path / name).read_bytes() == to_csv(rows)


# --- the pipeline: pipeline.py ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def prefect_server() -> None:
    """A temporary Prefect server and database for the flow runs of this module (about 10 seconds to start)."""
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness(server_startup_timeout=120):
        yield


def labelled_batch(root: Path, batch: str, seeds: range, labels: list[str] | None = None) -> None:
    """Images and a label snapshot for ``batch`` under ``root/raw``."""
    rows = []
    for k, seed in enumerate(seeds):
        name = f"raw/images/{batch}/img-{seed:03d}.png"
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(encode(photo(seed, (96, 80))))
        label = labels[k] if labels else CLASSES[seed % 3]
        rows.append({"image": name, "label": label, "annotator": "test", "labeled_at": "2026-12-22T10:00:00Z"})
    (root / f"raw/labels/{batch}").mkdir(parents=True, exist_ok=True)
    (root / f"raw/labels/{batch}/labels.csv").write_bytes(to_csv(rows))


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A tiny raw/: batch-000 with 20 labelled images, and a pending batch of 3 images without labels."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
    labelled_batch(tmp_path, "batch-000", range(20))
    for seed in range(100, 103):
        (tmp_path / "raw/images/batch-001").mkdir(parents=True, exist_ok=True)
        (tmp_path / f"raw/images/batch-001/img-{seed}.png").write_bytes(encode(photo(seed)))
    return tmp_path


def rules_file(tmp_path: Path, *rows: str) -> Path:
    """A rules file with a header and ``rows``."""
    path = tmp_path / "data_rules.csv"
    path.write_text("\n".join(["path,action,label,reason", *rows]) + "\n")
    return path


def test_a_pending_batch_is_skipped(data_root: Path, capsys: pytest.CaptureFixture) -> None:
    """A batch without a label snapshot is not read, and the pipeline says so."""
    images, labels, pixels = read_raw.fn(str(data_root))  # .fn: the task's function itself, without Prefect
    assert "batch-001 pending: 3 images, no labels" in capsys.readouterr().out
    assert set(images["batch"]) == {"batch-000"}
    assert len(images) == len(labels) == len(pixels) == 20


def test_published_label_files_are_read(data_root: Path) -> None:
    """The label files of the published dataset call the raw folder bronze/: their labels must still find the images."""
    snapshot = data_root / "raw/labels/batch-000/labels.csv"
    snapshot.write_text(snapshot.read_text().replace("raw/images/", "bronze/images/"))
    images, labels, _ = read_raw.fn(str(data_root))
    assert set(labels["path"]) == set(images["path"])


def test_the_pipeline_builds_processed(data_root: Path, prefect_server: None) -> None:
    """The table has one row per labelled image, sorted, split by content; the tensors are in the table's order."""
    build(str(data_root), rules_file(data_root))
    table = pd.read_parquet(data_root / "processed/images.parquet")
    assert list(table.columns) == ["path", "sha256", "batch", "label", "width", "height", "split"]
    assert len(table) == 20
    assert table["path"].tolist() == sorted(table["path"])
    assert (table["split"] == table["sha256"].map(split_of)).all()
    for split in ("train", "val", "test"):
        tensors = torch.load(data_root / f"processed/{split}.pt", weights_only=True)
        part = table[table["split"] == split]
        assert tensors["images"].dtype == torch.uint8
        assert tensors["images"].shape == (len(part), 3, 64, 64)
        assert tensors["labels"].tolist() == [CLASSES.index(label) for label in part["label"]]


def test_a_failing_batch_fails_the_run_until_a_rule_fixes_it(
    data_root: Path, prefect_server: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A label that is not a class fails validation and the run exits with 1; a reviewed relabel rule fixes it."""
    labelled_batch(data_root, "batch-002", range(20, 23), labels=["rock", "lizard", "paper"])
    with pytest.raises(pa.errors.SchemaErrors, match="lizard"):
        build(str(data_root), rules_file(data_root))
    monkeypatch.setattr(
        sys, "argv", ["pipeline.py", "build", "--data-root", str(data_root), "--rules", str(rules_file(data_root))]
    )
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1

    rule = "raw/images/batch-002/img-021.png,relabel,scissors,annotator chose an unknown class (reviewed)"
    build(str(data_root), rules_file(data_root, rule))
    table = pd.read_parquet(data_root / "processed/images.parquet").set_index("path")
    assert table.loc["raw/images/batch-002/img-021.png", "label"] == "scissors"


@pytest.mark.parametrize("problem", ["same image twice", "image without a label", "unreadable image"])
def test_other_broken_batches_fail_validation(data_root: Path, prefect_server: None, problem: str) -> None:
    """The same image in two batches, a landed image without a label and a broken file all fail the run."""
    labelled_batch(data_root, "batch-002", range(20, 23), labels=["rock", "rock", "paper"])
    batch = data_root / "raw/images/batch-002"
    if problem == "same image twice":
        (batch / "img-020.png").write_bytes((data_root / "raw/images/batch-000/img-000.png").read_bytes())
    elif problem == "image without a label":
        (batch / "img-099.png").write_bytes(encode(photo(99)))
    else:
        (batch / "img-020.png").write_bytes(b"not an image")
    with pytest.raises(pa.errors.SchemaErrors):
        build(str(data_root), rules_file(data_root))


# --- the trainer: train_loop.py --------------------------------------------------------------------------------------
def test_every_batch_contributes_equally_to_an_epoch() -> None:
    """2,000 CGI images and 20 photos: each batch gets the same total weight, so half of an epoch is photos."""
    batches = ["batch-000"] * 2000 + ["batch-002"] * 20
    weights = batch_weights(batches)
    assert weights[:2000].sum() == pytest.approx(1.0)
    assert weights[2000:].sum() == pytest.approx(1.0)
    drawn = torch.multinomial(weights, 10_000, replacement=True, generator=torch.Generator().manual_seed(0))
    assert (drawn >= 2000).float().mean() == pytest.approx(0.5, abs=0.03)


def test_training_rows_get_their_batch_from_the_table() -> None:
    """train.pt's rows are the table's train rows in order; a table that doesn't match is refused."""
    table = pd.DataFrame(
        {"split": ["train", "test", "train"], "label": ["rock", "paper", "paper"], "batch": ["b-0", "b-0", "b-1"]}
    )
    assert train_batches(table, torch.tensor([1, 0])) == ["b-0", "b-1"]
    with pytest.raises(SystemExit):
        train_batches(table, torch.tensor([0, 1]))


def test_the_holdout_set_is_identified_by_its_contents(tmp_path: Path) -> None:
    """The n and sha256 describe exactly these photos: changing one changes the hash. Other folders are refused."""
    for k, name in enumerate(CLASSES):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.jpg").write_bytes(encode(photo(k), "JPEG"))
    images, labels, holdout = load_holdout(str(tmp_path))
    assert images.shape == (3, 3, 64, 64)
    assert labels.tolist() == [0, 1, 2]
    assert holdout == {"uri": str(tmp_path), "n": 3, "sha256": load_holdout(str(tmp_path))[2]["sha256"]}
    (tmp_path / "rock" / "a.jpg").write_bytes(encode(photo(10), "JPEG"))
    assert load_holdout(str(tmp_path))[2]["sha256"] != holdout["sha256"]
    (tmp_path / "lizard").mkdir()
    (tmp_path / "lizard" / "b.jpg").write_bytes(encode(photo(11), "JPEG"))
    with pytest.raises(SystemExit, match="one folder per class"):
        load_holdout(str(tmp_path))


def test_the_evaluation_is_what_the_gate_reads_and_is_written_once(tmp_path: Path) -> None:
    """The evaluation JSON holds the metrics the gate compares, and an evaluation is never replaced."""
    from model import MyAwesomeModel

    images, labels = torch.rand(6, 3, 64, 64), torch.tensor([0, 1, 2, 0, 1, 2])
    metrics = holdout_metrics(MyAwesomeModel(), images, labels)
    assert metrics["n"] == 6
    assert 0 <= metrics["accuracy"] <= 1
    evaluation = {
        "holdout": {"uri": "gs://b/holdout", "n": 6, "sha256": "0" * 64},
        "candidate": {"model_version": "sha-00000001", "artifact": "r:v2", "accuracy": 0.9, "n": 6},
        "live": {"model_version": "sha-00000002", "artifact": "r:v1"} | metrics | {"accuracy": 0.3},
        "wandb_run": "https://wandb.ai/x",
        "training_data": "rps-processed:v1",
    }
    uri = str(tmp_path / "evaluations" / "run-1.json")
    write_evaluation(uri, evaluation)
    read = json.loads(Path(uri).read_text())
    assert read == evaluation
    assert decide(read["candidate"], read["live"]) == "promote"
    with pytest.raises(FileExistsError):
        write_evaluation(uri, evaluation)


def test_the_reference_features_of_a_model_version_are_stored_once(tmp_path: Path) -> None:
    """Retraining the same model version keeps the stored features: the job may create objects, not replace them."""
    first = Reference(np.ones((4, 6)), np.array([0, 1, 2, 0]), np.full(4, 0.9))
    second = Reference(np.zeros((4, 6)), np.array([1, 1, 1, 1]), np.full(4, 0.5))
    path = store_reference(str(tmp_path), "sha-0000000a", first)
    assert path == f"{tmp_path}/reference-features/sha-0000000a.npz"
    assert "already stored" in store_reference(str(tmp_path), "sha-0000000a", second)
    np.testing.assert_array_equal(read_reference(str(tmp_path), "sha-0000000a").features, first.features)


# --- promotion: promote.py --------------------------------------------------------------------------------------------
def test_promotion_only_accepts_what_the_gate_promotes_in_a_well_formed_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """promote.py asks the gate again, and checks the artifact name and the version before it touches W&B."""
    import promote
    from promote import REGISTRY_MODEL, checked_candidate

    monkeypatch.setattr(promote, "decide", decide)  # promote.py imports your gate.py; test with the solution's

    live = {"model_version": "sha-00000002", "artifact": f"{REGISTRY_MODEL}:v1", "accuracy": 0.3, "n": 30}
    good = {"model_version": "sha-00000001", "artifact": f"{REGISTRY_MODEL}:v2", "accuracy": 0.9, "n": 30}
    assert checked_candidate({"candidate": good, "live": live}) == (f"{REGISTRY_MODEL}:v2", "sha-00000001")
    for candidate in [
        good | {"accuracy": 0.31},  # the gate says keep
        good | {"artifact": "someone-else/rps-classifier:v2"},
        good | {"artifact": f"{REGISTRY_MODEL}:production"},  # an alias, not a fixed version
        good | {"model_version": "../../x"},
    ]:
        with pytest.raises(SystemExit):
            checked_candidate({"candidate": candidate, "live": live})
    with pytest.raises(SystemExit, match="keep"):
        checked_candidate(["not", "a", "dict"])
