"""Tests for the exercise files of S4 Data foundations.

Fast and offline: small synthetic images, no Hub and no W&B server. The pipeline runs on a local folder and on an
in-memory file system, because S6 and S8 point the same code at a bucket: nothing may assume local paths.

    uv run --group exercises pytest tests/test_data_foundations.py
"""

from __future__ import annotations

import importlib.util
import io
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import fsspec
import numpy as np
import pandas as pd
import pytest
import typer
from PIL import Image
from typer.testing import CliRunner

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[1]
EXERCISE_FILES = REPO_ROOT / "s4_data_foundations" / "exercise_files"
sys.path.insert(0, str(EXERCISE_FILES))

import layers  # noqa: E402

PER_CLASS = 20


def png(seed: int, size: tuple[int, int] = (90, 70)) -> bytes:
    """A small image that is different for every seed."""
    pixels = np.random.default_rng(seed).integers(0, 255, size=(7, 9, 4), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).resize(size).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _no_wandb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture
def download(tmp_path: Path) -> Path:
    """A download folder like the mirror's: a labeled batch, an unlabeled one, and folders that must not land."""
    folder = tmp_path / "rps"
    for batch in ["batch-000", "batch-001"]:
        (folder / "images" / batch).mkdir(parents=True)
    rows = ["image,label,annotator,labeled_at"]
    for i in range(3 * PER_CLASS):
        name = f"img-{i:03d}.png"
        (folder / "images/batch-000" / name).write_bytes(png(i))
        rows.append(f"bronze/images/batch-000/{name},{layers.CLASSES[i % 3]},original,2019-02-01T00:00:00Z")
    for i in range(5):
        (folder / "images/batch-001" / f"img-{i:03d}.png").write_bytes(png(1000 + i))
    (folder / "labels/batch-000").mkdir(parents=True)
    (folder / "labels/batch-000/labels.csv").write_text("\n".join(rows) + "\n")
    (folder / "reference/batch-001").mkdir(parents=True)
    (folder / "reference/batch-001/labels.csv").write_text("image,label,annotator,labeled_at\n")
    (folder / "images/.DS_Store").write_bytes(b"macOS")
    (folder / "images/batch-000/.DS_Store").write_bytes(b"macOS")
    return folder


@pytest.fixture(params=["local", "memory"])
def data_root(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    """An empty data root, as a folder and as a "bucket"."""
    return str(tmp_path / "data") if request.param == "local" else f"memory://{uuid.uuid4().hex}"


def files(data_root: str) -> dict[str, bytes]:
    """The content of every file below the data root."""
    fs, root = fsspec.url_to_fs(data_root)
    return {path.removeprefix(f"{root}/"): fs.cat_file(path) for path in fs.find(root)}


def write(data_root: str, path: str, data: bytes) -> None:
    """Write one file below the data root."""
    with fsspec.open(f"{data_root}/{path}", "wb") as f:
        f.write(data)


def s2_module(name: str) -> ModuleType:
    """A solution file of S2, which students have as ``<name>.py`` in their project."""
    path = REPO_ROOT / "s2_organisation_and_version_control/exercise_files" / f"{name}_solution.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def silver_of(data_root: str) -> pd.DataFrame:
    """Build silver as the ``build`` command does."""
    return layers.build_silver([layers.load_batch(data_root, batch) for batch in layers.list_bronze(data_root)])


# --- data layers ---------------------------------------------------------------------------------------------------
def test_land_is_append_only_and_resumable(download: Path, data_root: str, capsys: pytest.CaptureFixture) -> None:
    """Landing copies what is missing or incomplete, and nothing else."""
    layers.land_batches(str(download), data_root)
    landed = files(data_root)
    assert len(landed) == 3 * PER_CLASS + 5 + 1
    assert all(path.startswith("bronze/") for path in landed)
    assert "bronze/labels/batch-001/labels.csv" not in landed

    layers.land_batches(str(download), data_root)
    assert files(data_root) == landed
    assert "bronze/images/batch-000: 0 new\n" in capsys.readouterr().out

    fs, root = fsspec.url_to_fs(data_root)
    fs.rm_file(f"{root}/bronze/images/batch-000/img-000.png")
    write(data_root, "bronze/images/batch-000/img-001.png", b"half a file")
    write(data_root, "bronze/labels/batch-001/labels.csv", b"my own labels")
    layers.land_batches(str(download), data_root)
    assert files(data_root) == landed | {"bronze/labels/batch-001/labels.csv": b"my own labels"}


def test_labels_land_after_all_images(monkeypatch: pytest.MonkeyPatch, download: Path, data_root: str) -> None:
    """A copy that is interrupted during the images leaves only pending batches behind."""
    fs, _ = fsspec.url_to_fs(data_root)
    copied = []
    put = type(fs).put
    monkeypatch.setattr(type(fs), "put", lambda self, src, dst: copied.extend(dst) or put(self, src, dst))
    layers.land_batches(str(download), data_root)
    assert len(copied) == 3 * PER_CLASS + 5 + 1
    assert copied[-1].endswith("bronze/labels/batch-000/labels.csv")


def test_land_works_before_there_is_a_second_command(monkeypatch: pytest.MonkeyPatch, download: Path) -> None:
    """Students run ``land`` before they write ``build``; typer drops the name of an only command without a callback."""
    app = typer.Typer()
    app.registered_callback = layers.app.registered_callback
    app.registered_commands = [c for c in layers.app.registered_commands if c.callback.__name__ == "land"]
    assert len(app.registered_commands) == 1
    monkeypatch.setattr(layers, "snapshot_download", lambda repo, **kwargs: None)
    root = str(download.parent / "data")
    # not --help: that also exits with 0 when typer does not know the name `land`
    result = CliRunner().invoke(app, ["land", "--download-dir", str(download), "--data-root", root])
    assert result.exit_code == 0, result.output
    assert "bronze/images/batch-001: 5 new" in result.output


def test_land_command_downloads_only_images_and_labels(monkeypatch: pytest.MonkeyPatch, download: Path) -> None:
    """The Hub is asked for the pinned revision, into the folder the student already has."""
    calls = []
    monkeypatch.setattr(layers, "snapshot_download", lambda repo, **kwargs: calls.append((repo, kwargs)))
    root = str(download.parent / "data")
    result = CliRunner().invoke(layers.app, ["land", "--download-dir", str(download), "--data-root", root])
    assert result.exit_code == 0, result.output
    [(repo, kwargs)] = calls
    assert repo == "skaftenicki/rock-paper-scissors"
    assert kwargs["revision"] == "v1"
    assert kwargs["local_dir"] == str(download)
    assert kwargs["allow_patterns"] == ["images/*", "labels/*"]


def test_build_is_deterministic(download: Path, data_root: str) -> None:
    """The same bronze gives byte-identical silver and gold, and a pending batch is skipped with one line."""
    layers.land_batches(str(download), data_root)
    first = CliRunner().invoke(layers.app, ["build", "--data-root", data_root])
    assert first.exit_code == 0, first.output
    assert "batch-001 pending: 5 images, no labels\n" in first.output
    assert "WANDB_MODE is disabled" in first.output
    before = files(data_root)
    # a trailing slash is the same root
    assert CliRunner().invoke(layers.app, ["build", "--data-root", f"{data_root}/"]).exit_code == 0
    assert files(data_root) == before
    assert {p for p in before if not p.startswith("bronze/")} == {
        "silver/images.parquet",
        "gold/train.pt",
        "gold/val.pt",
        "gold/test.pt",
    }

    silver = pd.read_parquet(io.BytesIO(before["silver/images.parquet"]))
    assert list(silver.columns) == layers.SILVER_COLUMNS
    assert len(silver) == 3 * PER_CLASS
    assert (silver["width"].dtype, silver["height"].dtype) == (pd.Int64Dtype(), pd.Int64Dtype())
    assert set(silver["batch"]) == {"batch-000"}
    assert silver["path"].is_monotonic_increasing
    assert silver["path"].str.startswith("bronze/images/").all()
    for split in layers.SPLITS:
        gold = torch.load(io.BytesIO(before[f"gold/{split}.pt"]), weights_only=True)
        rows = silver[silver["split"] == split]
        assert gold["images"].shape == (len(rows), 3, 64, 64)
        assert gold["images"].dtype == torch.uint8
        assert [layers.CLASSES[i] for i in gold["labels"]] == rows["label"].tolist()


def test_labels_make_a_pending_batch_count(download: Path, data_root: str) -> None:
    """With labels a pending batch joins silver, and no other image changes split."""
    layers.land_batches(str(download), data_root)
    before = silver_of(data_root)
    rows = "".join(f"bronze/images/batch-001/img-{i:03d}.png,rock,label-studio:1,x\n" for i in range(5))
    write(data_root, "bronze/labels/batch-001/labels.csv", f"image,label,annotator,labeled_at\n{rows}".encode())
    after = silver_of(data_root)
    assert len(after) == len(before) + 5
    pd.testing.assert_frame_equal(after[after["batch"] == "batch-000"], before)


def test_problems_in_a_batch_stay_visible_in_silver(data_root: str) -> None:
    """A broken image, an image without a label and a label without an image all end up as missing values."""
    folder = "bronze/images/batch-000"
    write(data_root, f"{folder}/a.png", png(1))
    write(data_root, f"{folder}/broken.png", png(2)[:-100])
    write(data_root, f"{folder}/unlabeled.png", png(3))
    labels = f"image,label\n{folder}/a.png,rock\n{folder}/broken.png,rock\n{folder}/ghost.png,paper\n"
    write(data_root, "bronze/labels/batch-000/labels.csv", labels.encode())
    silver = silver_of(data_root).set_index("path")
    assert (silver["batch"] == "batch-000").all()
    assert silver.loc[f"{folder}/a.png"].notna().all()
    assert silver.loc[f"{folder}/broken.png"].isna().to_dict() == {
        "sha256": False,
        "batch": False,
        "label": False,
        "width": True,
        "height": True,
        "split": False,
    }
    assert silver.loc[f"{folder}/unlabeled.png"].isna()["label"]
    assert silver.loc[f"{folder}/ghost.png", ["sha256", "width", "split"]].isna().all()


def test_build_without_labeled_batches_says_what_to_do(data_root: str) -> None:
    """An empty bronze is a clear error, not an empty dataset."""
    write(data_root, "bronze/images/batch-000/a.png", png(1))
    with pytest.raises(ValueError, match="no labeled batches"):
        silver_of(data_root)


@pytest.mark.parametrize(("bucket", "split"), [(0, "train"), (79, "train"), (80, "val"), (89, "val"), (90, "test")])
def test_assign_split_boundaries(bucket: int, split: str) -> None:
    """80/10/10, from the content hash alone."""
    assert layers.assign_split(f"{100 + bucket:064x}") == split


def test_gold_images_match_the_code_structure_module(data_root: str, tmp_path: Path) -> None:
    """Upright, center crop, no squash: the same pixels as load_image in S2's data.py."""
    img = Image.open(io.BytesIO(png(1, size=(120, 60)))).convert("RGB")
    exif = Image.Exif()
    exif[0x0112] = 6  # stored lying down: rotate by 90 degrees to view it
    img.save(tmp_path / "phone.png", exif=exif)
    path = "bronze/images/batch-000/phone.png"
    write(data_root, path, (tmp_path / "phone.png").read_bytes())
    write(data_root, "bronze/labels/batch-000/labels.csv", f"image,label\n{path},scissors\n".encode())
    silver = silver_of(data_root)
    assert (silver["width"][0], silver["height"][0]) == (60, 120)
    gold = layers.build_gold(silver, data_root)[silver["split"][0]]
    assert torch.equal(gold["images"][0], s2_module("data").load_image(tmp_path / "phone.png"))
    assert gold["labels"].tolist() == [2]


def test_bronze_uri(tmp_path: Path) -> None:
    """W&B gets an absolute file address for a folder and the bucket's own address for a bucket."""
    assert layers.bronze_uri(str(tmp_path)) == f"{tmp_path.as_uri()}/bronze"
    assert layers.bronze_uri("memory://bucket/") == "memory://bucket/bronze"


class FakeWandb:
    """Records which run used and logged which artifact."""

    def __init__(self) -> None:
        self.runs: list[SimpleNamespace] = []

    class Artifact:
        """An artifact that remembers its files."""

        version, digest = "v0", "abc123"

        def __init__(self, name: str, type: str, metadata: dict | None = None) -> None:  # noqa: A002
            self.name, self.type, self.metadata, self.files, self.references = name, type, metadata, {}, []

        def add_reference(self, uri: str) -> None:
            """Remember the address."""
            self.references.append(uri)

        def add_file(self, path: str) -> None:
            """Remember a local file."""
            self.files[Path(path).name] = Path(path).read_bytes()

        @contextmanager
        def new_file(self, name: str, mode: str):  # noqa: ANN201
            """Collect what is written."""
            buf = io.BytesIO()
            yield buf
            self.files[name] = buf.getvalue()

    @contextmanager
    def init(self, project: str, job_type: str, config: dict | None = None):  # noqa: ANN201
        """Start a run."""
        run = SimpleNamespace(project=project, job_type=job_type, used=[], logged=[], summary={}, history=[])
        run.use_artifact = lambda artifact: run.used.append(artifact) or getattr(self, "gold", None)
        # as in W&B, the version and digest only exist on what wait() returns
        run.log_artifact = lambda artifact: run.logged.append(artifact) or SimpleNamespace(wait=lambda: artifact)
        run.log = run.history.append
        self.runs.append(run)
        yield run


def test_lineage(
    monkeypatch: pytest.MonkeyPatch, download: Path, data_root: str, capsys: pytest.CaptureFixture
) -> None:
    """Three runs, each using the artifact the previous one logged."""
    fake = FakeWandb()
    monkeypatch.setattr(layers, "wandb", fake)
    monkeypatch.setenv("WANDB_MODE", "online")
    layers.land_batches(str(download), data_root)
    layers.build(data_root)
    log_bronze, build_silver, build_gold = fake.runs
    assert [run.job_type for run in fake.runs] == ["log-bronze", "build-silver", "build-gold"]
    assert log_bronze.logged[0].references == [layers.bronze_uri(data_root)]
    assert build_silver.used == log_bronze.logged
    assert build_gold.used == build_silver.logged
    gold = build_gold.logged[0]
    assert (log_bronze.logged[0].name, build_silver.logged[0].name, gold.name) == (
        "rps-bronze",
        "rps-silver",
        "rps-gold",
    )
    stored = files(data_root)
    assert build_silver.logged[0].files == {"images.parquet": stored["silver/images.parquet"]}
    assert gold.files == {f"{split}.pt": stored[f"gold/{split}.pt"] for split in layers.SPLITS}
    assert sum(gold.metadata["rows"].values()) == 3 * PER_CLASS
    assert gold.metadata["classes"] == layers.CLASSES
    assert build_gold.summary == {"gold_version": "v0", "gold_digest": "abc123"}
    assert "rps-gold:v0 abc123" in capsys.readouterr().out


def test_train_gold(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Training uses the gold artifact as its only dataset and logs a model that S8 can load."""
    model = s2_module("model")
    monkeypatch.setitem(sys.modules, "model", model)
    import train_gold

    rng = np.random.default_rng(0)
    tensors = {
        split: {
            "images": torch.from_numpy(rng.integers(0, 255, size=(n, 3, 64, 64), dtype=np.uint8)),
            "labels": torch.arange(n) % 3,
        }
        for split, n in [("train", 12), ("val", 6), ("test", 6)]
    }
    layers.save_gold(tensors, str(tmp_path))
    fake = FakeWandb()
    fake.gold = SimpleNamespace(version="v0", download=lambda: str(tmp_path / "gold"))
    monkeypatch.setattr(train_gold, "wandb", fake)
    monkeypatch.setattr(train_gold, "DEVICE", torch.device("cpu"))
    monkeypatch.chdir(tmp_path)
    train_gold.train(epochs=1, batch_size=6)
    [run] = fake.runs
    assert (run.job_type, run.used) == ("train", ["rps-gold:latest"])
    [artifact] = run.logged
    assert (artifact.name, artifact.type, list(artifact.files)) == ("rps-classifier", "model", ["model.pth"])
    assert artifact.metadata == {"test_accuracy": run.summary["test_accuracy"]}
    model.MyAwesomeModel().load_state_dict(torch.load(tmp_path / "models/model.pth"))


# --- labeling ------------------------------------------------------------------------------------------------------
BATCH_IMAGES = [f"bronze/images/batch-001/img-{i:03d}.png" for i in range(5)]


def annotation(label: str = "rock", **changes: object) -> dict:
    """An annotation as Label Studio 1.23.2 exports it."""
    result = {"value": {"choices": [label]}, "from_name": "label", "to_name": "image", "type": "choices"}
    exported = {"completed_by": 1, "was_cancelled": False, "updated_at": "2026-12-30T14:37:53.401466Z"}
    return exported | {"result": [result]} | changes


def label_task(path: str, *annotations: dict) -> dict:
    """A task as Label Studio 1.23.2 exports it."""
    return {"id": 1, "data": {"image": f"/data/local-files/?d={path}"}, "annotations": list(annotations)}


@pytest.fixture
def labeled() -> list[dict]:
    """The export of a completely labeled batch, not in the order of the images."""
    return [label_task(path, annotation()) for path in reversed(BATCH_IMAGES)]


def run_snapshot(monkeypatch: pytest.MonkeyPatch, tasks: list[dict], data_root: str) -> object:
    """Run the command as a student does, with ``tasks`` as the export of Label Studio."""
    import snapshot_labels

    monkeypatch.setattr(snapshot_labels, "export_tasks", lambda batch: tasks)
    app = typer.Typer()
    app.command()(snapshot_labels.main)
    return CliRunner().invoke(app, ["--batch", "batch-001", "--data-root", data_root])


def test_snapshot_is_complete_sorted_and_in_utc(
    monkeypatch: pytest.MonkeyPatch, download: Path, data_root: str, labeled: list[dict]
) -> None:
    """The snapshot has the format of batch-000, a skipped annotation does not count, and the batch joins silver."""
    layers.land_batches(str(download), data_root)
    before = files(data_root)
    skipped = annotation(was_cancelled=True, result=[])
    late = annotation("paper", completed_by=7, updated_at="2026-12-31T00:30:00+01:00")
    labeled[-1] = label_task(BATCH_IMAGES[0], skipped, late)
    result = run_snapshot(monkeypatch, labeled, data_root)
    assert result.exit_code == 0, result.output
    after = files(data_root)
    snapshot = after.pop("bronze/labels/batch-001/labels.csv").decode()
    assert after == before
    assert snapshot.splitlines() == [
        before["bronze/labels/batch-000/labels.csv"].decode().splitlines()[0],
        f"{BATCH_IMAGES[0]},paper,label-studio:7,2026-12-30T23:30:00Z",
        *[f"{path},rock,label-studio:1,2026-12-30T14:37:53Z" for path in BATCH_IMAGES[1:]],
    ]
    assert len(silver_of(data_root)) == 3 * PER_CLASS + 5


def test_snapshot_is_written_once(
    monkeypatch: pytest.MonkeyPatch, download: Path, data_root: str, labeled: list[dict]
) -> None:
    """A second run fails and keeps the first snapshot."""
    layers.land_batches(str(download), data_root)
    assert run_snapshot(monkeypatch, labeled, data_root).exit_code == 0
    before = files(data_root)
    changed = [label_task(path, annotation("scissors")) for path in BATCH_IMAGES]
    result = run_snapshot(monkeypatch, changed, data_root)
    assert result.exit_code == 1
    assert "written once and never changed" in result.output
    assert files(data_root) == before


@pytest.mark.parametrize(
    ("broken", "problem"),
    [
        ([], f"{BATCH_IMAGES[0]} has no task"),
        ([label_task(BATCH_IMAGES[0])], "has 0 annotations"),
        ([label_task(BATCH_IMAGES[0], annotation(), annotation())], "has 2 annotations"),
        ([label_task(BATCH_IMAGES[0], annotation(was_cancelled=True))], "has 0 annotations"),
        ([label_task(BATCH_IMAGES[0], annotation("lizard"))], "lizard"),
        ([label_task(BATCH_IMAGES[0], annotation(result=[]))], "has the label []"),
        ([label_task(BATCH_IMAGES[0].replace("batch-001", "batch-000"), annotation())], "not an image of this batch"),
        ([label_task(BATCH_IMAGES[0], annotation())] * 2, f"{BATCH_IMAGES[0]} is in 2 tasks"),
    ],
    ids=["no task", "no annotation", "two", "cancelled", "unknown label", "no choice", "other batch", "two tasks"],
)
def test_incomplete_batch_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, download: Path, data_root: str, labeled: list[dict], broken: list, problem: str
) -> None:
    """Every kind of broken task is named, and bronze does not change."""
    layers.land_batches(str(download), data_root)
    before = files(data_root)
    result = run_snapshot(monkeypatch, labeled[:-1] + broken, data_root)
    assert result.exit_code == 1
    assert problem in result.output
    assert files(data_root) == before


def test_snapshot_needs_a_batch_in_bronze(monkeypatch: pytest.MonkeyPatch, data_root: str) -> None:
    """A misspelled batch does not become an empty snapshot."""
    result = run_snapshot(monkeypatch, [], data_root)
    assert result.exit_code == 1
    assert "no images in bronze/images/batch-001" in result.output
    assert files(data_root) == {}


def test_image_path_from_windows_and_with_escapes() -> None:
    """Label Studio escapes the path, and on Windows it has backslashes."""
    import snapshot_labels

    assert snapshot_labels.image_path(label_task("bronze%5Cimages%5Cbatch-001%5Cimg%20000.png")) == (
        "bronze/images/batch-001/img 000.png"
    )


def test_export_uses_the_project_of_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """The project is found by its name, and a missing or ambiguous one stops the script."""
    import snapshot_labels

    titles = ["batch-000", "batch-001", "batch-002", "batch-002"]
    projects = SimpleNamespace(
        list=lambda: [SimpleNamespace(id=i, title=title) for i, title in enumerate(titles)],
        exports=SimpleNamespace(as_json=lambda project_id: [project_id]),
    )
    monkeypatch.setenv("LABEL_STUDIO_API_KEY", "x")
    monkeypatch.setattr(snapshot_labels, "LabelStudio", lambda **kwargs: SimpleNamespace(projects=projects))
    assert snapshot_labels.export_tasks("batch-001") == [1]
    for batch, found in [("batch-002", 2), ("batch-003", 0)]:
        with pytest.raises(SystemExit, match=f"named {batch}, found {found}"):
            snapshot_labels.export_tasks(batch)


def test_label_config_offers_the_classes_of_the_pipeline() -> None:
    """The choices in Label Studio are spelled as the labels of batch-000."""
    import xml.etree.ElementTree as ET

    config = ET.parse(EXERCISE_FILES / "rps_label_config.xml")  # noqa: S314  (our own file)
    assert [choice.get("value") for choice in config.iter("Choice")] == layers.CLASSES


def test_label_agreement(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The images are matched by path, and kappa corrects for chance."""
    import label_agreement

    def labels_csv(labels: list[str]) -> str:
        rows = [f"img-{i}.png,{label}" for i, label in enumerate(labels)]
        return "\n".join(["image,label", *rows]) + "\n"

    (tmp_path / "bronze/labels/batch-001").mkdir(parents=True)
    (tmp_path / "bronze/labels/batch-001/labels.csv").write_text(labels_csv(["paper", "rock", "scissors", "rock"] * 3))
    (tmp_path / "reference.csv").write_text(labels_csv(["paper", "rock", "scissors", "paper"] * 3))
    monkeypatch.setattr(label_agreement, "hf_hub_download", lambda *args, **kwargs: tmp_path / "reference.csv")
    label_agreement.main(str(tmp_path))
    out = capsys.readouterr().out
    assert [line.split()[0] for line in out.splitlines()[1:4]] == ["img-3.png", "img-7.png", "img-11.png"]
    assert "agreement: 0.750, Cohen's kappa: 0.636" in out


def test_label_quality_finds_a_wrong_label(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The one wrong label among easy images is ranked first."""
    import label_quality

    rows = []
    for i in range(90):
        color = [0, 0, 0]
        color[i % 3] = 200 + i % 50
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), tuple(color)).save(buf, format="PNG")
        path = f"bronze/images/batch-000/img-{i:03d}.png"
        write(str(tmp_path), path, buf.getvalue())
        rows.append({"path": path, "label": layers.CLASSES[(i + (i == 40)) % 3], "split": layers.SPLITS[i % 5 % 3]})
    silver = pd.DataFrame(rows)
    layers.save_silver(silver, str(tmp_path))
    layers.save_gold(layers.build_gold(silver, str(tmp_path)), str(tmp_path))
    label_quality.main(str(tmp_path), top=1)
    assert capsys.readouterr().out.splitlines()[1].split()[:3] == [rows[40]["path"], "scissors", "rock"]


# --- validation ----------------------------------------------------------------------------------------------------
RULES_HEADER = "path,action,label,reason\n"
NEW = "bronze/images/batch-002"
BROKEN_BATCH_RULES = (
    f"{NEW}/img-003.png,drop,,the file is truncated\n"
    f"{NEW}/img-006.png,drop,,a copy of an image in batch-000\n"
    f"{NEW}/img-008.png,relabel,paper,lizard is not a class\n"
    f"{NEW}/img-011.png,relabel,rock,the label was missing\n"
)


def one_image(**changes: object) -> pd.DataFrame:
    """A silver table with one valid row, changed."""
    row = {"path": f"{NEW}/a.png", "sha256": "0" * 64, "batch": "batch-002", "label": "rock"}
    row |= {"width": 300, "height": 300, "split": "train"}
    return pd.DataFrame([row | changes]).astype({"width": "Int64", "height": "Int64"})


def big_bronze(data_root: str, per_class: int = 60) -> None:
    """Bronze with one batch that is large enough to have every class in every split."""
    rows = ["image,label,annotator,labeled_at"]
    for i in range(3 * per_class):
        path = f"bronze/images/batch-000/img-{i:03d}.png"
        write(data_root, path, png(i))
        rows.append(f"{path},{layers.CLASSES[i % 3]},original,2019-02-01T00:00:00Z")
    write(data_root, "bronze/labels/batch-000/labels.csv", ("\n".join(rows) + "\n").encode())


def validated_build(monkeypatch: pytest.MonkeyPatch, data_root: str, rules_csv: Path) -> object:
    """Run the new ``build`` with the rules in ``rules_csv``."""
    import layers_validated
    import rules

    monkeypatch.setattr(layers_validated, "read_rules", lambda: rules.read_rules(rules_csv))
    return CliRunner().invoke(layers_validated.app, ["build", "--data-root", data_root])


def make_broken_batch(source: Path, target: Path, *args: str) -> object:
    """Run the script as a student does."""
    import make_broken_batch

    app = typer.Typer()
    app.command()(make_broken_batch.main)
    return CliRunner().invoke(app, ["--source", str(source), "--target", str(target), *args])


def test_validated_build_saves_the_same_layers(monkeypatch: pytest.MonkeyPatch, data_root: str) -> None:
    """Without rules, valid data gives the same bytes as before: W&B logs no new versions."""
    import rules

    big_bronze(data_root)
    assert CliRunner().invoke(layers.app, ["build", "--data-root", data_root]).exit_code == 0
    before = files(data_root)
    result = validated_build(monkeypatch, data_root, rules.RULES_FILE)
    assert result.exit_code == 0, result.output
    assert files(data_root) == before


def test_shipped_rules_file_is_empty() -> None:
    """Students who skip Validation start with a valid file without rules."""
    import rules

    assert rules.RULES_FILE.read_bytes() == RULES_HEADER.encode()
    assert rules.read_rules().empty


def test_broken_batch_fails_and_rules_fix_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Four problems in six rows, nothing saved, bronze untouched, and four rules that repair the batch."""
    source, target, rules_csv = tmp_path / "data", tmp_path / "scratch", tmp_path / "rules.csv"
    big_bronze(str(source), per_class=300)
    source_files = files(str(source))
    assert make_broken_batch(source, target).exit_code == 0
    assert files(str(source)) == source_files
    bronze = files(str(target))

    rules_csv.write_text(RULES_HEADER)
    result = validated_build(monkeypatch, str(target), rules_csv)
    assert result.exit_code == 1
    lines = result.output.splitlines()
    assert lines[0] == "SilverSchema found 6 problems:"
    rows = [(line.split()[1], line.split()[0].rsplit("/", 1)[-1]) for line in lines[2:-1]]
    assert sorted(rows)[:4] == [
        ("height", "img-003.png"),
        ("label", "img-008.png"),
        ("label", "img-011.png"),
        ("sha256", "img-006.png"),
    ]
    assert files(str(target)) == bronze

    rules_csv.write_text(RULES_HEADER + BROKEN_BATCH_RULES)
    result = validated_build(monkeypatch, str(target), rules_csv)
    assert result.exit_code == 0, result.output
    after = files(str(target))
    assert {path: data for path, data in after.items() if not path.startswith(("silver/", "gold/"))} == bronze
    silver = pd.read_parquet(io.BytesIO(after["silver/images.parquet"])).set_index("path")
    assert (silver["batch"] == "batch-002").sum() == 12
    assert silver.loc[[f"{NEW}/img-008.png", f"{NEW}/img-011.png"], "label"].tolist() == ["paper", "rock"]


def test_broken_batch_never_touches_the_source(tmp_path: Path) -> None:
    """A target that is, contains or lies in the source is refused, and so is a folder the script did not make."""
    source = tmp_path / "project/data"
    big_bronze(str(source), per_class=300)
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/thesis.txt").write_text("x")
    # even a marker does not make a folder with the source in it replaceable
    (tmp_path / "project/made_by_make_broken_batch.txt").write_text("x")
    before = files(str(tmp_path))
    for target in [source, source / "scratch", source.parent, tmp_path / "mine"]:
        assert make_broken_batch(source, target).exit_code == 1
    for batch in ["batch-000", "../x", ""]:
        assert make_broken_batch(source, tmp_path / "scratch", "--batch", batch).exit_code == 1
    assert files(str(tmp_path)) == before


def test_broken_batch_can_be_made_again_under_another_name(tmp_path: Path) -> None:
    """The scratch root is replaced, also when bronze is read-only."""
    source, target = tmp_path / "data", tmp_path / "scratch"
    big_bronze(str(source), per_class=300)
    for path in [*source.rglob("*.png"), source / "bronze/images/batch-000"]:
        path.chmod(0o555)
    try:
        assert make_broken_batch(source, target).exit_code == 0
        result = make_broken_batch(source, target, "--batch", "batch-003")
        assert result.exit_code == 0, result.output
    finally:
        (source / "bronze/images/batch-000").chmod(0o755)
    assert {path.name for path in (target / "bronze/images").iterdir()} == {"batch-000", "batch-003"}


@pytest.mark.parametrize(
    ("changes", "column"),
    [
        ({"path": "data/a.png"}, "path"),
        ({"sha256": "abc"}, "sha256"),
        ({"batch": None}, "batch"),
        ({"label": "Rock"}, "label"),
        ({"label": None}, "label"),
        ({"width": 63}, "width"),
        ({"height": None}, "height"),
        ({"split": "test"}, "split"),
    ],
)
def test_schema_reports_each_problem_once(changes: dict, column: str) -> None:
    """Every kind of bad value is one line in the report, with the column and the path."""
    import schemas

    schemas.validate_silver(one_image())
    with pytest.raises(schemas.SchemaErrors) as caught:
        schemas.validate_silver(one_image(**changes))
    reported = [line.split() for line in schemas.report(caught.value).splitlines()[2:]]
    path = changes.get("path", f"{NEW}/a.png")
    assert (column, path) in {(line[1], line[0]) for line in reported}
    assert {line[1] for line in reported} == {column}


def test_schema_reports_columns_and_shortens_long_reports() -> None:
    """A problem with a column has no path, and thousands of problems do not fill the screen."""
    import schemas

    with pytest.raises(schemas.SchemaErrors) as caught:
        schemas.validate_silver(one_image().drop(columns="path").assign(extra=1))
    text = schemas.report(caught.value)
    assert "column_in_schema" in text
    assert "column_in_dataframe" in text

    silver = pd.concat([one_image(path=f"{NEW}/{i}.png", sha256=f"{i:064x}", label="lizard") for i in range(30)])
    with pytest.raises(schemas.SchemaErrors) as caught:
        schemas.validate_silver(silver.reset_index(drop=True))
    assert schemas.report(caught.value).endswith("... and 10 more")


def test_schema_and_pipeline_agree_on_the_split() -> None:
    """The schema has its own copy of the split and the classes, and they are the same."""
    import schemas

    hashes = [f"{i:064x}" for i in range(100)]
    assert [schemas.expected_split(h) for h in hashes] == [layers.assign_split(h) for h in hashes]
    assert (schemas.CLASSES, schemas.SPLITS) == (layers.CLASSES, layers.SPLITS)


def test_gold_check() -> None:
    """Gold must have the right types and shapes, as many images as silver, and every class."""
    import schemas

    silver = pd.DataFrame({"split": [split for split in layers.SPLITS for _ in range(6)]})

    def gold(images: object = None, labels: object = None) -> dict:
        good = {"images": torch.zeros((6, 3, 64, 64), dtype=torch.uint8), "labels": torch.arange(6) % 3}
        bad = {"images": good["images"] if images is None else images, "labels": good["labels"]}
        return {"train": good, "val": bad if labels is None else bad | {"labels": labels}, "test": good}

    schemas.validate_gold(gold(), silver)
    with pytest.raises(ValueError, match="val: images"):
        schemas.validate_gold(gold(images=torch.zeros((6, 3, 64, 64))), silver)
    with pytest.raises(ValueError, match="val: images"):
        schemas.validate_gold(gold(images=torch.zeros((5, 3, 64, 64), dtype=torch.uint8)), silver)
    with pytest.raises(ValueError, match="val: labels"):
        schemas.validate_gold(gold(labels=torch.arange(6, dtype=torch.int32) % 3), silver)
    with pytest.raises(ValueError, match="val: labels"):
        schemas.validate_gold(gold(labels=torch.arange(6) % 2), silver)


def test_unquoted_comma_in_a_later_rule(tmp_path: Path) -> None:
    """Pandas itself refuses a row with more fields than the rows above it."""
    import rules

    row = f"{NEW}/a.png,drop,,x\n{NEW}/b.png,drop,,a comma, without quotes\n"
    (tmp_path / "rules.csv").write_text(RULES_HEADER + row)
    with pytest.raises(pd.errors.ParserError):
        rules.read_rules(tmp_path / "rules.csv")


@pytest.mark.parametrize("other_batch", ["batch-000", "batch-009"])
def test_relabel_replaces_a_label_from_another_batch(other_batch: str) -> None:
    """The labels.csv of another batch names the image too: the row with the image stays, wherever it is sorted."""
    import rules

    stray = one_image(batch=other_batch, label="paper", sha256=None, width=None, height=None, split=None)
    silver = pd.concat([one_image(), stray]).sort_values("batch", ignore_index=True)
    table = pd.DataFrame([{"path": f"{NEW}/a.png", "action": "relabel", "label": "scissors", "reason": "x"}])
    pd.testing.assert_frame_equal(rules.apply_rules(silver, table), one_image(label="scissors"))


def test_a_reason_may_start_with_a_space(tmp_path: Path) -> None:
    """People write a space after a comma."""
    import rules

    (tmp_path / "rules.csv").write_text(f"{RULES_HEADER}{NEW}/a.png,drop,, the file is truncated\n")
    assert len(rules.read_rules(tmp_path / "rules.csv")) == 1


def test_rules_semantics() -> None:
    """The semantics of S8's stand-in: one row per relabeled image, and unknown paths do nothing."""
    import rules

    silver = pd.concat(
        [
            one_image(path="bronze/images/b/keep.png"),
            one_image(path="bronze/images/b/twice.png", label="rock"),
            one_image(path="bronze/images/b/twice.png", label="paper"),
            one_image(path="bronze/images/b/drop.png"),
            one_image(path="bronze/images/b/only-a-label.png", sha256=None, width=None, height=None, split=None),
        ],
        ignore_index=True,
    )
    table = pd.DataFrame(
        [
            ("bronze/images/b/twice.png", "relabel", "scissors", "x"),
            ("bronze/images/b/drop.png", "drop", "", "x"),
            ("bronze/images/b/only-a-label.png", "relabel", "paper", "x"),
            ("bronze/images/other/none.png", "relabel", "paper", "x"),
            ("bronze/images/other/none2.png", "drop", "", "x"),
        ],
        columns=["path", "action", "label", "reason"],
    )
    result = rules.apply_rules(silver, rules.RuleSchema.validate(table))
    assert list(zip(result["path"].str.split("/").str[-1], result["label"], strict=True)) == [
        ("keep.png", "rock"),
        ("twice.png", "scissors"),
        ("only-a-label.png", "rock"),
    ]
    assert list(result.index) == [0, 1, 2]
    pd.testing.assert_frame_equal(rules.apply_rules(silver, table.iloc[:0]), silver)


@pytest.mark.parametrize(
    "row",
    [
        f"{NEW}/a.png,delete,,x",
        f"{NEW}/a.png,relabel,lizard,x",
        f"{NEW}/a.png,relabel,,x",
        f"{NEW}/a.png,drop,, ",
        "img-000.png,drop,,x",
        f"{NEW}/a.png,drop,,x\n{NEW}/a.png,relabel,rock,x",
        f"{NEW}/a.png,drop,,a comma, without quotes",
    ],
)
def test_invalid_rules_stop_the_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, row: str) -> None:
    """A rules file with a mistake in it is never applied in part."""
    (tmp_path / "rules.csv").write_text(f"{RULES_HEADER}{row}\n")
    result = validated_build(monkeypatch, str(tmp_path / "data"), tmp_path / "rules.csv")
    assert result.exit_code == 1
    assert "RuleSchema found" in result.output


# --- pipelines -----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def prefect_server() -> None:
    """A temporary Prefect server with its own database, for all flow runs in this file."""
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness(server_startup_timeout=120):
        yield


def pipeline_build(monkeypatch: pytest.MonkeyPatch, data_root: str, rules_csv: Path | None = None) -> object:
    """Run the ``build`` command of pipeline.py, which must not touch the Hub."""
    import pipeline
    import rules

    monkeypatch.setattr(layers, "snapshot_download", lambda *_, **__: pytest.fail("build contacted the Hub"))
    monkeypatch.setattr(pipeline, "read_rules", lambda: rules.read_rules(rules_csv or rules.RULES_FILE))
    return CliRunner().invoke(pipeline.app, ["build", "--data-root", data_root])


def test_pipeline_builds_the_same_layers(monkeypatch: pytest.MonkeyPatch, prefect_server: None, data_root: str) -> None:
    """The flow writes the same bytes as the build command of Validation, on a folder and on a bucket."""
    import rules

    big_bronze(data_root)
    assert validated_build(monkeypatch, data_root, rules.RULES_FILE).exit_code == 0
    before = files(data_root)
    result = pipeline_build(monkeypatch, data_root)
    assert result.exit_code == 0, result.output
    assert files(data_root) == before
    assert len(before) == 3 * 60 + 1 + 4


def test_pipeline_fails_on_a_broken_batch(
    monkeypatch: pytest.MonkeyPatch, prefect_server: None, tmp_path: Path
) -> None:
    """The error names the images, nothing is saved, and the exit code is 1."""
    source, target = tmp_path / "data", tmp_path / "scratch"
    big_bronze(str(source), per_class=300)
    assert make_broken_batch(source, target, "--batch", "batch-003").exit_code == 0
    bronze = files(str(target))
    result = pipeline_build(monkeypatch, str(target))
    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert "SilverSchema found 6 problems" in str(result.exception)
    assert "bronze/images/batch-003/img-008.png" in str(result.exception)
    assert files(str(target)) == bronze


def test_pipeline_fails_on_invalid_rules(monkeypatch: pytest.MonkeyPatch, prefect_server: None, tmp_path: Path) -> None:
    """A mistake in the rules file is reported like a mistake in the data."""
    big_bronze(str(tmp_path / "data"))
    (tmp_path / "rules.csv").write_text(f"{RULES_HEADER}{NEW}/a.png,delete,,x\n")
    result = pipeline_build(monkeypatch, str(tmp_path / "data"), tmp_path / "rules.csv")
    assert result.exit_code == 1
    assert "RuleSchema found 1 problems" in str(result.exception)


def test_only_the_download_has_retries() -> None:
    """Waiting helps against a flaky network, and not against wrong data."""
    import pipeline
    from prefect import Task

    retries = {name: value.retries for name, value in vars(pipeline).items() if isinstance(value, Task)}
    assert retries.pop("download_batches") == 3
    assert set(retries) >= {"load_batch", "check_silver", "check_gold", "log_artifacts"}
    assert set(retries.values()) == {0}


@pytest.mark.parametrize(("fails", "attempts", "lands"), [(0, 1, True), (2, 3, True), (4, 4, False)])
def test_flaky_download(
    monkeypatch: pytest.MonkeyPatch, prefect_server: None, download: Path, fails: int, attempts: int, lands: bool
) -> None:
    """Two failed downloads are retried and the flow lands the data. Four are more than the retries allow."""
    import flaky
    import pipeline

    calls = []
    monkeypatch.setattr(pipeline.download_batches, "retry_delay_seconds", 0)
    monkeypatch.setattr(layers, "snapshot_download", lambda *_, **__: calls.append("real"))
    data_root = download.parent / "data"
    if lands:
        flaky.main(fails, str(download), str(data_root))
        assert calls == ["real"]
        assert len(files(str(data_root))) == 3 * PER_CLASS + 5 + 1
    else:
        with pytest.raises(ConnectionError, match="simulated"):
            flaky.main(fails, str(download), str(data_root))
        assert calls == []
        assert not data_root.exists()


def test_compare_gold(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The same digest is the same gold. Otherwise the script names the split with other tensors."""
    import compare_gold

    tensors = {split: {"images": torch.zeros(3, 3, 64, 64), "labels": torch.arange(3)} for split in layers.SPLITS}
    layers.save_gold(tensors, str(tmp_path / "v1"))
    layers.save_gold(tensors | {"val": tensors["val"] | {"labels": torch.zeros(3)}}, str(tmp_path / "v0"))

    def build(*versions: str) -> SimpleNamespace:
        artifacts = [
            SimpleNamespace(name=f"rps-gold:{v}", digest=v, download=lambda v=v: str(tmp_path / v / "gold"))
            for v in versions
        ]
        return SimpleNamespace(logged_artifacts=lambda: artifacts, metadata=None, commit=None, created_at="now")

    def compare(*runs: SimpleNamespace) -> None:
        monkeypatch.setattr(compare_gold.wandb, "Api", lambda: SimpleNamespace(runs=lambda *_, **__: iter(runs)))
        compare_gold.main()

    compare(build("v1"), build(), build("v1"), build("v0"))  # the second one crashed before it logged gold
    assert capsys.readouterr().out.endswith("the same gold\n")
    with pytest.raises(SystemExit, match="not the same gold"):
        compare(build("v1"), build("v0"))
    assert "train: same tensors" in (out := capsys.readouterr().out)
    assert "val: other tensors" in out
    with pytest.raises(SystemExit, match="1 builds"):
        compare(build("v1"), build())


# --- the pipeline stand-in of S8 -----------------------------------------------------------------------------------
S8_FILES = REPO_ROOT / "s8_monitoring/exercise_files/monitoring_stack"


@pytest.fixture
def s8(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """S8's pipeline, trainer and reference script. Some of their names are also names of modules in S4 and S2."""
    before = set(sys.modules)
    for name in ["pipeline", "model", "train"]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(S8_FILES))
    names = ["pipeline", "train_loop", "reference", "drift_solution"]
    modules = SimpleNamespace(**{name: importlib.import_module(name) for name in names})
    assert Path(modules.pipeline.__file__).parent == S8_FILES
    yield modules
    for name in set(sys.modules) - before | {"pipeline", "model", "train"}:
        if str(S8_FILES) in str(getattr(sys.modules.get(name), "__file__", "")):
            del sys.modules[name]


def test_the_stand_in_of_s8_builds_the_same_layers(
    monkeypatch: pytest.MonkeyPatch, prefect_server: None, tmp_path: Path, s8: SimpleNamespace
) -> None:
    """Both pipelines agree on a phone photo, a pending batch and rules, and S8's trainer can read what we log."""
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    big_bronze(str(ours))
    photo = Image.open(io.BytesIO(png(5000, (160, 120)))).convert("RGB")
    exif = Image.Exif()
    exif[0x0112] = 6  # the camera was turned by 90 degrees
    photo.save(buf := io.BytesIO(), format="JPEG", exif=exif)
    write(str(ours), f"{NEW}/photo.jpg", buf.getvalue())
    for name, data in {"wrong": png(6000), "twice": png(6001), "broken": b"not an image"}.items():
        write(str(ours), f"{NEW}/{name}.png", data)
    names = [("photo.jpg", "rock"), ("wrong.png", "rock"), ("twice.png", "rock"), ("twice.png", "paper")]
    rows = "".join(f"{NEW}/{name},{label},label-studio:1,2026-12-30T12:00:00Z\n" for name, label in names)
    write(str(ours), "bronze/labels/batch-002/labels.csv", f"image,label,annotator,labeled_at\n{rows}".encode())
    write(str(ours), "bronze/images/batch-009/pending.png", png(7000))
    shutil.copytree(ours, theirs)
    rules_csv = tmp_path / "rules.csv"
    relabel = "".join(f"{NEW}/{name}.png,relabel,scissors,checked\n" for name in ["wrong", "twice"])
    rules_csv.write_text(f"{RULES_HEADER}{relabel}{NEW}/broken.png,drop,,not an image\n")

    fake = FakeWandb()
    monkeypatch.setattr(layers, "wandb", fake)
    monkeypatch.setenv("WANDB_MODE", "online")
    # S8's modules are in sys.modules now, and pipeline_build needs ours
    with monkeypatch.context() as patch:
        patch.syspath_prepend(str(EXERCISE_FILES))
        patch.delitem(sys.modules, "pipeline")
        result = pipeline_build(patch, str(ours), rules_csv)
    assert result.exit_code == 0, result.output
    monkeypatch.setenv("WANDB_MODE", "disabled")
    s8.pipeline.build(str(theirs), rules_csv)

    silver = pd.read_parquet(ours / "silver/images.parquet")
    pd.testing.assert_frame_equal(silver, pd.read_parquet(theirs / "silver/images.parquet"))
    new = silver[silver["batch"] == "batch-002"].set_index("path")
    assert new["label"].to_dict() == {
        f"{NEW}/photo.jpg": "rock",
        f"{NEW}/twice.png": "scissors",
        f"{NEW}/wrong.png": "scissors",
    }
    assert new.loc[f"{NEW}/photo.jpg", ["width", "height"]].tolist() == [120, 160]
    for split in layers.SPLITS:
        a, b = (torch.load(root / f"gold/{split}.pt", weights_only=True) for root in [ours, theirs])
        assert a.keys() == b.keys() == {"images", "labels"}
        assert all(torch.equal(a[key], b[key]) for key in a)

    # train_loop.py finds silver through the run that logged gold, and matches its rows with gold's
    build_gold = fake.runs[-1]
    [silver_artifact], [gold_artifact] = build_gold.used, build_gold.logged
    assert (silver_artifact.name, gold_artifact.name, gold_artifact.type) == ("rps-silver", "rps-gold", "dataset")
    logged_silver = pd.read_parquet(io.BytesIO(silver_artifact.files["images.parquet"]))
    train = torch.load(io.BytesIO(gold_artifact.files[s8.reference.TRAINING_SPLIT]), weights_only=True)
    batches = s8.train_loop.train_batches(logged_silver, train["labels"])
    assert batches == silver.loc[silver["split"] == "train", "batch"].tolist()
    # drift.py, which reference.py imports, has a gap that students fill
    monkeypatch.setattr(s8.reference, "image_features", s8.drift_solution.image_features)
    reference = s8.reference.compute_reference(s8.reference.MyAwesomeModel().eval(), train["images"])
    assert len(reference.predicted) == len(train["labels"])
