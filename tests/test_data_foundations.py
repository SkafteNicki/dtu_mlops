"""Tests for the exercise files of S4 Data foundations.

Fast and offline: small synthetic images, no Hub and no W&B server. The pipeline runs on a local folder and on an
in-memory file system, because S6 and S8 point the same code at a bucket: nothing may assume local paths.

    uv run --group exercises pytest tests/test_data_foundations.py
"""

from __future__ import annotations

import importlib.util
import io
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
