"""Tests for the production window and the drift job: fast, offline, with a small untrained model and synthetic images.

    uv run pytest s8_monitoring/exercise_files/monitoring_stack/test_drift.py

No data download, network, Docker, bucket, W&B or Pushgateway are needed: the window goes to a temporary folder.
"""

import io
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from dataset import CLASSES, preprocess
from drift_solution import (
    FEATURES,
    PSI_WATCH,
    DriftResult,
    compute_drift,
    image_features,
    ks_test,
    psi,
    push,
)
from fastapi.testclient import TestClient
from model import MyAwesomeModel, save_checkpoint
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families
from window import RECORD_FIELDS, Reference, Window, read_reference, read_window, write_reference

N_REFERENCE, N_CONTROL, N_SHIFTED = 2000, 400, 300
BRIGHTNESS = FEATURES[:3]


def photo(rng: np.random.Generator, brighten: float = 0.0) -> Image.Image:
    """A synthetic photo: a random colour with random noise on it, so brightness and contrast vary between photos.

    ``brighten`` adds a constant to every pixel: what a brighter camera or a sunnier room does to the input.
    """
    colour = rng.uniform(0.15, 0.6, size=3)
    noise = rng.normal(0, rng.uniform(0.03, 0.12), size=(64, 64, 3))
    pixels = np.clip(colour + noise + brighten, 0, 1)
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


def encode(img: Image.Image, fmt: str = "PNG", **kwargs: object) -> bytes:
    """An image as the bytes of a file."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def metric_value(client: TestClient, sample_name: str, **labels: str) -> float:
    """The current value of one sample on /metrics (0 if it does not exist yet)."""
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == sample_name and all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return 0.0


@pytest.fixture(scope="module")
def model() -> MyAwesomeModel:
    """An untrained copy of the S2 model, the same every time.

    Its random weights are made three times larger than usual: with the default size, an untrained model answers the
    same class for every image, and the PSI of the predicted classes could never move.
    """
    torch.manual_seed(0)
    model = MyAwesomeModel().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(3)
    return model


@pytest.fixture(scope="module")
def storage(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder that stands in for the bucket."""
    return tmp_path_factory.mktemp("storage")


@pytest.fixture(scope="module")
def client(model: MyAwesomeModel, storage: Path, tmp_path_factory: pytest.TempPathFactory):
    """The solution API, serving the untrained model, with the production window in ``storage``."""
    checkpoint = tmp_path_factory.mktemp("model") / "model.pth"
    save_checkpoint(model, checkpoint)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_CHECKPOINT", str(checkpoint))
        mp.setenv("STORAGE_URI", str(storage))
        from api_solution import app

        with TestClient(app) as test_client:
            yield test_client


@pytest.fixture(scope="module")
def reference(model: MyAwesomeModel) -> Reference:
    """Reference data from the same distribution as the control traffic, as reference.py computes it."""
    rng = np.random.default_rng(1)
    x = torch.stack([preprocess(photo(rng)) for _ in range(N_REFERENCE)])
    with torch.no_grad():
        confidence, predicted = model(x).softmax(1).max(1)
    return Reference(image_features(x.numpy()), predicted.numpy(), confidence.numpy())


@pytest.fixture(scope="module")
def traffic(client: TestClient) -> dict:
    """Control traffic, one malformed request, then shifted traffic. Returns the answers and when each part started."""
    rng = np.random.default_rng(2)
    errors_before = metric_value(client, "predict_errors_total", reason="not_an_image")
    times, answers = [datetime.now(UTC)], []
    for _ in range(N_CONTROL):
        answers.append(client.post("/predict", files={"file": ("image.png", encode(photo(rng)))}))
    malformed = client.post("/predict", files={"file": ("image.jpg", encode(photo(rng), "JPEG")[:300])})
    times.append(datetime.now(UTC))
    for _ in range(N_SHIFTED):
        answers.append(client.post("/predict", files={"file": ("image.png", encode(photo(rng, brighten=0.15)))}))
    times.append(datetime.now(UTC) + timedelta(seconds=1))
    errors = metric_value(client, "predict_errors_total", reason="not_an_image") - errors_before
    return {"answers": answers, "malformed": malformed, "errors": errors, "times": times}


def test_predict_answers_and_counts_the_malformed_request(client: TestClient, traffic: dict) -> None:
    """Every image is answered with class, confidence and model version; the malformed request is a counted error."""
    assert all(r.status_code == 200 for r in traffic["answers"])
    assert {tuple(r.json()) for r in traffic["answers"]} == {("class", "confidence", "model_version")}
    assert traffic["malformed"].status_code == 400
    assert traffic["errors"] == 1
    families = {f.name for f in text_string_to_metric_families(client.get("/metrics").text)}
    assert {"predict_requests", "predict_latency_seconds", "predict_errors"} <= families


def test_window_holds_one_image_and_one_record_per_answered_request(storage: Path, traffic: dict) -> None:
    """The window has exactly one image and one record per answered request, with the five fields of the contract."""
    records = [json.loads(p.read_text()) for p in sorted(storage.glob("production/*/*.json"))]
    images = sorted(storage.glob("production/*/*.png"))

    assert len(records) == len(images) == len(traffic["answers"])
    assert all(tuple(r) == RECORD_FIELDS for r in records)
    assert {p.stem for p in images} == {r["id"] for r in records}
    stored = sorted((r["predicted"], r["confidence"], r["model_version"]) for r in records)
    answered = sorted((a["class"], a["confidence"], a["model_version"]) for a in (r.json() for r in traffic["answers"]))
    assert stored == answered


def test_drift_job_keeps_control_traffic_under_the_thresholds(storage: Path, traffic: dict, reference: Reference):
    """Traffic like the reference data: no feature drifts and the PSI stays stable."""
    since, until = traffic["times"][0], traffic["times"][1]
    records, images = read_window(str(storage), since, until)
    assert len(records) == len(images) == N_CONTROL

    result = compute_drift(images, records, reference)

    assert result.window_size == N_CONTROL
    assert result.drifted_features() == []
    assert result.psi < PSI_WATCH


def test_drift_job_flags_brightened_traffic(storage: Path, traffic: dict, reference: Reference) -> None:
    """Brightened traffic crosses the KS threshold on the brightness features and moves the PSI."""
    control_records, control_images = read_window(str(storage), *traffic["times"][0:2])
    control = compute_drift(control_images, control_records, reference)
    records, images = read_window(str(storage), *traffic["times"][1:3])
    assert len(records) == N_SHIFTED

    result = compute_drift(images, records, reference)

    assert set(BRIGHTNESS) <= set(result.drifted_features())
    assert all(result.ks[name][1] < 1e-6 for name in BRIGHTNESS)
    assert result.psi > control.psi


def test_ks_test_matches_scipy() -> None:
    """The hand-rolled KS test gives the same statistic as scipy, and nearly the same p-value."""
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    for shift in (0.0, 0.1, 0.3):
        a, b = rng.normal(0, 1, 2000), rng.normal(shift, 1, 500)
        statistic, p = ks_test(a, b)
        expected = stats.ks_2samp(a, b)
        assert statistic == pytest.approx(expected.statistic, abs=1e-12)
        assert p == pytest.approx(expected.pvalue, abs=0.01)
    assert ks_test(a, a) == (0.0, 1.0)


def test_a_feature_drifts_only_when_the_change_is_large_and_unlikely_to_be_chance() -> None:
    """A large statistic in a tiny window can be chance; a tiny change in a huge window is too small to matter."""
    ks = {"brightness_r": (0.30, 0.02), "brightness_g": (0.05, 1e-20), "brightness_b": (0.30, 1e-9)}
    result = DriftResult(1000, {**dict.fromkeys(FEATURES, (0.01, 0.9)), **ks}, 0.0, 0.8, 0.8)
    assert result.drifted_features() == ["brightness_b"]


def test_psi_is_zero_for_the_same_shares_and_grows_as_they_move_apart() -> None:
    """PSI compares class shares: the same shares give 0, a larger change gives a larger PSI."""
    reference = np.repeat([0, 1, 2], [100, 100, 100])
    assert psi(reference, np.repeat([0, 1, 2], [10, 10, 10])) == pytest.approx(0.0)
    small, large = np.repeat([0, 1, 2], [12, 10, 8]), np.repeat([0, 1, 2], [25, 4, 1])
    assert 0 < psi(reference, small) < PSI_WATCH < psi(reference, large)
    assert np.isfinite(psi(reference, np.zeros(30, dtype=int)))  # classes that never occur


def test_push_sends_the_result_and_replaces_stale_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the push talks to Prometheus. Without a result, no drift numbers are sent, so old ones do not linger."""
    pushed = []
    drift_module = sys.modules[push.__module__]
    monkeypatch.setattr(drift_module, "push_to_gateway", lambda _, job, registry: pushed.append((job, registry)))
    result = DriftResult(400, dict.fromkeys(FEATURES, (0.05, 0.3)), 0.02, 0.8, 0.82)

    push(result, 400, "localhost:9091")
    push(None, 12, "localhost:9091")

    names = [{m.name for m in registry.collect()} for _, registry in pushed]
    assert [job for job, _ in pushed] == ["drift", "drift"]
    assert {"drift_ks_statistic", "drift_psi", "drift_mean_confidence", "drift_window_size"} <= names[0]
    assert names[1] == {"drift_window_size", "drift_last_success_timestamp_seconds"}


def test_window_stores_the_decoded_image_without_metadata(client: TestClient, storage: Path) -> None:
    """A large phone photo with a GPS position is stored upright, shrunk and without its metadata."""
    exif = Image.Exif()
    exif[274] = 6  # Orientation: rotate by 90 degrees to show upright
    exif[0x8825] = {1: "N", 2: (55.0, 47.0, 0.0)}  # GPSInfo
    data = encode(Image.new("RGB", (3000, 2000), (90, 120, 150)), "JPEG", exif=exif)
    before = set(storage.glob("production/*/*.png"))

    assert client.post("/predict", files={"file": ("../../etc/passwd", data)}).status_code == 200

    (stored,) = set(storage.glob("production/*/*.png")) - before
    with Image.open(stored) as img:
        assert img.format == "PNG"
        assert img.size == (341, 512)  # upright (portrait), at most 512 pixels per side
        assert not img.getexif()
    assert stored.parent.parent == storage / "production"  # the client's file name is never used


def test_failed_window_write_is_counted_and_does_not_fail_the_request(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the window can't be written, the request is still answered, and the failure is counted."""
    from api_solution import state

    def broken_save(img: Image.Image, record: dict) -> None:
        msg = "bucket not found"
        raise OSError(msg)

    monkeypatch.setattr(state["window"], "save", broken_save)
    before = metric_value(client, "window_write_errors_total")

    response = client.post("/predict", files={"file": ("image.png", encode(photo(np.random.default_rng(4))))})

    assert response.status_code == 200
    assert metric_value(client, "window_write_errors_total") == before + 1


@pytest.mark.parametrize("record_id", ["../../outside", "a/b", ""])
def test_window_refuses_ids_that_are_not_made_by_the_api(tmp_path: Path, record_id: str) -> None:
    """An id becomes a file name, so anything but letters and digits is refused."""
    record = {"time": "2026-12-21T09:00:00.000+00:00", "id": record_id, "model_version": "v", "predicted": "rock"}
    with pytest.raises(ValueError, match="id made by the API"):
        Window(str(tmp_path)).save(Image.new("RGB", (8, 8)), {**record, "confidence": 0.5})


def test_read_window_returns_only_the_requests_in_the_time_span(tmp_path: Path) -> None:
    """The window is read across midnight, and only the requests inside the span come back, oldest first."""
    window = Window(str(tmp_path))
    times = ["2026-12-20T23:58:00.000+00:00", "2026-12-21T00:01:00.000+00:00", "2026-12-21T00:20:00.000+00:00"]
    for i, time in enumerate(times):
        record = {"time": time, "id": f"r{i}", "model_version": "v", "predicted": CLASSES[i], "confidence": 0.5}
        window.save(Image.new("RGB", (8, 8)), record)

    since, until = datetime(2026, 12, 20, 23, 50, tzinfo=UTC), datetime.fromisoformat(times[2])
    records, images = read_window(str(tmp_path), since, until)

    assert [r["id"] for r in records] == ["r0", "r1"]
    assert images.shape == (2, 3, 64, 64)


def test_reference_is_stored_and_read_back(tmp_path: Path, reference: Reference) -> None:
    """What reference.py writes is what the drift job reads, per model version."""
    write_reference(str(tmp_path), "sha-1a2b3c4d", reference)
    back = read_reference(str(tmp_path), "sha-1a2b3c4d")
    assert all(np.array_equal(a, b) for a, b in zip(reference, back))
    with pytest.raises(ValueError, match="not a model version"):
        read_reference(str(tmp_path), "../sha-1a2b3c4d")


def test_mmd_test_tells_a_shift_in_the_embeddings_from_chance() -> None:
    """Embeddings from the same distribution are not flagged; shifted ones are."""
    from embedding_drift import mmd_test

    rng = np.random.default_rng(5)
    reference, same, shifted = rng.normal(0, 1, (200, 16)), rng.normal(0, 1, (150, 16)), rng.normal(0.4, 1, (150, 16))
    assert mmd_test(reference, same)[1] > 0.05
    assert mmd_test(reference, shifted)[1] < 0.01
