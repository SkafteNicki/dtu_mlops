"""Tests for the Deployment testing solutions: fast, offline, with an untrained model and synthetic images.

    uv run pytest s8_monitoring/exercise_files/monitoring_stack/test_deployment_testing.py

No data download, network, Docker, Prometheus or credentials are needed.
"""

# ruff: noqa: S101
import io

import httpx
import numpy as np
import pytest
from ab_analysis import required_sample_size, sample_ratio_mismatch, two_proportion_ztest
from canary_rollout import check_guardrails, missing_data, quantile_from_buckets, step_metrics
from fastapi.testclient import TestClient
from model import MyAwesomeModel, save_checkpoint
from PIL import Image
from prometheus_client.parser import text_string_to_metric_families
from router import assign_variant

USERS = [f"user-{i:04d}" for i in range(10000)]


def synthetic_image(seed: int) -> bytes:
    """A random RGB image, encoded as a PNG file."""
    pixels = np.random.default_rng(seed).integers(0, 256, (90, 120, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()


# --- sticky assignment ---------------------------------------------------------------------------------------------
def test_assignment_is_deterministic() -> None:
    """The same user always gets the same variant."""
    first = [assign_variant(u, "exp", {"a": 50, "b": 50}) for u in USERS[:200]]
    second = [assign_variant(u, "exp", {"a": 50, "b": 50}) for u in USERS[:200]]
    assert first == second


def test_split_matches_weights() -> None:
    """About 80% of 10000 users end up in variant a."""
    share_a = sum(assign_variant(u, "exp", {"a": 80, "b": 20}) == "a" for u in USERS) / len(USERS)
    assert abs(share_a - 0.8) < 0.02


def test_experiments_are_independent() -> None:
    """Being in B in one experiment says nothing about being in B in another one."""
    w = {"a": 50, "b": 50}
    in_b_1 = [assign_variant(u, "exp1", w) == "b" for u in USERS]
    in_b_2 = [assign_variant(u, "exp2", w) == "b" for u in USERS]
    both = sum(x and y for x, y in zip(in_b_1, in_b_2)) / len(USERS)
    assert abs(both - 0.25) < 0.02  # independent: 0.5 * 0.5


def test_full_weight_goes_to_one_variant() -> None:
    """With weights 100/0 everybody is in a."""
    assert all(assign_variant(u, "exp", {"a": 100, "b": 0}) == "a" for u in USERS[:1000])


# --- A/B statistics ------------------------------------------------------------------------------------------------
def test_ztest_textbook_example() -> None:
    """92% vs 94% with 10000 samples each is clearly significant and the CI excludes zero."""
    z, p, (low, high) = two_proportion_ztest(9200, 10000, 9400, 10000)
    assert z > 0
    assert p < 0.001
    assert 0 < low < 0.02 < high


def test_required_sample_size() -> None:
    """Detecting +1pp at 92% accuracy needs roughly 10-11 thousand samples per group."""
    assert 10000 < required_sample_size(0.92, 0.01) < 12000


def test_sample_ratio_mismatch() -> None:
    """An even split is fine, a 5000/5300 split is suspicious."""
    assert sample_ratio_mismatch(5000, 5000) > 0.99
    assert sample_ratio_mismatch(5000, 5300) < 0.01


# --- canary guardrails ---------------------------------------------------------------------------------------------
def test_quantile_from_buckets_interpolates_inside_the_bucket() -> None:
    """100 observations, 50 below 10 ms and all below 20 ms: the p95 lies 90% into the 10-20 ms bucket."""
    buckets = {0.01: 50, 0.02: 100, float("inf"): 100}
    assert quantile_from_buckets(0.95, buckets) == pytest.approx(0.019)
    assert quantile_from_buckets(0.95, {}) == 0.0


def test_step_metrics_are_differences_between_snapshots() -> None:
    """Only what happened between the two snapshots counts."""
    empty = {"answered": 0, "errors": 0, "buckets": {}}
    before = {"stable": empty, "canary": {"answered": 10, "errors": 0, "buckets": {0.01: 10, float("inf"): 10}}}
    after = {
        "stable": {"answered": 95, "errors": 5, "buckets": {0.01: 95, float("inf"): 95}},
        "canary": {"answered": 20, "errors": 10, "buckets": {0.01: 20, float("inf"): 20}},
    }
    m = step_metrics(before, after)
    assert m["stable"]["requests"] == 100
    assert m["stable"]["error_rate"] == pytest.approx(0.05)
    assert m["canary"]["requests"] == 20
    assert m["canary"]["error_rate"] == pytest.approx(0.5)


def test_guardrails() -> None:
    """A canary with more errors or a much slower p95 than the stable version is stopped."""
    stable = {"error_rate": 0.0, "p95_latency_ms": 20.0}
    assert check_guardrails({"error_rate": 0.005, "p95_latency_ms": 25.0}, stable, 0.01, 1.5, 50) is None
    assert "error rate" in check_guardrails({"error_rate": 0.05, "p95_latency_ms": 20.0}, stable, 0.01, 1.5, 50)
    assert "p95" in check_guardrails({"error_rate": 0.0, "p95_latency_ms": 400.0}, stable, 0.01, 1.5, 50)


def test_a_step_without_data_is_a_failure() -> None:
    """If Prometheus saw no canary requests, the rollout must stop instead of promoting a canary it never measured."""
    seen = {"requests": 100, "error_rate": 0.0, "p95_latency_ms": 20.0}
    unseen = {"requests": 0, "error_rate": 0.0, "p95_latency_ms": 0.0}
    assert missing_data({"stable": seen, "canary": seen}) is None
    assert "canary" in missing_data({"stable": seen, "canary": unseen})
    assert "stable" in missing_data({"stable": unseen, "canary": seen})


# --- the faulty API and the router ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def faulty(tmp_path_factory: pytest.TempPathFactory):
    """faulty_api wrapped around the solution API, serving an untrained copy of the S2 model."""
    checkpoint = tmp_path_factory.mktemp("model") / "model.pth"
    save_checkpoint(MyAwesomeModel(), checkpoint)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MODEL_CHECKPOINT", str(checkpoint))
        mp.setenv("API_MODULE", "api_solution")
        import faulty_api

        with TestClient(faulty_api.app, raise_server_exceptions=False) as client:
            yield faulty_api, client


def injected_errors(client: TestClient) -> float:
    """The value of predict_errors_total{reason="injected"}."""
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == "predict_errors_total" and sample.labels.get("reason") == "injected":
                return sample.value
    return -1.0  # the series does not exist


def test_faulty_api_answers_like_the_api_without_faults(faulty) -> None:
    """With no faults configured, /predict answers normally and the injected-error series exists at 0."""
    _, client = faulty
    response = client.post("/predict", files={"file": ("image.png", synthetic_image(0))})
    assert response.status_code == 200
    assert response.json()["model_version"].startswith("sha-")
    assert injected_errors(client) == 0.0


def test_faulty_api_counts_injected_failures(faulty, monkeypatch: pytest.MonkeyPatch) -> None:
    """With FAILURE_RATE=1 every request fails with a 500 and is counted as an injected error."""
    module, client = faulty
    monkeypatch.setattr(module, "FAILURE_RATE", 1.0)
    before = injected_errors(client)
    response = client.post("/predict", files={"file": ("image.png", synthetic_image(1))})
    assert response.status_code == 500
    assert injected_errors(client) == before + 1


def test_router_forwards_the_upload_and_names_the_variant(faulty, monkeypatch: pytest.MonkeyPatch) -> None:
    """The router passes the multipart upload through unchanged and adds the variant to the answer."""
    module, _ = faulty
    import router

    with TestClient(router.app) as client:
        # Both backends are the in-process faulty API instead of a real server.
        router.app.state.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=module.app), timeout=30)
        monkeypatch.setitem(router.weights, "a", 100.0)
        monkeypatch.setitem(router.weights, "b", 0.0)
        response = client.post(
            "/predict", files={"file": ("image.png", synthetic_image(2))}, headers={"X-User-ID": "user-1"}
        )
    assert response.status_code == 200
    assert response.json()["variant"] == "a"
    assert "class" in response.json()


def test_weights_must_sum_to_100() -> None:
    """The admin endpoint rejects a split that does not add up."""
    import router

    with TestClient(router.app) as client:
        assert client.put("/admin/weights", json={"a": 60, "b": 60}).status_code == 422
