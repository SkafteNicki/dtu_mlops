"""Automated canary rollout: shift traffic to the canary step by step, and roll back as soon as a guardrail fails.

    uv run python canary_rollout.py                                        # local: router.py + compose.deployment.yaml
    uv run python canary_rollout.py --plot canary_rollout.png
    uv run python canary_rollout.py --backend cloudrun --service classifier-canary --scrape-wait 35 --concurrency 4

Each step (5%, 25%, 50% by default) is measured while both versions serve traffic, so the canary is always compared
with the stable version under the same conditions. Only when every step passed is the canary promoted to 100%.
The guardrails are read from Prometheus, which scrapes the stable and the canary version separately and labels their
series with variant="stable" or variant="canary" (see prometheus.deployment.yml and prometheus.canary.cloud.yml).

Two backends move the traffic:
  local     the admin API of router.py (variant "a" is stable, variant "b" is the canary)
  cloudrun  `gcloud run services update-traffic` (the canary revision is tagged "canary")
"""

import asyncio
import contextlib
import random
import subprocess
import time
from pathlib import Path
from typing import Annotated, Protocol

import httpx
import matplotlib as mpl
import numpy as np
import typer
from dataset import image_files

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

app = typer.Typer()
VARIANTS = ("stable", "canary")


# --- probe traffic ------------------------------------------------------------------------------------------------
async def send_probes(url: str, images: list[bytes], n: int, concurrency: int) -> None:
    """Send n random images to url/predict, each from a new user, at most `concurrency` at a time."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(client: httpx.AsyncClient, i: int) -> None:
        async with semaphore:
            files = {"file": ("image.png", random.choice(images))}
            # Failures are not counted here: the APIs count them, and we read them from Prometheus.
            with contextlib.suppress(httpx.HTTPError):
                await client.post(f"{url}/predict", files=files, headers={"X-User-ID": f"probe-{i}-{random.random()}"})

    async with httpx.AsyncClient(timeout=30) as client:
        await asyncio.gather(*[one(client, i) for i in range(n)])


# --- reading the guardrail metrics from Prometheus ---------------------------------------------------------------
def query(prometheus: str, promql: str) -> list[dict]:
    """Run an instant PromQL query and return the result vector."""
    response = httpx.get(f"{prometheus}/api/v1/query", params={"query": promql}, timeout=10)
    response.raise_for_status()
    return response.json()["data"]["result"]


def snapshot(prometheus: str) -> dict:
    """Current counter values per variant: answered and failed requests, and the latency histogram buckets."""
    snap = {v: {"answered": 0.0, "errors": 0.0, "buckets": {}} for v in VARIANTS}
    for r in query(prometheus, "sum by (variant) (predict_requests_total)"):
        snap[r["metric"]["variant"]]["answered"] = float(r["value"][1])
    for r in query(prometheus, "sum by (variant) (predict_errors_total)"):
        snap[r["metric"]["variant"]]["errors"] = float(r["value"][1])
    for r in query(prometheus, "sum by (variant, le) (predict_latency_seconds_bucket)"):
        snap[r["metric"]["variant"]]["buckets"][float(r["metric"]["le"])] = float(r["value"][1])
    return snap


def quantile_from_buckets(q: float, buckets: dict[float, float]) -> float:
    """The q-quantile of a cumulative histogram, interpolated inside the bucket, like PromQL's histogram_quantile."""
    bounds = sorted(buckets)
    total = buckets[bounds[-1]] if bounds else 0
    if total <= 0:
        return 0.0
    rank, lower, below = q * total, 0.0, 0.0
    for upper in bounds:
        if buckets[upper] >= rank:
            if upper == float("inf"):
                return lower  # beyond the largest finite bucket: the best we can say is "at least this"
            return lower + (upper - lower) * (rank - below) / max(buckets[upper] - below, 1e-12)
        lower, below = upper, buckets[upper]
    return lower


def step_metrics(before: dict, after: dict) -> dict:
    """What happened between two snapshots: requests, error rate and p95 latency per variant."""
    out = {}
    for v in VARIANTS:
        answered = after[v]["answered"] - before[v]["answered"]
        errors = after[v]["errors"] - before[v]["errors"]
        buckets = {le: n - before[v]["buckets"].get(le, 0.0) for le, n in after[v]["buckets"].items()}
        requests = answered + errors
        out[v] = {
            "requests": int(round(requests)),
            "error_rate": errors / requests if requests else 0.0,
            "p95_latency_ms": 1000 * quantile_from_buckets(0.95, buckets),
        }
    return out


# --- moving the traffic ------------------------------------------------------------------------------------------
class TrafficBackend(Protocol):
    """What the controller needs from the platform."""

    url: str

    def set_canary_percent(self, percent: int) -> None:
        """Send `percent` of the traffic to the canary."""


class LocalRouter:
    """router.py: variant a is the stable version, variant b the canary."""

    def __init__(self, router_url: str) -> None:
        self.url = router_url

    def set_canary_percent(self, percent: int) -> None:
        """Update the router weights."""
        httpx.put(f"{self.url}/admin/weights", json={"a": 100 - percent, "b": percent}).raise_for_status()


class CloudRun:
    """A Cloud Run service with two revisions; the canary revision carries the tag "canary"."""

    def __init__(self, service: str, region: str) -> None:
        self.service, self.region = service, region
        self.url = self.gcloud("describe", self.service, "--format=value(status.url)")

    def gcloud(self, *args: str) -> str:
        """Run `gcloud run services ...` and return stdout."""
        cmd = ["gcloud", "run", "services", args[0], *args[1:], "--region", self.region]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()

    def set_canary_percent(self, percent: int) -> None:
        """Split the traffic between the revisions tagged "stable" and "canary".

        Both tags are always given: Cloud Run rejects an update that leaves traffic unassigned, for example taking a
        canary that serves 100% down to 0% without saying where the traffic goes.
        """
        self.gcloud("update-traffic", self.service, f"--to-tags=stable={100 - percent},canary={percent}")


# --- the controller ----------------------------------------------------------------------------------------------
def missing_data(m: dict) -> str | None:
    """Return why the step cannot be judged, or None. No data must never count as a healthy canary."""
    missing = [v for v in VARIANTS if m[v]["requests"] == 0]
    if missing:
        return f"no requests from {' and '.join(missing)} in Prometheus: is it scraping both versions?"
    return None


def check_guardrails(
    canary: dict, baseline: dict, max_error_increase: float, max_latency_ratio: float, latency_slack_ms: float
) -> str | None:
    """Return why a guardrail is violated, or None if the canary is fine."""
    if canary["error_rate"] > baseline["error_rate"] + max_error_increase:
        return f"error rate {canary['error_rate']:.3f} > stable {baseline['error_rate']:.3f} + {max_error_increase}"
    # The slack avoids rollbacks caused by measurement noise when latencies are only a few milliseconds.
    if canary["p95_latency_ms"] > baseline["p95_latency_ms"] * max_latency_ratio + latency_slack_ms:
        return (
            f"p95 {canary['p95_latency_ms']:.0f} ms > {max_latency_ratio} x stable {baseline['p95_latency_ms']:.0f} ms"
        )
    return None


def plot_history(history: list[dict], rolled_back: bool, path: str) -> None:
    """Canary traffic share, error rate and p95 latency per step. The rollback is marked in red."""
    steps = list(range(1, len(history) + 1))
    percents = [h["percent"] for h in history] + [0 if rolled_back else 100]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].step(range(1, len(percents) + 1), percents, where="post", color="#0072B2", lw=2)
    axes[0].set_ylabel("Traffic to canary (%)")
    axes[0].set_title("Canary traffic share")
    for ax, key, title in [(axes[1], "error_rate", "Error rate"), (axes[2], "p95_latency_ms", "p95 latency (ms)")]:
        for variant, color in [("stable", "#009E73"), ("canary", "#D55E00")]:
            values = [h[variant][key] if h[variant]["requests"] else np.nan for h in history]
            ax.plot(steps, values, "o-", color=color, label=variant)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.legend()
    labels = [f"{p}%" for p in percents]
    labels[-1] = "rolled\nback" if rolled_back else "promoted\n(100%)"
    for ax in axes:
        ax.set_xlabel("Rollout step (canary traffic share)")
        ax.set_xticks(range(1, len(percents) + 1), labels)
        ax.set_xlim(0.7, len(percents) + 0.3)
        ax.grid(alpha=0.3)
        if rolled_back:
            ax.axvline(len(history), color="red", ls="--")
    fig.suptitle("Canary rollout " + ("ROLLED BACK" if rolled_back else "PROMOTED"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)


@app.command()
def main(
    backend: str = "local",
    router_url: str = "http://localhost:8000",
    service: str = "classifier-canary",
    region: str = "europe-west1",
    prometheus: str = "http://localhost:9090",
    probe_images: Path = Path("data/rps/test"),
    steps: Annotated[list[int], typer.Option()] = (5, 25, 50),
    requests_per_step: int = 400,
    concurrency: int = typer.Option(20, help="probe requests in flight at the same time"),
    scrape_wait: float = typer.Option(12, help="seconds to wait for Prometheus to scrape, about 2 scrape intervals"),
    max_error_rate_increase: float = 0.01,
    max_latency_ratio: float = 1.5,
    latency_slack_ms: float = 50,
    plot: str = typer.Option(None, help="save a figure of the rollout to this path"),
) -> None:
    """Roll out the canary step by step. Exit code 1 means it was rolled back."""
    platform: TrafficBackend = LocalRouter(router_url) if backend == "local" else CloudRun(service, region)
    images = [p.read_bytes() for p in image_files(probe_images)]
    if not images:
        msg = f"no probe images in {probe_images}"
        raise typer.BadParameter(msg)

    history, failure = [], None
    for percent in steps:
        platform.set_canary_percent(percent)
        before = snapshot(prometheus)
        asyncio.run(send_probes(platform.url, images, requests_per_step, concurrency))
        time.sleep(scrape_wait)  # Prometheus pulls: the last requests only show up after the next scrape
        m = step_metrics(before, snapshot(prometheus))
        history.append({"percent": percent, **m})
        for name in VARIANTS:
            r = m[name]
            line = f"{percent:>3}% | {name:<6} n={r['requests']:<4} errors={r['error_rate']:.3f}"
            print(f"{line} p95={r['p95_latency_ms']:.0f} ms")
        failure = missing_data(m) or check_guardrails(
            m["canary"], m["stable"], max_error_rate_increase, max_latency_ratio, latency_slack_ms
        )
        if failure:
            break
    if failure:
        platform.set_canary_percent(0)
        print(f"ROLLBACK at {percent}%: {failure}")
    else:
        platform.set_canary_percent(100)
        print("PROMOTED: the canary passed all guardrails and now serves 100% of the traffic")
    if plot:
        plot_history(history, failure is not None, plot)
    raise typer.Exit(code=1 if failure else 0)


if __name__ == "__main__":
    app()
