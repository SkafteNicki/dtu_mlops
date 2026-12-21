"""The drift job: compare the production window with the reference data of the model version that answered it.

    uv run python drift.py --storage storage --minutes 10                 # the last 10 minutes of a local window
    docker compose run --rm drift                                       # in a container, as the VM runs it

It has three parts, kept apart so that each can be tested and replaced on its own:

* read: ``window.read_window`` and ``window.read_reference`` load the window and the reference data;
* compute: ``compute_drift`` compares them, without files, network or Prometheus;
* push: ``push`` sends the result to a Prometheus Pushgateway. It is the only part that talks to Prometheus.

Data layer: brightness and contrast per colour channel of every image, and a KS test per feature.
Model layer: the PSI of the predicted classes, and the mean confidence.

Environment: STORAGE_URI (the same as the API's), PUSHGATEWAY (host:port; without it nothing is pushed).
"""

import argparse
import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from dataset import CLASSES
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from window import Reference, read_reference, read_window

FEATURES = ("brightness_r", "brightness_g", "brightness_b", "contrast_r", "contrast_g", "contrast_b")
# A feature drifts when both hold:
# - its KS statistic, the largest gap between the two cumulative distributions, is above KS_THRESHOLD: the change is
#   large enough to care about. With many requests, p < 0.05 alone flags changes far too small to matter;
# - its p-value is below KS_ALPHA: the change is unlikely to be chance. With few requests, large statistics happen by
#   chance alone. KS_ALPHA is a 1% chance of a false alarm per run, shared by the six tests (Bonferroni).
KS_THRESHOLD = 0.15
KS_ALPHA = 0.01 / len(FEATURES)
# The PSI rule of thumb: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 act.
PSI_WATCH = 0.1
PSI_ACT = 0.25
# A window with fewer requests says too little about a distribution to be compared at all.
MIN_WINDOW_SIZE = 30


# --- compute (a): the image features ---------------------------------------------------------------------------------
def image_features(images: np.ndarray) -> np.ndarray:
    """Float images N x 3 x H x W in [0, 1] -> N x 6: brightness (mean) and contrast (std) of each colour channel."""
    # TODO (a): the mean and the standard deviation of every image's pixels, per colour channel, in the order of
    #           FEATURES. Look at the axis argument of np.mean and np.std, and at np.concatenate.
    raise NotImplementedError


# --- compute (b): the KS test ----------------------------------------------------------------------------------------
def ks_test(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test of one feature: (statistic, p-value).

    The statistic is the largest vertical gap between the empirical cumulative distribution functions (ECDFs) of the
    two samples. The ECDF of a sample at x is the share of its values that are <= x.
    """
    # TODO (b): the statistic. The largest gap is at one of the values of the two samples, so evaluate both ECDFs at
    #           all of them. Sort each sample first: then np.searchsorted(sample, values, side="right") counts how many
    #           of its values are <= each of `values`. Return the statistic and ks_p_value(statistic, n, m).
    raise NotImplementedError


def ks_p_value(statistic: float, n: int, m: int) -> float:
    """How likely a KS statistic at least this large is when both samples come from the same distribution.

    Uses the asymptotic Kolmogorov distribution with the usual small-sample correction (Stephens, 1970).
    """
    size = n * m / (n + m)
    t = (np.sqrt(size) + 0.12 + 0.11 / np.sqrt(size)) * statistic
    if t < 0.3:  # the series below converges badly here, and the answer is 1 to five decimals
        return 1.0
    k = np.arange(1, 101)
    return float(np.clip(2 * np.sum((-1.0) ** (k - 1) * np.exp(-2 * k**2 * t**2)), 0.0, 1.0))


# --- compute (c): the PSI --------------------------------------------------------------------------------------------
def psi(reference: np.ndarray, current: np.ndarray, n_classes: int = len(CLASSES), eps: float = 1e-4) -> float:
    """Population stability index between two arrays of predicted class indices."""
    # TODO (c): the share of each class in the reference (q) and in the current window (p), with np.bincount and
    #           minlength=n_classes. Replace shares below eps by eps, so that a class that never occurs does not
    #           divide by zero. Then PSI = sum over the classes of (p - q) * ln(p / q).
    raise NotImplementedError


# --- compute: the entrypoint -----------------------------------------------------------------------------------------
@dataclass
class DriftResult:
    """The outcome of one drift check: the numbers the job prints and pushes."""

    window_size: int
    ks: dict[str, tuple[float, float]]  # feature -> (statistic, p-value)
    psi: float
    mean_confidence: float
    reference_mean_confidence: float

    def drifted_features(self) -> list[str]:
        """The features whose distribution changed: a large KS statistic that is unlikely to be chance."""
        return [name for name, (statistic, p) in self.ks.items() if statistic > KS_THRESHOLD and p < KS_ALPHA]


def compute_drift(images: np.ndarray, records: list[dict], reference: Reference) -> DriftResult:
    """Compare a window (its images and records) with the reference data of the model version that answered it."""
    current = image_features(images)
    predicted = np.array([CLASSES.index(r["predicted"]) for r in records])
    return DriftResult(
        window_size=len(records),
        ks={name: ks_test(reference.features[:, j], current[:, j]) for j, name in enumerate(FEATURES)},
        psi=psi(reference.predicted, predicted),
        mean_confidence=float(np.mean([r["confidence"] for r in records])),
        reference_mean_confidence=float(reference.confidence.mean()),
    )


def report(result: DriftResult) -> str:
    """The result as a small table, for the job's log."""
    lines = [f"{'feature':14s} {'KS':>6s} {'p-value':>9s}"]
    for name, (statistic, p) in result.ks.items():
        lines.append(f"{name:14s} {statistic:6.3f} {p:9.2g}{'  DRIFT' if name in result.drifted_features() else ''}")
    level = "act" if result.psi > PSI_ACT else "watch" if result.psi > PSI_WATCH else "stable"
    lines.append(f"PSI of the predicted classes: {result.psi:.3f} ({level})")
    lines.append(f"mean confidence: {result.mean_confidence:.3f} (reference {result.reference_mean_confidence:.3f})")
    return "\n".join(lines)


# --- push ------------------------------------------------------------------------------------------------------------
def push(result: DriftResult | None, window_size: int, gateway: str) -> None:
    """Push the result to the Pushgateway at ``gateway`` (host:port), where Prometheus scrapes it.

    Every push replaces everything the last push of this job sent. Without a result (too few requests), only the window
    size and the time are pushed, so no stale drift numbers stay behind.
    """
    registry = CollectorRegistry()
    Gauge("drift_window_size", "Requests in the window the drift job looked at", registry=registry).set(window_size)
    if result is not None:
        ks = Gauge("drift_ks_statistic", "KS statistic per image feature", ["feature"], registry=registry)
        ks_p = Gauge("drift_ks_pvalue", "p-value of the KS test per image feature", ["feature"], registry=registry)
        for name, (statistic, p) in result.ks.items():
            ks.labels(feature=name).set(statistic)
            ks_p.labels(feature=name).set(p)
        Gauge("drift_psi", "PSI of the predicted classes", registry=registry).set(result.psi)
        confidence = Gauge("drift_mean_confidence", "Mean confidence of the answers", ["data"], registry=registry)
        confidence.labels(data="window").set(result.mean_confidence)
        confidence.labels(data="reference").set(result.reference_mean_confidence)
    Gauge(
        "drift_last_success_timestamp_seconds", "When the drift job last finished", registry=registry
    ).set_to_current_time()
    push_to_gateway(gateway, job="drift", registry=registry)


# --- the job: read, compute, push ------------------------------------------------------------------------------------
def main() -> None:
    """Check the last ``--minutes`` of the window, print the result and push it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage", default=os.environ.get("STORAGE_URI"), help="a folder or gs://<bucket>")
    parser.add_argument("--minutes", type=float, default=10, help="how far back the window goes")
    parser.add_argument("--pushgateway", default=os.environ.get("PUSHGATEWAY"), help="host:port of the Pushgateway")
    args = parser.parse_args()
    if not args.storage:
        parser.error("set --storage or STORAGE_URI")

    until = datetime.now(UTC)
    records, images = read_window(args.storage, until - timedelta(minutes=args.minutes), until)
    # Compare one model version at a time: the one that answered the latest request.
    version = records[-1]["model_version"] if records else None
    keep = [i for i, r in enumerate(records) if r["model_version"] == version]
    print(f"last {args.minutes:g} minutes: {len(records)} requests, {len(keep)} answered by model version {version}")

    result = None
    if len(keep) < MIN_WINDOW_SIZE:
        print(f"too few requests to judge drift (at least {MIN_WINDOW_SIZE})")
    else:
        result = compute_drift(images[keep], [records[i] for i in keep], read_reference(args.storage, version))
        print(report(result))
    if args.pushgateway:
        push(result, len(keep), args.pushgateway)
        print(f"pushed to {args.pushgateway}")


if __name__ == "__main__":
    main()
