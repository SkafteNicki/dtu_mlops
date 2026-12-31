"""Embedding drift: compare what the model itself sees in the window and in the reference data.

    uv run python embedding_drift.py --storage storage --minutes 10

Brightness and contrast are features we chose. The model's penultimate layer, the 128 numbers its last layer turns
into class scores, is what the model actually uses. Here, the embeddings of the window and of the reference data are
compared with the maximum mean discrepancy (MMD), and a permutation test says whether the difference could be chance.
The live model and its reference data are found through the lineage, as in reference.py.
"""

import argparse
import os
from datetime import UTC, datetime, timedelta

import numpy as np
import torch
from model import MyAwesomeModel, load_checkpoint
from reference import find_live_model
from window import read_window


def embed(model: MyAwesomeModel, images: torch.Tensor) -> np.ndarray:
    """The input of the model's last layer (fc1) for every image: N x 128."""
    captured = []
    hook = model.fc1.register_forward_hook(lambda _module, inputs, _output: captured.append(inputs[0]))
    with torch.no_grad():
        for batch in images.split(256):
            model(batch)
    hook.remove()
    return torch.cat(captured).numpy()


def mmd2(kernel: np.ndarray, n: int) -> float:
    """Squared MMD between the first ``n`` points and the rest, from the kernel matrix of all points.

    MMD^2 = mean k(x, x') + mean k(y, y') - 2 mean k(x, y): how much more alike the points are within each sample
    than across the two samples. It is about 0 when both come from the same distribution.
    """
    return float(kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean())


def mmd_test(x: np.ndarray, y: np.ndarray, permutations: int = 200, seed: int = 0) -> tuple[float, float]:
    """MMD^2 between two samples of embeddings, and a permutation test: (MMD^2, p-value).

    The kernel is a Gaussian (RBF) kernel whose width is the median distance between the points. Shuffling which point
    belongs to which sample shows how large MMD^2 gets by chance alone.
    """
    points = np.concatenate([x, y])
    squared = (points**2).sum(1)
    distances = np.maximum(squared[:, None] + squared[None, :] - 2 * points @ points.T, 0)
    kernel = np.exp(-distances / np.median(distances[distances > 0]))
    observed = mmd2(kernel, len(x))
    rng = np.random.default_rng(seed)
    larger = 0
    for _ in range(permutations):
        order = rng.permutation(len(points))
        larger += mmd2(kernel[np.ix_(order, order)], len(x)) >= observed
    return observed, (larger + 1) / (permutations + 1)


def main() -> None:
    """Compare the embeddings of the last ``--minutes`` of the window with those of the reference data."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--storage", default=os.environ.get("STORAGE_URI"), help="a folder or gs://<bucket>")
    parser.add_argument("--minutes", type=float, default=10, help="how far back the window goes")
    parser.add_argument("--reference-size", type=int, default=500, help="reference images to compare with")
    args = parser.parse_args()

    checkpoint, training_split = find_live_model()
    model, version = load_checkpoint(checkpoint)
    until = datetime.now(UTC)
    records, images = read_window(args.storage, until - timedelta(minutes=args.minutes), until)
    keep = [i for i, r in enumerate(records) if r["model_version"] == version]
    if not keep:
        msg = f"no requests answered by the live model version {version} in the window"
        raise SystemExit(msg)

    reference = torch.load(training_split, weights_only=True)["images"]
    sample = torch.from_numpy(np.random.default_rng(0).permutation(len(reference))[: args.reference_size])
    statistic, p = mmd_test(embed(model, reference[sample].float() / 255), embed(model, torch.from_numpy(images[keep])))
    print(f"{len(keep)} requests vs. {len(sample)} reference images: MMD^2 {statistic:.4f}, p-value {p:.3f}")


if __name__ == "__main__":
    main()
