"""Simulate many users sending images, and log each answer together with the true label.

    uv run python user_traffic.py data/rps/test --url http://localhost:8000 --n-requests 2000
    uv run python user_traffic.py photos/holdout --url http://localhost:8000 --output ab_log.jsonl

The folder has one subfolder per class (rock/, paper/, scissors/), like the RPS test set. Every request carries an
X-User-ID header, so a router can keep each user on the same model version. Every answer is written as one JSON line to
the output file, together with the true label of the image. That mimics a production system where the label arrives
later (a user corrects a prediction, or someone labels the image) and is joined to the logged request.
"""

import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
import typer
from dataset import CLASSES, image_files

app = typer.Typer()


def labelled_images(folder: Path) -> list[tuple[bytes, str]]:
    """(file bytes, true class) for every image in ``folder/<class>/``."""
    images = [(p.read_bytes(), name) for name in CLASSES for p in image_files(Path(folder) / name)]
    if not images:
        msg = f"no images in {folder}/<class>/"
        raise typer.BadParameter(msg)
    return images


async def send_one(client, semaphore, url: str, user_id: str, image: bytes, label: str) -> dict:
    """Send one request and return what happened."""
    async with semaphore:  # at most `concurrency` requests in flight
        record = {"user_id": user_id, "variant": None, "model_version": None, "prediction": None, "label": label}
        start = time.perf_counter()
        try:
            # A neutral file name: the API must not be able to read the class from it.
            files = {"file": ("image.png", image)}
            response = await client.post(f"{url}/predict", files=files, headers={"X-User-ID": user_id})
            record["status_code"] = response.status_code
            if response.status_code == 200:
                body = response.json()
                record.update(
                    variant=body.get("variant"), model_version=body["model_version"], prediction=body["class"]
                )
        except httpx.HTTPError:
            record["status_code"] = 0  # connection error or timeout
        record["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        record["correct"] = record["prediction"] == label
        record["timestamp"] = time.time()
        return record


async def run(url: str, images: list, n_requests: int, n_users: int, concurrency: int, seed: int) -> list[dict]:
    """Send ``n_requests`` random images from ``n_users`` random users."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(images), n_requests)
    users = rng.integers(0, n_users, n_requests)
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=30) as client:
        tasks = [send_one(client, semaphore, url, f"user-{u:04d}", *images[i]) for u, i in zip(users, picks)]
        return await asyncio.gather(*tasks)


@app.command()
def main(
    folder: Path = typer.Argument(..., help="images in one subfolder per class"),
    url: str = "http://localhost:8000",
    n_requests: int = 2000,
    n_users: int = 500,
    concurrency: int = 20,
    output: Path = Path("traffic_log.jsonl"),
    seed: int = 0,
) -> None:
    """Send the traffic, write the log and print a summary per model version."""
    records = asyncio.run(run(url, labelled_images(folder), n_requests, n_users, concurrency, seed))
    output.write_text("".join(json.dumps(r) + "\n" for r in records))
    groups = defaultdict(list)
    for r in records:
        groups[r["model_version"] or "failed"].append(r)
    print(f"{'model':<14}{'requests':>10}{'accuracy':>10}{'error rate':>12}{'p50 ms':>9}{'p95 ms':>9}")
    for name, rs in sorted(groups.items()):
        ok = [r for r in rs if r["status_code"] == 200]
        accuracy = np.mean([r["correct"] for r in ok]) if ok else float("nan")
        errors = 1 - len(ok) / len(rs)
        p50, p95 = np.percentile([r["latency_ms"] for r in rs], [50, 95])
        print(f"{name:<14}{len(rs):>10}{accuracy:>10.3f}{errors:>12.3f}{p50:>9.1f}{p95:>9.1f}")
    print(f"log written to {output}")


if __name__ == "__main__":
    app()
