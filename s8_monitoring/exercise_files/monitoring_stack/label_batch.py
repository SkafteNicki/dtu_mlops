"""Land a span of the production window in bronze as a new pending batch, and make it a Label Studio project.

    uv run python label_batch.py --window gs://$BUCKET --since 2026-12-22T09:00 --until 2026-12-22T10:00 \
        --batch batch-002 --data-root $DATA_ROOT [--dry-run]

1. Read the window's records from ``--since`` up to ``--until`` (UTC if no time zone is given) and their images.
2. Land the images in ``<data root>/bronze/images/<batch>/<id>.png``: a new batch, written create-only. A batch that
   already has images is refused. An image is skipped if it is a copy of one in the holdout set
   (``<data root>/holdout/``), if it was landed before, or if the same image is already in silver or earlier in the
   span (the API stores the same upload as the same bytes, and the pipeline refuses an image twice). The images are
   named by the ids the API made; nothing a client sent becomes part of a name.
3. Create a Label Studio project named after the batch, connect it to the batch's folder in the bucket and import the
   images as tasks. Label Studio reads the images through your own Google login (proxy mode): no keys anywhere.

``--dry-run`` only reads and says what would be landed. Without labels, the batch is a pending batch: the pipeline
skips it until export_labels.py has written its label snapshot.

Environment: LABEL_STUDIO_URL (default http://localhost:8080), LABEL_STUDIO_API_KEY (your personal access token).
"""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from datetime import UTC, datetime, timedelta

import numpy as np
from dataset import CLASSES, BadImageError, decode, preprocess
from window import Storage

BATCH_NAME = re.compile(r"[a-z0-9][a-z0-9-]{2,62}")
WINDOW_ID = re.compile(r"[0-9a-f]{32}")
# Two images count as the same photo when, at the 64 x 64 pixels the model sees, their pixels differ by less than this
# on average (on a scale of 0 to 1). A photo and the copy the API stored of it differ by about 0.001; two different
# photos of hands on the same background by 0.03 or more.
HOLDOUT_TOLERANCE = 0.01
LABEL_STUDIO_URL = os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080")


def parse_time(value: str) -> datetime:
    """An ISO 8601 time from the command line; UTC unless it says otherwise."""
    t = datetime.fromisoformat(value)
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def fingerprint(data: bytes) -> np.ndarray:
    """An image as the model sees it: 3 x 64 x 64 values in [0, 1]. Re-encoding or shrinking barely changes it."""
    return preprocess(decode(data)).numpy()


def window_images(window: Storage, since: datetime, until: datetime) -> dict[str, bytes]:
    """The images of the requests answered from ``since`` up to ``until``, by the id the API gave each request."""
    names, day = [], since.astimezone(UTC).date()
    while day <= until.astimezone(UTC).date():
        names += [n for n in window.names(f"production/{day.isoformat()}/") if n.endswith(".json")]
        day += timedelta(days=1)
    records = [json.loads(data) for data in window.read(names).values()]
    records = [r for r in records if since <= datetime.fromisoformat(r["time"]) < until]
    bad = [r.get("id") for r in records if not WINDOW_ID.fullmatch(str(r.get("id")))]
    if bad:
        sys.exit(f"window records with an id the API would not make: {bad[:5]}")
    paths = {f"production/{r['time'][:10]}/{r['id']}.png": r["id"] for r in records}
    return {paths[name]: data for name, data in window.read(list(paths)).items()}


def holdout_fingerprints(data_root: Storage) -> dict[str, np.ndarray]:
    """The fingerprint of every image in the holdout set, by its name."""
    fingerprints = {}
    for name, data in data_root.read(data_root.names("holdout/")).items():
        try:
            fingerprints[name] = fingerprint(data)
        except BadImageError:
            sys.exit(f"{name} is not an image: remove it from the holdout set")  # it could not protect anything
    return fingerprints


def silver_hashes(data_root: Storage) -> set[str]:
    """The SHA-256 of every image in silver: the labelled images the pipeline already knows. Empty without silver."""
    import pandas as pd

    data = data_root.read(["silver/images.parquet"]).get("silver/images.parquet")
    return set(pd.read_parquet(io.BytesIO(data), columns=["sha256"])["sha256"]) if data else set()


def select(
    images: dict[str, bytes], holdout: dict[str, np.ndarray], landed: set[str], known: set[str] = frozenset()
) -> dict[str, bytes]:
    """The images that may be landed: readable, new, and not a copy of a holdout image.

    ``landed`` holds the ids already in bronze, ``known`` the SHA-256 of the images already in silver.
    """
    keep, seen = {}, set(known)
    for image_id, data in sorted(images.items()):
        if image_id in landed:
            print(f"skipped {image_id}: already in bronze")
            continue
        sha256 = hashlib.sha256(data).hexdigest()
        if sha256 in seen:
            print(f"skipped {image_id}: the same image is already in silver or in this span")
            continue
        try:
            fp = fingerprint(data)
        except BadImageError as err:
            print(f"skipped {image_id}: {err}")
            continue
        same = [name for name, h in holdout.items() if np.abs(fp - h).mean() < HOLDOUT_TOLERANCE]
        if same:
            print(f"skipped {image_id}: a copy of {same[0]}")  # the holdout set never enters bronze
            continue
        seen.add(sha256)
        keep[image_id] = data
    return keep


def land(data_root: Storage, batch: str, images: dict[str, bytes]) -> list[str]:
    """Write the images as the new batch ``batch``, create-only. Returns their names relative to the data root."""
    if data_root.names(f"bronze/images/{batch}/") or data_root.names(f"bronze/labels/{batch}/"):
        sys.exit(f"bronze/images/{batch}/ already exists: bronze is append-only, choose a new batch name")
    names = []
    for image_id, data in images.items():
        name = f"bronze/images/{batch}/{image_id}.png"
        data_root.write(name, data)  # create-only: never replaces an object, even if another run got there first
        names.append(name)
    return names


def label_config() -> str:
    """The labelling interface: the image and one choice per class, from dataset.py."""
    choices = "\n".join(f'    <Choice value="{name}"/>' for name in CLASSES)
    return (
        '<View>\n  <Image name="image" value="$image"/>\n'
        f'  <Choices name="label" toName="image" choice="single" showInline="true">\n{choices}\n  </Choices>\n</View>'
    )


def label_studio():  # noqa: ANN201  (label_studio_sdk is imported lazily, so it has no name here for the annotation)
    """A Label Studio client, with the personal access token from LABEL_STUDIO_API_KEY."""
    from label_studio_sdk import LabelStudio

    if not os.environ.get("LABEL_STUDIO_API_KEY"):
        sys.exit("set LABEL_STUDIO_API_KEY to your Label Studio personal access token")
    return LabelStudio(base_url=LABEL_STUDIO_URL, api_key=os.environ["LABEL_STUDIO_API_KEY"])


def create_project(ls, batch: str, data_root: str, n_images: int) -> int:  # noqa: ANN001
    """A Label Studio project for the batch, its images imported from the bucket in proxy mode. Returns its id."""
    bucket, _, prefix = data_root.removeprefix("gs://").partition("/")
    project = ls.projects.create(title=batch, label_config=label_config())
    storage = ls.import_storage.gcs.create(
        project=project.id,
        title=f"bronze {batch}",
        bucket=bucket,
        prefix=f"{prefix}/bronze/images/{batch}/" if prefix else f"bronze/images/{batch}/",
        regex_filter=r".*\.png",
        use_blob_urls=True,  # every object is one task, the image itself, not a file of tasks
        presign=False,  # proxy mode: Label Studio fetches the images with your login; the browser never gets a URL
    )
    ls.import_storage.gcs.sync(id=storage.id)
    for _ in range(30):  # the import runs in the background; it takes a few seconds
        if (tasks := ls.projects.get(id=project.id).task_number) == n_images:
            return project.id
        time.sleep(2)
    sys.exit(f"project {project.id} has {tasks} tasks, not {n_images}: check its cloud storage in Label Studio")


def main() -> None:
    """Land the window span as a batch and create its labelling project."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window", required=True, help="where the production window is: a folder or gs://<bucket>")
    parser.add_argument("--since", required=True, type=parse_time, help="start of the span, e.g. 2026-12-22T09:00")
    parser.add_argument("--until", required=True, type=parse_time, help="end of the span (not included)")
    parser.add_argument("--batch", required=True, help="name of the new batch, e.g. batch-002")
    parser.add_argument("--data-root", required=True, help="where bronze/ is: a folder or gs://<bucket>")
    parser.add_argument("--dry-run", action="store_true", help="only say what would be landed")
    args = parser.parse_args()
    if not BATCH_NAME.fullmatch(args.batch):
        parser.error(f"a batch name is 3 to 63 lowercase letters, digits and dashes, not {args.batch!r}")

    data_root = Storage(args.data_root)
    ls = None
    if not args.dry_run:
        if not args.data_root.startswith("gs://"):
            parser.error("Label Studio reads the images from a bucket: --data-root must be gs://<bucket>")
        ls = label_studio()
        if any(p.title == args.batch for p in ls.projects.list()):
            sys.exit(f"Label Studio already has a project {args.batch}")

    images = window_images(Storage(args.window), args.since, args.until)
    print(f"{len(images)} images in the window from {args.since.isoformat()} to {args.until.isoformat()}")
    landed = {n.rsplit("/", 1)[-1].removesuffix(".png") for n in data_root.names("bronze/images/")}
    images = select(images, holdout_fingerprints(data_root), landed, silver_hashes(data_root))
    if not images:
        sys.exit("nothing to land")
    if args.dry_run:
        print(f"would land {len(images)} images as bronze/images/{args.batch}/")
        return

    names = land(data_root, args.batch, images)
    print(f"landed {len(names)} images in {data_root.uri}/bronze/images/{args.batch}/ (a pending batch)")
    project_id = create_project(ls, args.batch, args.data_root, len(names))
    print(f"label them at {LABEL_STUDIO_URL}/projects/{project_id}/data")


if __name__ == "__main__":
    main()
