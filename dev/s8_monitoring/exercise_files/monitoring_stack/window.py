"""The production window: one stored image and one JSON record for every request the API answered.

Where it is stored is one setting, STORAGE_URI: a local folder (tests, local runs) or a bucket, gs://<bucket> (the
cloud). The same code handles both. Under STORAGE_URI:

    production/<YYYY-MM-DD>/<id>.png        the image the API classified (upright RGB, no metadata, at most 512 px)
    production/<YYYY-MM-DD>/<id>.json       its record: time, id, model_version, predicted, confidence
    reference-features/<model_version>.npz  features and predictions of the reference data, written by reference.py

The API only writes (``Window.save``). The drift job only reads (``read_window``, ``read_reference``).
"""

import io
import json
import mimetypes
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
from dataset import decode, preprocess
from PIL import Image

# The stored image is shrunk to fit into this many pixels per side. That keeps each request's image small, and is
# still far more than the 64 x 64 pixels the model sees, and enough for a human to label it later.
STORED_SIZE = 512
RECORD_FIELDS = ("time", "id", "model_version", "predicted", "confidence")


class Storage:
    """A local folder or a bucket (gs://<bucket>): the three operations the window needs, the same for both."""

    def __init__(self, uri: str) -> None:
        self.uri = uri.rstrip("/")
        if self.uri.startswith("gs://"):
            from google.api_core.exceptions import NotFound
            from google.cloud import storage

            name, _, prefix = self.uri.removeprefix("gs://").partition("/")
            # Credentials come from the environment: the service account of Cloud Run or of the VM, or your own
            # login (gcloud auth application-default login) on your laptop. No key files.
            self.bucket, self.prefix, self.missing = storage.Client().bucket(name), prefix and f"{prefix}/", NotFound
        else:
            self.bucket, self.root, self.missing = None, Path(self.uri), FileNotFoundError

    def write(self, name: str, data: bytes, *, overwrite: bool = False) -> None:
        """Store ``data`` as ``name``. Unless ``overwrite``, an existing object is never replaced."""
        if self.bucket is None:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb" if overwrite else "xb") as f:
                f.write(data)
        else:
            # The content type is stored with the object: a PNG must say image/png, or a browser won't show it.
            content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
            blob = self.bucket.blob(self.prefix + name)
            blob.upload_from_string(data, content_type=content_type, if_generation_match=None if overwrite else 0)

    def names(self, prefix: str) -> list[str]:
        """The names of everything stored under ``prefix``, sorted."""
        if self.bucket is None:
            folder = self.root / prefix
            files = folder.rglob("*") if folder.is_dir() else []
            return sorted(p.relative_to(self.root).as_posix() for p in files if p.is_file())
        return sorted(b.name.removeprefix(self.prefix) for b in self.bucket.list_blobs(prefix=self.prefix + prefix))

    def read(self, names: list[str]) -> dict[str, bytes]:
        """The contents of those of ``names`` that exist, fetched in parallel."""

        def read_one(name: str) -> tuple[str, bytes | None]:
            try:
                if self.bucket is None:
                    return name, (self.root / name).read_bytes()
                return name, self.bucket.blob(self.prefix + name).download_as_bytes()
            except self.missing:
                return name, None

        with ThreadPoolExecutor(max_workers=8) as pool:
            return {name: data for name, data in pool.map(read_one, names) if data is not None}


class Window:
    """Writes answered requests to ``<uri>/production/``."""

    def __init__(self, uri: str) -> None:
        self.storage = Storage(uri)

    @classmethod
    def from_env(cls) -> "Window | None":
        """The window that STORAGE_URI points to, or None when it is not set: then nothing is stored."""
        uri = os.environ.get("STORAGE_URI", "")
        return cls(uri) if uri else None

    def __str__(self) -> str:
        """Where the window goes, for the API's log."""
        return f"{self.storage.uri}/production/"

    def save(self, img: Image.Image, record: dict) -> None:
        """Store one answered request: the image first, then the record that points to it.

        ``img`` is the image as ``decode`` returned it, not the uploaded bytes: whatever else the upload contained
        (metadata, a GPS position, trailing data) is not stored. ``record["id"]`` names both files, so it must be made
        by the API (``uuid4().hex``), never taken from the client.
        """
        if set(record) != set(RECORD_FIELDS) or not record["id"].isalnum():
            msg = f"a window record has exactly the fields {RECORD_FIELDS} and an id made by the API, not {record}"
            raise ValueError(msg)
        img = img.copy()
        img.thumbnail((STORED_SIZE, STORED_SIZE))  # keeps the aspect ratio, never enlarges
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        name = f"production/{record['time'][:10]}/{record['id']}"
        self.storage.write(f"{name}.png", buf.getvalue())
        self.storage.write(f"{name}.json", json.dumps(record).encode())


def now() -> str:
    """The current time in UTC, as the window records it: ``2026-12-21T09:30:12.345+00:00``."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def read_window(uri: str, since: datetime, until: datetime) -> tuple[list[dict], np.ndarray]:
    """The requests answered from ``since`` up to ``until``: their records, oldest first, and their images.

    The images come back the way the model saw them, preprocessed to float N x 3 x 64 x 64 in [0, 1], with the same
    function the API and the training script use. A record whose image is missing is skipped.
    """
    storage = Storage(uri)
    names, day = [], since.astimezone(UTC).date()
    while day <= until.astimezone(UTC).date():  # one folder per day: only the days in the span are listed
        names += [n for n in storage.names(f"production/{day.isoformat()}/") if n.endswith(".json")]
        day += timedelta(days=1)
    records = [json.loads(data) for data in storage.read(names).values()]
    in_span = [r for r in records if since <= datetime.fromisoformat(r["time"]) < until]
    records = sorted(in_span, key=lambda r: r["time"])

    images = storage.read([f"production/{r['time'][:10]}/{r['id']}.png" for r in records])
    kept, arrays = [], []
    for record in records:
        data = images.get(f"production/{record['time'][:10]}/{record['id']}.png")
        if data is not None:
            kept.append(record)
            arrays.append(preprocess(decode(data)).numpy())
    return kept, np.stack(arrays) if arrays else np.zeros((0, 3, 1, 1), dtype=np.float32)


class Reference(NamedTuple):
    """What the drift job needs to know about the reference data of one model version."""

    features: np.ndarray  # N x n_features, by the drift job's ``image_features``
    predicted: np.ndarray  # N class indices: what the model predicts for each reference image
    confidence: np.ndarray  # N softmax probabilities of the predicted class


def reference_name(model_version: str) -> str:
    """Where the reference of ``model_version`` is stored. The version is checked: it becomes part of a file name."""
    if not model_version.replace("-", "").isalnum():
        msg = f"not a model version: {model_version!r}"
        raise ValueError(msg)
    return f"reference-features/{model_version}.npz"


def write_reference(uri: str, model_version: str, reference: Reference) -> str:
    """Store the reference of ``model_version`` next to the window, for the drift job."""
    buf = io.BytesIO()
    np.savez(buf, **reference._asdict())
    Storage(uri).write(reference_name(model_version), buf.getvalue(), overwrite=True)
    return f"{uri.rstrip('/')}/{reference_name(model_version)}"


def read_reference(uri: str, model_version: str) -> Reference:
    """The reference that ``reference.py`` stored for ``model_version``."""
    name = reference_name(model_version)
    data = Storage(uri).read([name]).get(name)
    if data is None:
        msg = f"no reference data for model version {model_version} in {uri}: run reference.py first"
        raise SystemExit(msg)
    with np.load(io.BytesIO(data), allow_pickle=False) as npz:
        return Reference(**{field: npz[field] for field in Reference._fields})
